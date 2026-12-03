"""Dynamic request batcher that flushes when the batch is full or the wait window expires."""

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

from src.metrics import BATCH_SIZE, MODEL_TIME, QUEUE_DEPTH, QUEUE_WAIT, REJECTED


class QueueFullError(Exception):
    pass


@dataclass(frozen=True)
class BatchConfig:
    max_batch_size: int = 8
    max_wait_ms: float = 5.0
    queue_capacity: int = 64

    @classmethod
    def from_env(cls):
        return cls(
            max_batch_size=int(os.environ.get("MAX_BATCH_SIZE", cls.max_batch_size)),
            max_wait_ms=float(os.environ.get("MAX_WAIT_MS", cls.max_wait_ms)),
            queue_capacity=int(os.environ.get("QUEUE_CAPACITY", cls.queue_capacity)),
        )


class DynamicBatcher:
    def __init__(self, infer_fn, config=None):
        self.infer_fn = infer_fn
        self.config = config or BatchConfig()
        self.queue = None
        self.worker = None
        self.executor = None

    async def start(self):
        self.queue = asyncio.Queue(maxsize=self.config.queue_capacity)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.worker = asyncio.create_task(self._run())

    async def stop(self):
        if self.worker:
            self.worker.cancel()
            try:
                await self.worker
            except asyncio.CancelledError:
                pass
        while self.queue and not self.queue.empty():
            _, future, _ = self.queue.get_nowait()
            if not future.done():
                future.set_exception(RuntimeError("batcher stopped"))
        if self.executor:
            self.executor.shutdown(wait=True)

    async def submit(self, tensor):
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait((tensor, future, time.perf_counter()))
        except asyncio.QueueFull:
            REJECTED.inc()
            raise QueueFullError from None
        QUEUE_DEPTH.set(self.queue.qsize())
        return await future

    async def _collect(self):
        batch = [await self.queue.get()]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.max_wait_ms / 1000
        while len(batch) < self.config.max_batch_size:
            if not self.queue.empty():
                batch.append(self.queue.get_nowait())
                continue
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        QUEUE_DEPTH.set(self.queue.qsize())
        return batch

    def _infer(self, tensors):
        start = time.perf_counter()
        results = self.infer_fn(torch.stack(tensors))
        MODEL_TIME.observe(time.perf_counter() - start)
        return results

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            BATCH_SIZE.observe(len(batch))
            dispatched = time.perf_counter()
            for _, _, enqueued in batch:
                QUEUE_WAIT.observe(dispatched - enqueued)
            job = loop.run_in_executor(self.executor, self._infer, [t for t, _, _ in batch])
            await asyncio.wait([job])
            error = job.exception()
            results = None if error else job.result()
            for index, (_, future, _) in enumerate(batch):
                if future.done():
                    continue
                if error:
                    future.set_exception(error)
                else:
                    future.set_result(results[index])
