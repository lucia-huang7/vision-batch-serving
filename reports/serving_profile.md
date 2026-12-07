# Serving profile

Closed-loop load test on an Apple M5 Pro (MPS) with an ImageNet ResNet-18 and a 101-class head, `MAX_BATCH_SIZE=8`, `MAX_WAIT_MS=5`, 30 s per run. Stage times come from the per-stage serving metrics and `scripts/stage_breakdown.py`.

| Clients | Throughput | P95 latency | Queue wait | Model per batch | Mean batch |
| --- | --- | --- | --- | --- | --- |
| 8 | 480 req/s | 18 ms | 1.4 ms | 8.6 ms | 7.95 |
| 32 | 425 req/s | 239 ms | 13.7 ms | 8.3 ms | 5.79 |

- Model time per batch stays near 8.3 ms at both loads.
- The mean batch size falls from 7.95 to 5.79 at 32 clients.
- The client median latency of 39 ms is above the mean handler time of 25 ms, so most of the added delay occurs before the handler.
- Next step is to time the full request and isolate HTTP and multipart parsing.
