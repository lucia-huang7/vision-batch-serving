# Production image for the inference API on a single NVIDIA GPU.
#
#   docker build -t vision-batch-serving .
#   docker run --gpus all -p 8000:8000 -v "$PWD/artifacts:/artifacts:ro" vision-batch-serving
#
# The CUDA runtime libraries ship inside the PyTorch wheels; the base image provides the
# CUDA userspace setup that the NVIDIA container toolkit expects. The host needs an NVIDIA
# driver that supports CUDA 12.6 (>= 560, or >= 525 with minor-version compatibility).
ARG CUDA_IMAGE=nvidia/cuda:12.6.3-base-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG TORCH_CUDA=cu126
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# Ubuntu 24.04 ships Python 3.12, the project's Python version.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "$VIRTUAL_ENV"

WORKDIR /app

COPY requirements-serve.txt .
# torch and torchvision first, from the PyTorch CUDA index; the second install then finds
# the pins already satisfied (2.14.1+cu126 matches ==2.14.1) and adds everything else.
RUN pip install --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}" \
        $(grep -E '^torch(vision)?==' requirements-serve.txt) \
    && pip install -r requirements-serve.txt

COPY src ./src
COPY monitoring/quality_reference.json ./monitoring/quality_reference.json

ENV MODEL_PATH=/artifacts/model.pt \
    DRIFT_REFERENCE=/artifacts/drift_reference.json \
    MAX_BATCH_SIZE=8 \
    MAX_WAIT_MS=5

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# One worker: the dynamic batcher and the model live in a single process that owns the GPU.
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
