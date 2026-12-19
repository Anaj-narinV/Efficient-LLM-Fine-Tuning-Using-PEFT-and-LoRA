FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf-cache \
    WORKER_OUTPUT_DIR=/data/outputs

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY common.py rouge.py train.py evaluate.py inference.py gpu_worker.py /app/

RUN mkdir -p /data/hf-cache /data/outputs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; req = urllib.request.Request('http://127.0.0.1:8000/health', headers={'Authorization': 'Bearer ' + os.environ.get('GPU_WORKER_API_KEY', '')}); urllib.request.urlopen(req, timeout=3)" || exit 1

CMD ["uvicorn", "gpu_worker:app", "--host", "0.0.0.0", "--port", "8000"]
