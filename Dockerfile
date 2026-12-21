FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg fonts-noto-core && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces runs as user 1000; make dirs writable for it
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Pre-download the Whisper model INTO the image at build time, so the
# first job on Render free does not sit downloading it at "16%".
# Cache lives in /app/hf-cache (image layer), NOT /tmp.
ARG WHISPER_MODEL=tiny
ENV HOME=/tmp HF_HOME=/app/hf-cache WHISPER_MODEL=${WHISPER_MODEL} \
    MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN mkdir -p /app/hf-cache && python -c "\
from faster_whisper import WhisperModel; \
WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')" \
    && chown -R user:user /app/hf-cache
COPY . .
RUN mkdir -p /app/jobs && chown -R user:user /app
USER user
# Do NOT hard-set PORT here: Render injects PORT (default 10000) at runtime
# and the app must bind 0.0.0.0:$PORT. HF Spaces/local fall back to 7860
# (README frontmatter app_port: 7860).
EXPOSE 7860
CMD ["sh", "-c", "PORT=${PORT:-7860} exec python app.py"]
