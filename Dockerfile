FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg fonts-noto-core && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces runs as user 1000; make dirs writable for it
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p /app/jobs /tmp/hf-cache && chown -R user:user /app /tmp/hf-cache
USER user
# Do NOT hard-set PORT here: Render injects PORT (default 10000) at runtime
# and the app must bind 0.0.0.0:$PORT. HF Spaces/local fall back to 7860
# (README frontmatter app_port: 7860).
ENV HOME=/tmp HF_HOME=/tmp/hf-cache WHISPER_MODEL=small
EXPOSE 7860
CMD ["sh", "-c", "PORT=${PORT:-7860} exec python app.py"]
