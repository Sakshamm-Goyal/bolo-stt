# Hugging Face Spaces (Docker SDK). Also runs anywhere Docker does: docker run -p 7860:7860 --env-file .env bolo-stt
FROM python:3.12-slim

# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PORT=7860
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Hindi + English voices baked in; other languages download on first use (dir must stay writable)
RUN python -m piper.download_voices --data-dir voices hi_IN-priyamvada-medium en_US-lessac-medium

COPY --chown=user . .

EXPOSE 7860
CMD uvicorn main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips "*"
