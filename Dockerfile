# FreshCheck — Hugging Face Spaces (Docker SDK) imajı
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10
# (Yavaş bağlantıda büyük paketler — onnxruntime ~28 MB — yarıda kesilmesin diye uzun zaman aşımı)

# HF Spaces konteyneri 1000 numaralı kullanıcıyla çalıştırır
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# Önce bağımlılıklar (katman önbelleği: kod değişince tekrar kurulmaz)
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

# Uygulama + model paketi
COPY --chown=user app ./app
COPY --chown=user static ./static
COPY --chown=user freshcheck_model_paketi ./freshcheck_model_paketi

EXPOSE 7860
# Render gibi platformlar portu PORT ile bildirir; yoksa HF Spaces'in 7860'ı kullanılır.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
