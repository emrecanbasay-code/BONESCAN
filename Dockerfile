# BoneScan analiz API'si. Google Cloud Run, Hugging Face Spaces ya da
# hastane içi bir sunucuda çalışır. Streamlit uygulaması bu dosyayı kullanmaz.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MPLCONFIGDIR=/tmp/mpl

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.4.1 torchvision==0.19.1

COPY requirements-api.txt /tmp/requirements-api.txt
RUN pip install -r /tmp/requirements-api.txt

# Hugging Face Spaces kullanıcı kimliği 1000 ile çalıştırır
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY --chown=user singleinference_yolov7.py ./
COPY --chown=user models ./models
COPY --chown=user utils ./utils
COPY --chown=user weights ./weights
COPY --chown=user api ./api
COPY --chown=user tiled_inference.py fracture_classifier.py ./
USER user
# İkinci görüş modeli (FracAtlas ConvNeXt-Tiny, MIT, ~111 MB) imaja gömülür,
# böylece Cloud Run soğuk başlangıçta Hugging Face'e bağlanmaz.
RUN python -c "import fracture_classifier as f; f.ensure_model()"

EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
