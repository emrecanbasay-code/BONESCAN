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
COPY --chown=user singleinference_yolov7.py tiled_inference.py fracture_classifier.py locator.py cloud_readers.py ./
COPY --chown=user models ./models
COPY --chown=user utils ./utils
COPY --chown=user weights ./weights
COPY --chown=user api ./api
USER user
# ConvNeXt ikinci görüş modelini (yaklaşık 111 MB) imaja göm; açılışta indirme beklenmesin.
# İndirme başarısız olursa imaj yine kurulur, API açılışta bir kez daha dener.
RUN python -c "import fracture_classifier as f; f.ensure_model()" || echo 'ConvNeXt indirilemedi; API açılışta deneyecek'
RUN python -c "import locator as l; l.ensure_model()" || echo 'Faster R-CNN indirilemedi; API açılışta deneyecek'

EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
