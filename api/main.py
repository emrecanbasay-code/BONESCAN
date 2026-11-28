"""BoneScan analiz API'si.

Streamlit uygulamasıyla aynı YOLOv7 modelini kullanan küçük bir FastAPI servisi.
Chrome eklentisi ekrandan yakaladığı görüntüyü buraya gönderir.

Gizlilik: Görüntüler yalnızca bellekte işlenir; diske yazılmaz, loglanmaz.

Ortam değişkenleri:
  BONESCAN_API_KEY   Ayarlanırsa her istekte X-API-Key başlığı bu değerle eşleşmelidir.
  BONESCAN_WEIGHTS   Model ağırlıkları (varsayılan: weights/best.pt)
  BONESCAN_IMG_SIZE  Model giriş boyutu (varsayılan: 2560, Streamlit uygulamasıyla aynı)
"""

import base64
import hmac
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # models/ ve utils/ göreli yollarla yükleniyor

from singleinference_yolov7 import SingleInference_YOLOV7  # noqa: E402

API_KEY = os.environ.get("BONESCAN_API_KEY", "").strip()
WEIGHTS = os.environ.get("BONESCAN_WEIGHTS", "weights/best.pt")
IMG_SIZE = int(os.environ.get("BONESCAN_IMG_SIZE", "2560"))
DEFAULT_CONF = 0.05  # Streamlit uygulamasındaki varsayılan eşik
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_SIDE = 4096

log = logging.getLogger("bonescan.api")

_model = None
_lock = threading.Lock()  # model nesnesi istek başına durum tutuyor, sırayla çalıştır


def get_model():
    global _model
    if _model is None:
        m = SingleInference_YOLOV7(IMG_SIZE, WEIGHTS, "", device_i="cpu")
        m.load_model()
        _model = m
    return _model


@asynccontextmanager
async def lifespan(app):
    get_model()
    log.info("Model yüklendi: %s", WEIGHTS)
    yield


app = FastAPI(title="BoneScan API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://[a-p]{32}$",
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)


def check_key(x_api_key):
    if API_KEY and not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Geçersiz API anahtarı")


def analyze(rgb: np.ndarray, conf: float) -> dict:
    """Streamlit uygulamasıyla aynı ön işleme ve çıkarım akışı."""
    with _lock:
        model = get_model()
        model.conf_thres = conf
        t0 = time.perf_counter()
        model.load_cv2mat(rgb)
        model.inference()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        ratio = model.ratio
        dw, dh = model.dwdh
        h, w = rgb.shape[:2]
        detections = []
        for name, x0, y0, x1, y1, score in model.predicted_bboxes_PascalVOC:
            box = [(x0 - dw) / ratio, (y0 - dh) / ratio, (x1 - dw) / ratio, (y1 - dh) / ratio]
            box = [
                int(round(min(max(box[0], 0), w))),
                int(round(min(max(box[1], 0), h))),
                int(round(min(max(box[2], 0), w))),
                int(round(min(max(box[3], 0), h))),
            ]
            detections.append({"label": name, "confidence": float(score), "box": box})
        annotated = model.image.copy()

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Sonuç görüntüsü oluşturulamadı")
    return {
        "count": len(detections),
        "max_confidence": detections[0]["confidence"] if detections else 0.0,
        "detections": detections,
        "width": w,
        "height": h,
        "conf_threshold": conf,
        "inference_ms": elapsed_ms,
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
    }


@app.get("/")
def root():
    return {"service": "bonescan", "endpoints": ["/health", "/predict"]}


@app.get("/health")
def health(x_api_key: str | None = Header(default=None)):
    check_key(x_api_key)
    return {"status": "ok", "model_loaded": _model is not None, "auth": bool(API_KEY)}


@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF),
    x_api_key: str | None = Header(default=None),
):
    check_key(x_api_key)
    if not 0.01 <= conf <= 0.99:
        raise HTTPException(status_code=422, detail="conf 0.01 ile 0.99 arasında olmalı")

    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Görüntü çok büyük (en fazla 20 MB)")
    try:
        img = Image.open(BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=415, detail="Görüntü okunamadı (PNG/JPEG gönderin)")

    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    if min(img.size) < 32:
        raise HTTPException(status_code=422, detail="Seçilen alan çok küçük")

    return analyze(np.array(img), conf)
