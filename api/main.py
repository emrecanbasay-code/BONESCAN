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
import tiled_inference  # noqa: E402
from fracture_classifier import FractureClassifier, combine  # noqa: E402

API_KEY = os.environ.get("BONESCAN_API_KEY", "").strip()
WEIGHTS = os.environ.get("BONESCAN_WEIGHTS", "weights/best.pt")
IMG_SIZE = int(os.environ.get("BONESCAN_IMG_SIZE", "2560"))
DEFAULT_CONF = 0.05  # Streamlit uygulamasındaki varsayılan eşik
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_SIDE = 4096
MIN_LONG_SIDE = 640  # küçük ekran yakalamaları bu boyuta büyütülür
LOW_RES_WARN = 500   # bunun altındaki yakalamalarda kullanıcı uyarılır

log = logging.getLogger("bonescan.api")

_model = None
_lock = threading.Lock()  # model nesnesi istek başına durum tutuyor, sırayla çalıştır
_clf = None
_clf_error = None


def get_model():
    global _model
    if _model is None:
        m = SingleInference_YOLOV7(IMG_SIZE, WEIGHTS, "", device_i="cpu")
        m.load_model()
        _model = m
    return _model


def get_classifier():
    """ConvNeXt ikinci görüş modeli; yüklenemezse API yalnızca YOLO ile çalışır."""
    global _clf, _clf_error
    if _clf is None and _clf_error is None:
        try:
            _clf = FractureClassifier()
            log.info("İkinci görüş modeli yüklendi")
        except Exception as e:  # noqa: BLE001
            _clf_error = str(e)
            log.warning("İkinci görüş modeli yüklenemedi: %s", e)
    return _clf


@asynccontextmanager
async def lifespan(app):
    get_model()
    log.info("Model yüklendi: %s", WEIGHTS)
    get_classifier()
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


def _run_once(model, rgb: np.ndarray) -> list:
    """Tek çıkarım; kutuları giriş görüntüsünün piksel koordinatlarında döner."""
    model.load_cv2mat(rgb)
    model.inference()
    ratio = model.ratio
    dw, dh = model.dwdh
    h, w = rgb.shape[:2]
    out = []
    for name, x0, y0, x1, y1, score in model.predicted_bboxes_PascalVOC:
        box = [(x0 - dw) / ratio, (y0 - dh) / ratio, (x1 - dw) / ratio, (y1 - dh) / ratio]
        box = [min(max(box[0], 0), w), min(max(box[1], 0), h), min(max(box[2], 0), w), min(max(box[3], 0), h)]
        out.append({"label": name, "confidence": float(score), "box": box})
    return out


def analyze(rgb: np.ndarray, conf: float, tta: bool = False, tiles: bool = True,
            second_opinion: bool = True) -> dict:
    """Streamlit uygulamasıyla aynı ön işleme ve model.

    Ekran yakalamaları genelde küçük olduğu için (ör. 281x416), uzun kenarı
    MIN_LONG_SIDE'dan kısa görüntüler önce LANCZOS ile büyütülür; ardından
    model bunları zaten 640'a ölçekliyor. İsteğe bağlı TTA, yatay çevrilmiş
    görüntüyü de tarayıp sonuçları birleştirir (hassasiyeti artırır).
    Parçalı tarama (tiles) görüntünün örtüşen parçalarını ayrıca yakından tarar;
    tam görüntü taraması her zaman yapılır, parçalar yalnızca kutu ekler.
    İkinci görüş (ConvNeXt) görüntü düzeyinde kırık olasılığı verir, kutu silmez.
    """
    capture = rgb
    orig_h, orig_w = rgb.shape[:2]
    upscaled = False
    if max(orig_h, orig_w) < MIN_LONG_SIDE:
        s = MIN_LONG_SIDE / max(orig_h, orig_w)
        rgb = np.array(Image.fromarray(rgb).resize((round(orig_w * s), round(orig_h * s)), Image.LANCZOS))
        upscaled = True
    h, w = rgb.shape[:2]

    with _lock:
        model = get_model()
        model.conf_thres = conf
        t0 = time.perf_counter()
        dets = tiled_inference.detect(model, np.ascontiguousarray(rgb), tiles=tiles)
        if tta:
            for d in _run_once(model, np.ascontiguousarray(rgb[:, ::-1])):
                x0, y0, x1, y1 = d["box"]
                d["box"] = [w - x1, y0, w - x0, y1]
                d["source"] = "flip"
                dets.append(d)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

    clf_result = None
    if second_opinion and get_classifier() is not None:
        try:
            clf_result = _clf.predict(capture)
        except Exception as e:  # noqa: BLE001
            log.warning("İkinci görüş çalışmadı: %s", e)

    dets = tiled_inference.merge(dets)
    annotated = tiled_inference.draw(rgb, dets)
    code, title, text = combine(len(dets), clf_result)
    flagged = code in ("agree_fracture", "yolo_fracture", "clf_fracture") or (code == "yolo_only" and dets)
    for d in dets:
        d["box"] = [int(round(v)) for v in d["box"]]

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Sonuç görüntüsü oluşturulamadı")
    return {
        "count": len(dets),
        "max_confidence": dets[0]["confidence"] if dets else 0.0,
        "detections": dets,
        "width": orig_w,
        "height": orig_h,
        "analyzed_width": w,
        "analyzed_height": h,
        "upscaled": upscaled,
        "low_resolution": max(orig_h, orig_w) < LOW_RES_WARN,
        "tta": tta,
        "tiles": len(tiled_inference.tile_grid(w, h)) if tiles else 0,
        "second_opinion": clf_result,
        "second_opinion_error": None if clf_result or not second_opinion else (_clf_error or "çalışmadı"),
        "status": {"code": code, "title": title, "text": text, "flagged": bool(flagged)},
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
    tta: bool = Form(False),
    tiles: bool = Form(True),
    second_opinion: bool = Form(True),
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

    return analyze(np.array(img), conf, tta, tiles, second_opinion)
