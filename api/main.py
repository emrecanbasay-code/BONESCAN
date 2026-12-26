"""BoneScan analiz API'si.

Streamlit uygulamasıyla aynı modelleri ve aynı akışı kullanan küçük bir FastAPI servisi:
YOLOv7 kırık tespiti (isteğe bağlı parçalı tarama), ConvNeXt ikinci görüş ve
Grad-CAM ısı haritası. Chrome eklentisi ekrandan yakaladığı görüntüyü buraya gönderir.

Gizlilik: Görüntüler yalnızca bellekte işlenir; diske yazılmaz, loglanmaz.

Ortam değişkenleri:
  BONESCAN_API_KEY   Ayarlanırsa her istekte X-API-Key başlığı bu değerle eşleşmelidir.
  BONESCAN_WEIGHTS   Model ağırlıkları (varsayılan: weights/best.pt)
  BONESCAN_IMG_SIZE  Model giriş boyutu (varsayılan: 2560, Streamlit uygulamasıyla aynı)
  BONESCAN_CLF_PATH  ConvNeXt ONNX dosyası (bkz. fracture_classifier.py). Yüklenemezse
                     ikinci görüş kapanır, YOLO sonuçları yine döner.
  BONESCAN_MSK       1 ise MSK-LLaVA üçüncü okuyucu yüklenir (yaklaşık 5 GB ek bellek,
                     bkz. vlm_reader.py). Varsayılan kapalı.
  BONESCAN_LOCATOR   0 ise ikinci yer gösterici (Faster R-CNN, locator.py) kapanır.
                     Varsayılan açık.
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

import locator  # noqa: E402
import tiled_inference  # noqa: E402
import vlm_reader  # noqa: E402
from singleinference_yolov7 import SingleInference_YOLOV7  # noqa: E402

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
_clf = None
_clf_error = None
_msk = None
_msk_error = None
_loc = None
_loc_error = None
_lock = threading.Lock()  # model nesnesi istek başına durum tutuyor, sırayla çalıştır


def get_model():
    global _model
    if _model is None:
        m = SingleInference_YOLOV7(IMG_SIZE, WEIGHTS, "", device_i="cpu")
        m.load_model()
        _model = m
    return _model


def get_classifier():
    """ConvNeXt ikinci görüş; yüklenemezse None (hata _clf_error'da)."""
    global _clf, _clf_error
    if _clf is None and _clf_error is None:
        try:
            from fracture_classifier import FractureClassifier

            _clf = FractureClassifier()
        except Exception as e:  # ikinci görüş olmadan devam
            _clf_error = str(e)
            log.warning("İkinci görüş kapalı: %s", e)
    return _clf


def get_msk():
    """MSK-LLaVA üçüncü okuyucu; kapalıysa ya da yüklenemezse None."""
    global _msk, _msk_error
    if not vlm_reader.enabled():
        return None
    if _msk is None and _msk_error is None:
        try:
            _msk = vlm_reader.MskReader()
        except Exception as e:  # üçüncü okuyucu olmadan devam
            _msk_error = str(e)
            log.warning("Üçüncü okuyucu kapalı: %s", e)
    return _msk


def get_locator():
    """Faster R-CNN ikinci yer gösterici; kapalıysa ya da yüklenemezse None."""
    global _loc, _loc_error
    if not locator.enabled():
        return None
    if _loc is None and _loc_error is None:
        try:
            _loc = locator.Locator()
        except Exception as e:  # ikinci yer gösterici olmadan devam
            _loc_error = str(e)
            log.warning("İkinci yer gösterici kapalı: %s", e)
    return _loc


@asynccontextmanager
async def lifespan(app):
    get_model()
    log.info("Model yüklendi: %s", WEIGHTS)
    get_classifier()
    get_locator()
    get_msk()
    yield


app = FastAPI(title="BoneScan API", version="1.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://[a-p]{32}$",
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)


def check_key(x_api_key):
    if API_KEY and not hmac.compare_digest((x_api_key or "").encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Geçersiz API anahtarı")


def _encode(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Sonuç görüntüsü oluşturulamadı")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def analyze(rgb: np.ndarray, conf: float, tiles: bool = False, clf: bool = True, msk: bool = True) -> dict:
    """Streamlit uygulamasıyla aynı akış.

    Ekran yakalamaları genelde küçük olduğu için (ör. 281x416), uzun kenarı
    MIN_LONG_SIDE'dan kısa görüntüler önce LANCZOS ile büyütülür; ardından
    model bunları zaten 640'a ölçekliyor.
    tiles: tam görüntüye ek olarak örtüşen parçalar da taranır (tiled_inference).
    clf: ConvNeXt ikinci görüş olasılığı ve Grad-CAM ısı haritası eklenir.
    msk: MSK-LLaVA açıksa üçüncü okuyucu olarak oy verir. Üç oy da varsa durum
        oylamadan gelir; eksikse eski iki modelli akış değişmeden kullanılır.
    ConvNeXt "kırık var" derse Faster R-CNN de yer gösterir. Oylamaya katılmaz.
    """
    from fracture_classifier import THRESHOLD, combine, heatmap_overlay

    orig_h, orig_w = rgb.shape[:2]
    # ConvNeXt ve MSK-LLaVA görüntüyü kendi boyutuna kendisi ölçekler. Önceden büyütülmüş
    # görüntü verilince FracAtlas'ta yanlış alarmları arttı; onlara özgün görüntü gider.
    original = np.ascontiguousarray(rgb)
    upscaled = False
    if max(orig_h, orig_w) < MIN_LONG_SIDE:
        s = MIN_LONG_SIDE / max(orig_h, orig_w)
        rgb = np.array(Image.fromarray(rgb).resize((round(orig_w * s), round(orig_h * s)), Image.LANCZOS))
        upscaled = True
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]

    clf_result, clf_error, clf_ms = None, None, 0
    msk_result, msk_error, msk_ms = None, None, 0
    second, loc_error, loc_ms = [], None, 0
    with _lock:
        model = get_model()
        model.conf_thres = conf
        t0 = time.perf_counter()
        dets, full_hit = tiled_inference.scan(model, rgb, tiles=tiles)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if clf:
            classifier = get_classifier()
            if classifier is None:
                clf_error = _clf_error or "Sınıflandırıcı yüklenemedi"
            else:
                t1 = time.perf_counter()
                try:
                    clf_result = classifier.predict(original)
                except Exception as e:
                    clf_error = str(e)
                clf_ms = int((time.perf_counter() - t1) * 1000)
        if clf_result and clf_result["probability"] >= THRESHOLD:
            finder = get_locator()
            if finder is not None:
                t3 = time.perf_counter()
                try:
                    second = locator.select(finder.predict(original))
                    # Özgün pikselden, analiz edilen (gerekirse büyütülmüş) görüntü pikseline
                    for d in second:
                        d["box"] = [v * k for v, k in zip(d["box"], (w / orig_w, h / orig_h) * 2)]
                    locator.confirm(second, dets)
                except Exception as e:
                    second, loc_error = [], str(e)
                loc_ms = int((time.perf_counter() - t3) * 1000)
            else:
                loc_error = _loc_error  # kapalıysa None: hata değil
        if msk:
            reader = get_msk()
            if reader is None:
                msk_error = _msk_error  # kapalıysa None: hata değil
            else:
                t2 = time.perf_counter()
                try:
                    msk_result = reader.predict(original)
                except Exception as e:
                    msk_error = str(e)
                msk_ms = int((time.perf_counter() - t2) * 1000)

    annotated = tiled_inference.draw(rgb, dets, second)
    heatmap = None
    cam = clf_result.get("cam") if clf_result else None
    if cam is not None:
        heatmap = _encode(tiled_inference.draw(heatmap_overlay(rgb, cam), dets, second))

    code, title, explanation = combine(len(dets), clf_result)
    votes = None
    if clf_result and msk_result:
        votes = vlm_reader.vote(full_hit, clf_result["probability"], THRESHOLD, msk_result["fracture"])
        code, title, explanation = {
            "suspect": ("vote_suspect", "Fracture Suspected", "At least two of the three readers flag a fracture."),
            "review": ("vote_review", "Needs Review", "Only one of the three readers flags a fracture."),
            "clear": ("vote_clear", "No Fracture Detected", "None of the three readers flags a fracture."),
        }[votes["level"]]
        # Üç okuyucu da "yok" dedi ama parçalı tarama kutu buldu: kutuyu yeşil sonucun altında gizleme.
        votes["tile_only"] = bool(dets) and votes["level"] == "clear"
        if votes["tile_only"]:
            code, title, explanation = ("vote_review", "Needs Review",
                                        "No reader flags a fracture, but the tiled scan marked an area.")
    confs = [d["confidence"] for d in dets]
    for d in dets + second:
        d["box"] = [int(round(v)) for v in d["box"]]
    return {
        "count": len(dets),
        "max_confidence": max(confs) if confs else 0.0,
        "avg_confidence": float(np.mean(confs)) if confs else 0.0,
        "detections": dets,  # her birinde label, confidence, box, source ("full" ya da "tileN")
        "status": {"code": code, "title": title, "explanation": explanation},
        "classifier": None if clf_result is None else {
            "probability": clf_result["probability"],
            "verdict": clf_result["verdict"],
        },
        "classifier_error": clf_error,
        "votes": votes,  # {"count", "level", "votes": {"yolo", "convnext", "msk"}} ya da None
        "msk": msk_result,  # {"fracture", "report"} ya da None
        "msk_error": msk_error,
        "second_boxes": second,  # Faster R-CNN: [{"confidence", "box", "confirms_yolo"}]
        "locator_error": loc_error,
        "width": orig_w,
        "height": orig_h,
        "analyzed_width": w,
        "analyzed_height": h,
        "upscaled": upscaled,
        "low_resolution": max(orig_h, orig_w) < LOW_RES_WARN,
        "tiles": tiles,
        "conf_threshold": conf,
        "inference_ms": elapsed_ms + clf_ms + msk_ms + loc_ms,
        "annotated_image": _encode(annotated),
        "heatmap_image": heatmap,
    }


@app.get("/")
def root():
    return {"service": "bonescan", "endpoints": ["/health", "/predict"]}


@app.get("/health")
def health(x_api_key: str | None = Header(default=None)):
    check_key(x_api_key)
    return {"status": "ok", "model_loaded": _model is not None, "auth": bool(API_KEY),
            "classifier_loaded": _clf is not None, "heatmap": bool(_clf is not None and _clf.has_cam),
            "msk_enabled": vlm_reader.enabled(), "msk_loaded": _msk is not None,
            "locator_loaded": _loc is not None}


@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF),
    tiles: bool = Form(False),
    clf: bool = Form(True),
    msk: bool = Form(True),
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

    return analyze(np.array(img), conf, tiles=tiles, clf=clf, msk=msk)
