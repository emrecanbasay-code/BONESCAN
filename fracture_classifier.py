"""Görüntü düzeyinde kırık sınıflandırıcısı (ikinci görüş).

Model: FracAtlas ConvNeXt-Tiny (MHkhan50/fracatlas-convnext-tiny, MIT lisansı).
Erişkin el, bacak, kalça ve omuz grafileriyle eğitilmiş; grafide kırık olma
olasılığını verir, kırığın yerini vermez. Yeri YOLOv7 gösterir.

Ön işleme yazarın eğitim koduyla birebir aynıdır
(github.com/MHKhan50/fracatlas-fracture-benchmark, src/fracatlas_bench/train.py):
gri ton, uzun kenar 384 olacak şekilde BILINEAR küçültme, siyah dolguyla
ortalanmış 384x384 kare, [0, 1], 3 kanala kopyalama, ImageNet normalizasyonu.
Çıktı tek bir logit: p = sigmoid(logit / T). Eşik ve sıcaklık model kartındaki
config.json'dan alınmıştır.

Sınırlar (model kartından): tek veri seti (Bangladeş'te üç hastane), hasta
bazında değil görüntü bazında bölünmüş, dış doğrulama yok. Araştırma amaçlıdır.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_URL = os.environ.get(
    "BONESCAN_CLF_URL",
    "https://huggingface.co/MHkhan50/fracatlas-convnext-tiny/resolve/main/convnext_tiny_fracatlas.onnx",
)
MODEL_PATH = Path(os.environ.get(
    "BONESCAN_CLF_PATH", Path(__file__).resolve().parent / "weights" / "convnext_tiny_fracatlas.onnx"))

SIZE = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
TEMPERATURE = 1.7511969803361616   # config.json "temperature"
THRESHOLD = 0.37005003067843817    # config.json "threshold" (doğrulama setinde Youden)
REFER_BELOW = 0.8                  # config.json "refer_below_confidence"


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Model dosyası yoksa bir kez indirir (yaklaşık 111 MB)."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(path)
    return path


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> float32 (1, 3, 384, 384)."""
    img = Image.fromarray(rgb).convert("L")
    w, h = img.size
    s = SIZE / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    top, left = (SIZE - img.size[1]) // 2, (SIZE - img.size[0]) // 2
    canvas[top:top + img.size[1], left:left + img.size[0]] = np.asarray(img)
    x = canvas.astype(np.float32)[None, None] / 255.0
    x = np.repeat(x, 3, axis=1)
    return ((x - MEAN) / STD).astype(np.float32)


def verdict(p: float) -> str:
    """'fracture', 'none' ya da 'unsure' (model kartındaki yönlendirme kuralı)."""
    if max(p, 1 - p) < REFER_BELOW:
        return "unsure"
    return "fracture" if p >= THRESHOLD else "none"


class FractureClassifier:
    def __init__(self, path: Path = MODEL_PATH, threads: int = 2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(ensure_model(path)), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, rgb: np.ndarray) -> dict:
        logit = float(self.session.run(None, {self.input_name: preprocess(rgb)})[0].reshape(-1)[0])
        p = float(1.0 / (1.0 + np.exp(-logit / TEMPERATURE)))
        return {"probability": p, "verdict": verdict(p)}


def combine(n_boxes: int, clf: dict | None) -> tuple:
    """YOLO kutuları ile sınıflandırıcı sonucunu tek bir duruma çevirir.

    Sınıflandırıcı YOLO kutularını asla silmez; yalnızca uyarı ekler.
    Döner: (durum_kodu, başlık, açıklama)
    """
    if clf is None:
        return ("yolo_only", "Fracture Detected" if n_boxes else "No Fracture Detected", "")
    v = clf["verdict"]
    if n_boxes and v == "fracture":
        return ("agree_fracture", "Fracture Detected",
                "Both models agree: YOLO marked the location and the classifier also flags a fracture.")
    if n_boxes and v == "unsure":
        return ("yolo_fracture", "Fracture Detected",
                "YOLO marked a possible fracture; the classifier is unsure. Review the marked area.")
    if n_boxes:
        return ("yolo_fracture", "Fracture Detected",
                "YOLO marked a possible fracture; the classifier does not confirm it. Review the marked area.")
    if v == "fracture":
        return ("clf_fracture", "Possible Fracture",
                "The classifier flags a fracture but YOLO could not locate it. Review the whole image carefully.")
    if v == "unsure":
        return ("unsure", "Uncertain",
                "No box from YOLO and the classifier is not confident. Review the image carefully.")
    return ("agree_clear", "No Fracture Detected", "Neither model found a fracture.")
