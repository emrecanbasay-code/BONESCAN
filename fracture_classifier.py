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

Isı haritası (Grad-CAM): aynı ONNX dosyasından, ek indirme ve PyTorch olmadan
hesaplanır. Modelin başı "son aşama -> ortalama havuzlama -> LayerNorm -> tek
nöron" olduğundan logit'in son aşama aktivasyonuna göre gradyanı kapalı formda
yazılabilir. Yükleme sırasında ONNX grafiğine son aşama çıktısı eklenir ve
bu baş numpy ile yeniden hesaplanıp ONNX logit'iyle karşılaştırılır; uymazsa
ısı haritası kapatılır, olasılık her durumda ONNX'ten gelir. Harita 12x12'dir:
modelin nereye baktığını kabaca gösterir, kırığın yerini göstermez.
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


def _layout(w: int, h: int) -> tuple:
    """Grafinin 384x384 tuvaldeki yeri: (yeni_genişlik, yeni_yükseklik, üst, sol)."""
    s = SIZE / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    return nw, nh, (SIZE - nh) // 2, (SIZE - nw) // 2


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> float32 (1, 3, 384, 384)."""
    img = Image.fromarray(rgb).convert("L")
    nw, nh, top, left = _layout(*img.size)
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = np.asarray(img)
    x = canvas.astype(np.float32)[None, None] / 255.0
    x = np.repeat(x, 3, axis=1)
    return ((x - MEAN) / STD).astype(np.float32)


# ---------------------------------------------------------------- Grad-CAM

def _find_head(model) -> dict:
    """ONNX grafiğinde baştan geriye yürür: Gemm <- Flatten <- Transpose <-
    LayerNormalization <- Transpose <- GlobalAveragePool. Beklenmeyen bir yapı
    görürse ValueError verir (ısı haritası kapatılır)."""
    from onnx import numpy_helper

    producer = {o: n for n in model.graph.node for o in n.output}
    inits = {t.name: t for t in model.graph.initializer}

    def arr(name):
        if name not in inits:
            raise ValueError(f"{name} sabit değil")
        return numpy_helper.to_array(inits[name]).astype(np.float64)

    def attr(node, key, default=None):
        for a in node.attribute:
            if a.name == key:
                from onnx import helper
                return helper.get_attribute_value(a)
        return default

    n = producer[model.graph.output[0].name]
    if n.op_type != "Gemm" or attr(n, "transB", 0) != 1:
        raise ValueError(f"son düğüm beklenen Gemm değil: {n.op_type}")
    fc_w, fc_b = arr(n.input[1]).reshape(-1), float(arr(n.input[2]).reshape(-1)[0])
    alpha, beta = float(attr(n, "alpha", 1.0)), float(attr(n, "beta", 1.0))
    ln = None
    while True:
        n = producer.get(n.input[0])
        if n is None:
            raise ValueError("havuzlama düğümü bulunamadı")
        if n.op_type in ("Flatten", "Transpose", "Reshape", "Squeeze", "Identity"):
            continue
        if n.op_type == "LayerNormalization" and ln is None:
            ln = (arr(n.input[1]).reshape(-1), arr(n.input[2]).reshape(-1), float(attr(n, "epsilon", 1e-5)))
            continue
        if n.op_type == "GlobalAveragePool" and ln is not None:
            break
        raise ValueError(f"baş yapısı beklenmedik: {n.op_type}")
    gamma, beta_ln, eps = ln
    if not (gamma.shape == beta_ln.shape == fc_w.shape):
        raise ValueError("baş boyutları uyuşmuyor")
    return {"feature": n.input[0], "gamma": gamma, "beta_ln": beta_ln, "eps": eps,
            "w": alpha * fc_w, "b": beta * fc_b}


def _head_logit(head: dict, a: np.ndarray) -> float:
    """Son aşama aktivasyonundan (C, H, W) logit; ONNX ile karşılaştırma için."""
    p = a.astype(np.float64).mean(axis=(1, 2))
    xh = (p - p.mean()) / np.sqrt(p.var() + head["eps"])
    return float(head["w"] @ (head["gamma"] * xh + head["beta_ln"]) + head["b"])


def gradcam(head: dict, a: np.ndarray) -> np.ndarray | None:
    """Grad-CAM, kapalı form: a = son aşama aktivasyonu (C, H, W).

    p = mean(a), x̂ = (p - μ)/σ, logit = w·(γ x̂ + β) + b
    ∂logit/∂p = (g - mean(g) - x̂ · mean(g x̂)) / σ,   g = w γ
    Kanal ağırlığı α_c = mean_ij ∂logit/∂a_cij = (∂logit/∂p_c) / HW
    CAM = ReLU(Σ_c α_c a_c), [0, 1]'e ölçeklenir. Hep sıfırsa None.
    """
    a = a.astype(np.float64)
    p = a.mean(axis=(1, 2))
    sigma = np.sqrt(p.var() + head["eps"])
    xh = (p - p.mean()) / sigma
    g = head["w"] * head["gamma"]
    dp = (g - g.mean() - xh * (g * xh).mean()) / sigma
    alpha = dp / (a.shape[1] * a.shape[2])
    cam = np.maximum(np.tensordot(alpha, a, axes=1), 0)
    m = cam.max()
    return (cam / m).astype(np.float32) if m > 0 else None


def _cam_model_bytes(path: Path):
    """Son aşama çıktısını da veren ONNX grafiği. Döner: (bytes, baş parametreleri)."""
    import onnx

    model = onnx.load(str(path))
    head = _find_head(model)
    model.graph.output.append(onnx.helper.make_empty_tensor_value_info(head["feature"]))
    return model.SerializeToString(), head


def heatmap_overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """12x12 haritayı grafinin kendisine (dolgu hariç) oturtup renkli bindirir."""
    import cv2

    h, w = rgb.shape[:2]
    nw, nh, top, left = _layout(w, h)
    big = cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)[top:top + nh, left:left + nw]
    big = np.clip(cv2.resize(big, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * big), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    # Zayıf bölgeler grafiyi örtmesin: bindirme oranı harita değeriyle artar.
    k = (alpha * big)[..., None]
    return np.uint8(rgb.astype(np.float32) * (1 - k) + heat.astype(np.float32) * k)


def verdict(p: float) -> str:
    """'fracture', 'none' ya da 'unsure' (model kartındaki yönlendirme kuralı)."""
    if max(p, 1 - p) < REFER_BELOW:
        return "unsure"
    return "fracture" if p >= THRESHOLD else "none"


class FractureClassifier:
    def __init__(self, path: Path = MODEL_PATH, threads: int = 2, cam: bool = True):
        import logging

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        path = ensure_model(path)
        self.head = None
        self.cam_error = None
        if cam:
            try:
                data, head = _cam_model_bytes(path)
                self.session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
                del data
                self._check(head)
                self.head = head
            except Exception as e:  # ısı haritası olmadan devam
                logging.getLogger(__name__).warning("Grad-CAM disabled: %s", e)
                self.cam_error = str(e)
        if self.head is None:
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _check(self, head: dict) -> None:
        """numpy baş hesabı ONNX logit'iyle aynı mı? (gerçek ağırlıklarla, açılışta bir kez)"""
        x = np.random.default_rng(0).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
        logit, a = self.session.run(None, {self.session.get_inputs()[0].name: x})[:2]
        diff = abs(_head_logit(head, a[0]) - float(logit.reshape(-1)[0]))
        if diff > 1e-3:
            raise ValueError(f"baş hesabı ONNX ile uyuşmuyor (fark {diff:.2e})")

    @property
    def has_cam(self) -> bool:
        return self.head is not None

    def predict(self, rgb: np.ndarray) -> dict:
        out = self.session.run(None, {self.input_name: preprocess(rgb)})
        logit = float(out[0].reshape(-1)[0])
        p = float(1.0 / (1.0 + np.exp(-logit / TEMPERATURE)))
        cam = gradcam(self.head, out[1][0]) if self.head is not None else None
        return {"probability": p, "verdict": verdict(p), "cam": cam}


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
