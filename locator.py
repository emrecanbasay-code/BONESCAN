"""İkinci yer gösterici: Faster R-CNN v2 (ResNet-50 + FPN).

Model: akinchanJain7/fracture-detection-model, "Fracture Check" projesinin dedektörü
(MIT lisansı, FracAtlas ile eğitilmiş). YOLOv7'nin kutularını silmez ve sonucu
değiştirmez; yalnızca "nerede" sorusuna ikinci bir yanıt verir.

Tek başına normal filmlerin bir kısmına da güvenli görünen kutular koyduğu için
kutuları yalnızca ConvNeXt "kırık var" dediğinde gösterilir (yazarın kullandığı düzen).
En iyi kutu hep, diğerleri EXTRA_MIN_SCORE'u geçerse gösterilir.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

MODEL_URL = os.environ.get(
    "BONESCAN_LOCATOR_URL",
    "https://huggingface.co/akinchanJain7/fracture-detection-model/resolve/main/detector_s42_best.pt",
)
MODEL_PATH = Path(os.environ.get(
    "BONESCAN_LOCATOR_PATH", Path(__file__).resolve().parent / "weights" / "fracture_check_frcnn.pt"))
SHA256 = "4a87100d08b1c998c5599016755271dfbda661d8b38bbee3494aef2863ab24c3"

EXTRA_MIN_SCORE = 0.7310  # yazarın doğrulama setinde seçtiği eşik (configs/serve.yaml)
MAX_BOXES = 4


def enabled() -> bool:
    return os.environ.get("BONESCAN_LOCATOR", "1").strip().lower() not in ("0", "false", "no", "off")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(path: Path = MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Dosya yoksa indirir (yaklaşık 173 MB) ve özetini doğrular.

    Dosya Python pickle içerir, yani yüklenirken kod çalıştırabilir. Bu yüzden özeti
    beklenenle aynı olmayan dosya hiç açılmaz.
    """
    if not path.exists():
        import requests

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(path)
    if _sha256(path) != SHA256:
        raise ValueError(f"{path.name} beklenen dosya değil; silip yeniden deneyin")
    return path


def select(boxes: list) -> list:
    """Gösterilecek kutular: en iyisi, artı yüksek skorlu en çok MAX_BOXES - 1 kutu."""
    boxes = sorted(boxes, key=lambda b: -b["confidence"])
    return (boxes[:1] + [b for b in boxes[1:] if b["confidence"] >= EXTRA_MIN_SCORE])[:MAX_BOXES]


def confirm(boxes: list, yolo: list) -> list:
    """Her kutuya, bir YOLO kutusuyla aynı yeri gösterip göstermediğini ekler."""
    from tiled_inference import _contains, _iou

    for b in boxes:
        b["confirms_yolo"] = any(
            _iou(b["box"], y["box"]) >= 0.2 or _contains(b["box"], y["box"]) or _contains(y["box"], b["box"])
            for y in yolo)
    return boxes


class Locator:
    def __init__(self, path: Path = MODEL_PATH):
        import torch
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        ckpt = torch.load(ensure_model(path), map_location="cpu", weights_only=False)
        cfg = ckpt["detector_cfg"]
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, min_size=cfg["min_size"], max_size=cfg["max_size"],
            box_detections_per_img=cfg["detections_per_img"], box_score_thresh=cfg["score_thresh"])
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, cfg["num_classes"])
        model.load_state_dict(ckpt["model_state"])
        self.min_side = cfg["min_size"]
        self.model = model.eval()

    def predict(self, rgb: np.ndarray) -> list:
        """Tüm kutular, özgün görüntü pikselinde: [{"confidence", "box"}]."""
        import torch
        from PIL import Image

        gray = Image.fromarray(rgb).convert("L")
        w, h = gray.size
        # Eğitimde büyük JPEG'ler küçültülerek açılıyordu; aynı ölçeğe yaklaş.
        k = 1
        while k < 8 and min(w, h) // (k * 2) >= self.min_side:
            k *= 2
        if k > 1:
            gray = gray.reduce(k)
        sx, sy = w / gray.width, h / gray.height
        x = torch.from_numpy(np.array(gray, dtype=np.float32) / 255.0)[None].expand(3, -1, -1).contiguous()
        with torch.inference_mode():
            out = self.model([x])[0]
        return [{"confidence": float(s), "box": [float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy]}
                for b, s in zip(out["boxes"], out["scores"])]
