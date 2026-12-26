"""Parçalı (tile) tarama: hassasiyeti artırmak için YOLOv7'yi görüntünün
örtüşen parçalarında da çalıştırır ve sonuçları tam görüntü taramasıyla birleştirir.

Model her girdiyi 640 piksele ölçekliyor. Büyük bir grafide ince bir kırık hattı
bu küçültmede kaybolabiliyor. Görüntüyü örtüşen 2x2 (uzun grafilerde 2x3 / 3x2)
parçaya bölüp her parçayı ayrı ayrı 640'a ölçeklemek, her bölgeye yaklaşık iki kat
yakından bakmak demek. Sonra tüm kutular orijinal piksellere çevrilip örtüşenler
birleştirilir (en yüksek skor kalır). Tam görüntü taraması her zaman yapılır,
yani parçalı tarama hiçbir kutuyu kaldırmaz, yalnızca yenisini ekleyebilir.

Bedeli: parça sayısı kadar ek tarama (çoğu grafide 4 parça, yani yaklaşık 5 kat süre).
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def tile_grid(w: int, h: int, overlap: float = 0.25, min_tile: int = 200) -> list:
    """Örtüşen parçaların (x0, y0, x1, y1) listesi. Küçük görüntüde boş liste."""
    long_side = max(w, h)
    if long_side < 2 * min_tile * (1 - overlap):
        return []
    # Kareye yakın grafide 2x2; uzun grafide uzun kenar boyunca 3 parça.
    aspect = long_side / min(w, h)
    n_long = 2 if aspect < 1.5 else 3
    n_short = 2 if aspect < 2.5 else 1
    nx, ny = (n_long, n_short) if w >= h else (n_short, n_long)
    tiles = []
    tw = math.ceil(w / (nx - (nx - 1) * overlap)) if nx > 1 else w
    th = math.ceil(h / (ny - (ny - 1) * overlap)) if ny > 1 else h
    xs = [0] if nx == 1 else [round(i * (w - tw) / (nx - 1)) for i in range(nx)]
    ys = [0] if ny == 1 else [round(j * (h - th) / (ny - 1)) for j in range(ny)]
    for y0 in ys:
        for x0 in xs:
            tiles.append((x0, y0, min(w, x0 + tw), min(h, y0 + th)))
    return tiles


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _contains(outer, inner, tol: float = 0.85) -> bool:
    """inner kutusunun en az tol oranı outer içinde mi (parça kenarında kesik kutular için)."""
    ix = max(0.0, min(outer[2], inner[2]) - max(outer[0], inner[0]))
    iy = max(0.0, min(outer[3], inner[3]) - max(outer[1], inner[1]))
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return area > 0 and ix * iy / area >= tol


def merge(dets: list, iou_thres: float = 0.4) -> list:
    """Örtüşen kutuları birleştir; en yüksek skorlu kutu kalır."""
    keep = []
    for d in sorted(dets, key=lambda d: d["confidence"], reverse=True):
        if all(_iou(d["box"], k["box"]) < iou_thres and not _contains(k["box"], d["box"]) for k in keep):
            keep.append(d)
    return keep


def _run(model, rgb: np.ndarray, offset=(0, 0), source="full") -> list:
    """SingleInference_YOLOV7 ile tek tarama; kutular orijinal görüntü pikselinde."""
    model.load_cv2mat(np.ascontiguousarray(rgb))
    model.inference()
    r = model.ratio
    dw, dh = model.dwdh
    h, w = rgb.shape[:2]
    ox, oy = offset
    out = []
    for name, x0, y0, x1, y1, score in model.predicted_bboxes_PascalVOC:
        bx = [min(max((x0 - dw) / r, 0), w) + ox, min(max((y0 - dh) / r, 0), h) + oy,
              min(max((x1 - dw) / r, 0), w) + ox, min(max((y1 - dh) / r, 0), h) + oy]
        out.append({"label": name, "confidence": float(score), "box": bx, "source": source})
    return out


def scan(model, rgb: np.ndarray, tiles: bool = True) -> tuple:
    """detect() ile aynı; ayrıca yalnız tam görüntü taramasının kutu bulup bulmadığını verir.

    Oylama tam görüntü taramasıyla ölçüldü. Parçalı tarama daha çok
    yanlış alarm verdiği için oya katılmaz, yalnızca kutu ekler.
    """
    dets = _run(model, rgb)
    full_hit = bool(dets)
    if tiles:
        h, w = rgb.shape[:2]
        for i, (x0, y0, x1, y1) in enumerate(tile_grid(w, h)):
            dets += _run(model, rgb[y0:y1, x0:x1], (x0, y0), source=f"tile{i + 1}")
    return merge(dets), full_hit


def detect(model, rgb: np.ndarray, tiles: bool = True) -> list:
    """Tam görüntü + (isteğe bağlı) parçalı tarama, birleştirilmiş kutular."""
    return scan(model, rgb, tiles)[0]


def _dashed(img: np.ndarray, box: list, color: tuple, thick: int) -> None:
    """Kesikli dikdörtgen: dil modellerinin kutuları yaklaşıktır, öyle görünsün."""
    x0, y0, x1, y1 = box
    dash = max(4, round(max(img.shape[:2]) / 110))
    for x in range(x0, x1, 2 * dash):
        for y in (y0, y1):
            cv2.line(img, (x, y), (min(x + dash, x1), y), color, thick)
    for y in range(y0, y1, 2 * dash):
        for x in (x0, x1):
            cv2.line(img, (x, y), (x, min(y + dash, y1)), color, thick)


READER_COLORS = {"claude": ("Claude", (255, 90, 140)), "gpt": ("GPT", (200, 120, 255)),
                 "gemini": ("Gemini", (255, 240, 70))}


def draw(rgb: np.ndarray, dets: list, second: list = (), readers: dict | None = None) -> np.ndarray:
    """dets: YOLO kutuları. second: Faster R-CNN (yeşil). readers: Claude, GPT, Gemini (kesikli)."""
    img = rgb.copy()
    thick = max(2, round(max(img.shape[:2]) / 500))
    font = max(0.5, max(img.shape[:2]) / 1300)
    for d in dets:
        x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
        color = (255, 170, 0) if d["source"] == "full" else (0, 200, 255)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thick)
        cv2.putText(img, f'{d["label"]} {d["confidence"]:.2f}', (x0, max(14, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), max(1, thick - 1))
    for d in second:
        x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 220, 90), thick)
        # Yazı alta: aynı yeri gösteren YOLO kutusunun yazısıyla üst üste binmesin.
        y = y1 + int(34 * font) + thick
        if y > img.shape[0] - 2:
            y = max(14, y1 - 6)
        cv2.putText(img, f'R-CNN {d["confidence"]:.2f}', (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font, (60, 220, 90), max(1, thick - 1))
    for name, r in (readers or {}).items():
        if r.get("box"):
            label, color = READER_COLORS[name]
            _dashed(img, [int(round(v)) for v in r["box"]], color, max(1, thick - 1))
            # Yazılar kutunun sağında: Claude altta, GPT üstte, Gemini ortada (YOLO ve R-CNN yazılarıyla çakışmasın)
            tx = min(int(r["box"][2]) + 4, img.shape[1] - int(130 * font))
            top, bottom = int(r["box"][1]) + int(24 * font), int(r["box"][3])
            ty = {"claude": bottom, "gpt": top}.get(name, (top + bottom) // 2)
            cv2.putText(img, label, (max(0, tx), min(max(14, ty), img.shape[0] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, font, color, max(1, thick - 1))
    return img
