"""Kırık modellerini aynı veri setinde karşılaştırır.

Mevcut YOLOv7 (weights/best.pt) ile ultralytics tabanlı adayları (ör. RuiyangJu
YOLOv8, YOLOv10-S) FracAtlas üzerinde çalıştırır ve şunları raporlar:

  * Görüntü düzeyi: duyarlılık (kırıklı grafide en az bir kırık kutusu),
    özgüllük (kırıksız grafide hiç kutu yok), ROC AUC (görüntü başına en yüksek
    kırık skoru üzerinden), birkaç güven eşiğinde.
  * Konum: kırıklı grafilerde, tahmin kutularından biri gerçek kutuyla
    IoU >= 0.1 örtüşüyor mu (FracAtlas YOLO etiketleri).
  * Bölgeye göre (el, bacak, kalça, omuz) duyarlılık ve özgüllük.
  * Görüntü başına CPU süresi.

Görüntüler diske yazılmaz; yalnızca özet tablolar ve görüntü başına skorlar
(CSV) çıktı klasörüne kaydedilir.

Kullanım:
  python tools/benchmark_models.py --fracatlas /yol/FracAtlas \
      --model yolov7=weights/best.pt \
      --model ju_yolov8=ultralytics:/yol/ju_yolov8_best.pt \
      --model yolov10s=ultralytics:/yol/yolov10s.pt \
      --model jev=jev:jev-1.14.0 \
      [--limit 400] [--imgsz 640] [--out benchmark_out] [--split test|val|train|all]

FracAtlas ile EĞİTİLMİŞ bir modeli (ör. MHkhan50 YOLO11s) karşılaştırırken
yalnızca o modelin görmediği grafiler kullanılmalı. --split test (varsayılan),
modelin yazarının sabit bölmesindeki 614 test grafisini seçer
(tools/data/fracatlas_split.csv; kaynak: github.com/MHKhan50/fracatlas-fracture-benchmark,
results/kaggle-2026-11-21/split.csv, e3a359b, MIT). YOLO11s ONNX dosyası
ultralytics ile doğrudan çalışır: --model yolo11s=ultralytics:/yol/yolo11s_fracatlas.onnx

Jev için TYPESAFE_API_KEY ortam değişkeni gerekir (https://console.typesafe.ai/).
İstekler arasında bekleme: TYPESAFE_DELAY=saniye. Grafiler TypeSafe'e gönderilir.

FracAtlas: https://doi.org/10.6084/m9.figshare.22363012 (CC BY 4.0).
Beklenen yapı: FracAtlas/dataset.csv, FracAtlas/images/Fractured/*.jpg,
FracAtlas/images/Non_fractured/*.jpg, FracAtlas/Annotations/YOLO/*.txt.
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REGIONS = ["hand", "leg", "hip", "shoulder"]
THRESHOLDS = [0.05, 0.10, 0.25, 0.50]


# --------------------------------------------------------------------------- veri

SPLIT_CSV = ROOT / "tools" / "data" / "fracatlas_split.csv"


def load_split(subset: str, path: Path = SPLIT_CSV) -> set | None:
    """Sabit bölmeden istenen alt kümenin görüntü adları; 'all' ise None (filtre yok)."""
    if subset == "all":
        return None
    with open(path, newline="") as f:
        names = {r["image_id"] for r in csv.DictReader(f) if r["split"] == subset}
    if not names:
        sys.exit(f"{path} içinde '{subset}' alt kümesi yok.")
    return names


def load_fracatlas(root: Path, limit: int = 0, seed: int = 0, only: set | None = None) -> list:
    """FracAtlas kayıtlarını döner: path, fractured, region, gt_boxes (piksel xyxy)."""
    csv_path = root / "dataset.csv"
    if not csv_path.exists():
        sys.exit(f"dataset.csv bulunamadı: {csv_path}")
    items = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if only is not None and row["image_id"] not in only:
                continue
            fractured = row.get("fractured", "0").strip() == "1"
            sub = "Fractured" if fractured else "Non_fractured"
            path = root / "images" / sub / row["image_id"]
            if not path.exists():
                continue
            region = next((r for r in REGIONS if row.get(r, "0").strip() == "1"), "other")
            items.append({"path": path, "fractured": fractured, "region": region,
                          "label_path": root / "Annotations" / "YOLO" / (Path(row["image_id"]).stem + ".txt")})
    if limit and limit < len(items):
        # Kırıklı ve kırıksızları oranlarını koruyarak örnekle
        rng = random.Random(seed)
        pos = [i for i in items if i["fractured"]]
        neg = [i for i in items if not i["fractured"]]
        n_pos = max(1, round(limit * len(pos) / len(items)))
        items = rng.sample(pos, min(n_pos, len(pos))) + rng.sample(neg, min(limit - n_pos, len(neg)))
    return items


def read_gt_boxes(label_path: Path, w: int, h: int) -> list:
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            parts = line.split()
            if len(parts) >= 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


# --------------------------------------------------------------------------- modeller

def is_fracture_class(name: str, n_classes: int) -> bool:
    return n_classes == 1 or "fract" in str(name).lower()


class YOLOv7Runner:
    """Uygulamadaki ön işlemenin aynısı (CLAHE + 640 letterbox)."""

    def __init__(self, weights: str, imgsz: int):
        sys.path.insert(0, str(ROOT))
        from singleinference_yolov7 import SingleInference_YOLOV7
        self.m = SingleInference_YOLOV7(imgsz, weights, "", device_i="cpu", conf_thres=0.01)
        self.m.load_model()
        self.names = list(self.m.names)

    def __call__(self, rgb: np.ndarray) -> list:
        self.m.load_cv2mat(rgb)
        self.m.inference()
        dw, dh = self.m.dwdh
        r = self.m.ratio
        out = []
        for name, x0, y0, x1, y1, score in self.m.predicted_bboxes_PascalVOC:
            if is_fracture_class(name, len(self.names)):
                out.append(([(x0 - dw) / r, (y0 - dh) / r, (x1 - dw) / r, (y1 - dh) / r], float(score)))
        return out


class UltralyticsRunner:
    def __init__(self, weights: str, imgsz: int):
        from ultralytics import YOLO
        self.m = YOLO(weights)
        self.imgsz = imgsz
        self.names = self.m.names

    def __call__(self, rgb: np.ndarray) -> list:
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        r = self.m.predict(bgr, imgsz=self.imgsz, conf=0.01, device="cpu", verbose=False)[0]
        out = []
        for box, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if is_fracture_class(self.names[int(cls)], len(self.names)):
                out.append((box, float(conf)))
        return out


class JevRunner:
    """TypeSafe Jev (1.14+) görüntü desteğiyle kırık sorusu ve kutu.

    Bir istekte iki soru sorulur: Noul "kırık var mı?" (0..1 olasılık) ve Box
    "kırığın yeri" (tek kutu, kenarlar 0..1 kesir). Box her zaman bir kutu
    döndürdüğü için kutu skoru olarak Noul olasılığı kullanılır.
    Belgeler: https://docs.typesafe.ai/images.md, /primitives/box.md, /primitives/noul.md
    TypeSafe görüntü ve Box özelliklerini henüz "üretime hazır değil" olarak işaretliyor.
    Görüntü TypeSafe sunucularına gönderilir; ad/kimlik içermediğinden emin olun.
    """

    URL = "https://api.typesafe.ai/v1/systemone"
    MIN_SIDE, MAX_SIDE, MAX_PIXELS = 280, 1568, 2_458_624
    NOUL = "Does the X-ray image in `xray` show a bone fracture?"
    CRITERIA = {"true": "A fracture line, cortical break, or displaced bone fragment is visible",
                "false": "Bones are intact; no fracture is visible"}
    BOX = "the bone fracture in `xray`"

    def __init__(self, model: str, imgsz: int = 0):
        self.model = model or "jev-1.14.0"
        self.key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not self.key:
            raise RuntimeError("TYPESAFE_API_KEY ortam değişkeni tanımlı değil")
        self.delay = float(os.environ.get("TYPESAFE_DELAY", "0"))
        self.names = {0: "fracture"}
        self.raw = []  # son yanıtlar, doğrulama için

    def _fit(self, rgb: np.ndarray) -> tuple:
        """API sınırlarına sığdır: kenarlar 280..1568 px, toplam piksel <= 2.458.624.
        Döner: gönderilecek görüntü, ölçek, (sol, üst) dolgu."""
        h, w = rgb.shape[:2]
        s = min(1.0, self.MAX_SIDE / max(h, w), (self.MAX_PIXELS / (h * w)) ** 0.5)
        if min(h, w) * s < self.MIN_SIDE:
            s = max(s, self.MIN_SIDE / min(h, w))
            s = min(s, self.MAX_SIDE / max(h, w))
        img = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]
        pw, ph = max(iw, self.MIN_SIDE), max(ih, self.MIN_SIDE)
        left, top = (pw - iw) // 2, (ph - ih) // 2
        if (pw, ph) != (iw, ih):
            canvas = np.zeros((ph, pw, 3), np.uint8)
            canvas[top:top + ih, left:left + iw] = img
            img = canvas
        return img, s, (left, top)

    def ask(self, rgb: np.ndarray) -> dict:
        import base64
        import requests

        img, s, (left, top) = self._fit(rgb)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("JPEG kodlanamadı")
        ref = "img-" + os.urandom(8).hex()
        body = {
            "model": self.model,
            "state": {"xray": ref},
            "assets": {ref: {"type": "image", "format": "jpg", "data_base64": base64.b64encode(jpg.tobytes()).decode()}},
            "questions": {
                "fracture": {"type": "noul", "instructions": self.NOUL, "criteria": self.CRITERIA},
                "location": {"type": "box", "instructions": self.BOX},
            },
        }
        headers = {"Authorization": f"Bearer {self.key}", "TypeSafe-Danger-Zone-Images": "true"}
        for attempt in range(6):
            r = requests.post(self.URL, json=body, headers=headers, timeout=120)
            if r.status_code in (429, 529) and attempt < 5:
                time.sleep(2 ** attempt)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Jev HTTP {r.status_code}: {r.text[:300]}")
            break
        if self.delay:
            time.sleep(self.delay)
        data = r.json()
        ans = data.get("answers", {})
        p = float(ans.get("fracture", {}).get("noul", 0.0))
        out = {"probability": p, "box": None, "box_confidence": None, "model": data.get("model")}
        b = ans.get("location", {}).get("box")
        if b:
            ih, iw = img.shape[:2]
            h, w = rgb.shape[:2]
            to_x = lambda f: min(max((f * iw - left) / s, 0), w)
            to_y = lambda f: min(max((f * ih - top) / s, 0), h)
            out["box"] = [to_x(b["left"]), to_y(b["top"]), to_x(b["right"]), to_y(b["bottom"])]
            out["box_confidence"] = ans["location"].get("confidence")
        self.raw.append({"answers": ans, "usage": data.get("usage")})
        return out

    def __call__(self, rgb: np.ndarray) -> list:
        res = self.ask(rgb)
        return [(res["box"], res["probability"])] if res["box"] else [([0, 0, 0, 0], res["probability"])]


def build_runner(spec: str, imgsz: int):
    if spec.startswith("jev:"):
        return JevRunner(spec[len("jev:"):], imgsz)
    if spec.startswith("ultralytics:"):
        return UltralyticsRunner(spec[len("ultralytics:"):], imgsz)
    return YOLOv7Runner(spec, imgsz)


# --------------------------------------------------------------------------- metrikler

def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def roc_auc(labels: list, scores: list) -> float:
    """Mann-Whitney U ile AUC (sklearn gerektirmez); eşit skorlar yarım sayılır."""
    pos = [s for l, s in zip(labels, scores) if l]
    neg = [s for l, s in zip(labels, scores) if not l]
    if not pos or not neg:
        return float("nan")
    order = sorted(scores)
    ranks = {}
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and order[j] == order[i]:
            j += 1
        ranks[order[i]] = (i + j + 1) / 2  # 1 tabanlı ortalama sıra
        i = j
    r_pos = sum(ranks[s] for s in pos)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def summarize(rows: list, thr: float) -> dict:
    tp = sum(1 for r in rows if r["fractured"] and r["max_score"] >= thr)
    fn = sum(1 for r in rows if r["fractured"] and r["max_score"] < thr)
    tn = sum(1 for r in rows if not r["fractured"] and r["max_score"] < thr)
    fp = sum(1 for r in rows if not r["fractured"] and r["max_score"] >= thr)
    with_gt = [r for r in rows if r["fractured"] and r["gt_boxes"]]
    loc = sum(1 for r in with_gt if any(s >= thr and iou(b, g) >= 0.1
                                        for b, s in r["boxes"] for g in r["gt_boxes"]))
    div = lambda a, b: a / b if b else float("nan")
    return {"thr": thr, "sens": div(tp, tp + fn), "spec": div(tn, tn + fp),
            "loc": div(loc, len(with_gt)), "tp": tp, "fn": fn, "tn": tn, "fp": fp}


def evaluate(name: str, runner, items: list) -> list:
    rows = []
    for k, it in enumerate(items, 1):
        bgr = cv2.imread(str(it["path"]))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        boxes = runner(rgb)
        dt = time.perf_counter() - t0
        rows.append({"image": it["path"].name, "fractured": it["fractured"], "region": it["region"],
                     "max_score": max((s for _, s in boxes), default=0.0), "boxes": boxes,
                     "gt_boxes": read_gt_boxes(it["label_path"], w, h) if it["fractured"] else [],
                     "seconds": dt})
        if k % 50 == 0 or k == len(items):
            print(f"  [{name}] {k}/{len(items)}", flush=True)
    return rows


def pct(x: float) -> str:
    return "  -  " if x != x else f"{100 * x:5.1f}"


def report(results: dict, out_dir: Path, split: str = "all") -> str:
    lines = ["# Model karşılaştırması (FracAtlas)", ""]
    any_rows = next(iter(results.values()))
    n_pos = sum(r["fractured"] for r in any_rows)
    lines.append(f"Görüntü sayısı: {len(any_rows)} ({n_pos} kırıklı, {len(any_rows) - n_pos} kırıksız), "
                 f"alt küme: {split}")
    if split != "test":
        lines += ["", "> Uyarı: test dışı alt küme. FracAtlas'la eğitilmiş modeller bu grafilerin bir "
                  "kısmını eğitimde görmüş olabilir; sonuçları lehlerine şişer."]
    lines += ["", "## Görüntü düzeyi", "",
              "| Model | Eşik | Duyarlılık % | Özgüllük % | Konum isabeti % | AUC | Süre (sn/görüntü) |",
              "|---|---|---|---|---|---|---|"]
    for name, rows in results.items():
        auc = roc_auc([r["fractured"] for r in rows], [r["max_score"] for r in rows])
        sec = float(np.median([r["seconds"] for r in rows]))
        for thr in THRESHOLDS:
            s = summarize(rows, thr)
            lines.append(f"| {name} | {thr:.2f} | {pct(s['sens'])} | {pct(s['spec'])} | {pct(s['loc'])} "
                         f"| {auc:.3f} | {sec:.2f} |")
    lines += ["", "## Bölgeye göre (eşik 0.25)", "",
              "| Model | Bölge | n | Duyarlılık % | Özgüllük % |", "|---|---|---|---|---|"]
    for name, rows in results.items():
        for region in REGIONS + ["other"]:
            sub = [r for r in rows if r["region"] == region]
            if sub:
                s = summarize(sub, 0.25)
                lines.append(f"| {name} | {region} | {len(sub)} | {pct(s['sens'])} | {pct(s['spec'])} |")
    lines += ["", "Konum isabeti: kırıklı ve kutu etiketi olan grafilerde, eşiği geçen bir tahmin "
              "kutusunun gerçek kırık kutusuyla IoU >= 0.1 örtüşme oranı."]
    text = "\n".join(lines) + "\n"
    (out_dir / "rapor.md").write_text(text)
    for name, rows in results.items():
        with open(out_dir / f"skorlar_{name}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["image", "fractured", "region", "max_score", "n_boxes", "seconds"])
            for r in rows:
                wr.writerow([r["image"], int(r["fractured"]), r["region"], f"{r['max_score']:.4f}",
                             len(r["boxes"]), f"{r['seconds']:.3f}"])
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fracatlas", required=True, type=Path)
    ap.add_argument("--model", action="append", required=True, help="ad=ağırlık ya da ad=ultralytics:ağırlık")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0, help="0 = tüm görüntüler")
    ap.add_argument("--threads", type=int, default=2, help="CPU iş parçacığı (Streamlit Cloud ~2)")
    ap.add_argument("--out", type=Path, default=Path("benchmark_out"))
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"],
                    help="Sabit FracAtlas bölmesinden alt küme (varsayılan test: FracAtlas'la "
                         "eğitilmiş modellerin görmediği 614 grafi). 'all' = filtre yok.")
    args = ap.parse_args(argv)

    import torch
    torch.set_num_threads(args.threads)
    items = load_fracatlas(args.fracatlas, args.limit, only=load_split(args.split))
    if not items:
        sys.exit("FracAtlas'ta görüntü bulunamadı.")
    print(f"Alt küme: {args.split}, {len(items)} grafi", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for spec in args.model:
        name, _, weights = spec.partition("=")
        print(f"{name}: {weights} yükleniyor", flush=True)
        try:
            runner = build_runner(weights, args.imgsz)
        except Exception as e:  # bir model yüklenemezse diğerleriyle devam et
            print(f"  ATLANDI: {e}", flush=True)
            continue
        results[name] = evaluate(name, runner, items)
    if not results:
        sys.exit("Hiçbir model çalıştırılamadı.")
    print(report(results, args.out, args.split))


if __name__ == "__main__":
    main()
