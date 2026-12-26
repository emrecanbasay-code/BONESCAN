"""YOLOv7 ve ConvNeXt'i MURA doğrulama setinde ölçer: FracAtlas'tan bağımsız sınama.

Yalnız yerel modeller çalışır; ücretsizdir, film bilgisayardan çıkmaz. Claude, GPT ve Gemini
burada bilerek yok: Stanford'un veri seti sözleşmeleri görüntüleri başkasına vermeyi
yasaklıyor (MRNet, LERA). MURA'nınki aksini açıkça söylemedikçe dış API'ye göndermeyin.

Etiket "kırık" değil "anormal"dir (implant ve artrit de anormal sayılır), bu yüzden düşük
duyarlılık tek başına kaçırılan kırık demek değildir. Etiket filme değil çalışmaya aittir.

    python tools/olc_mura.py --mura D:\\claude\\BFAI\\MURA_valid.zip --limit 100
    python tools/olc_mura.py --mura D:\\claude\\BFAI\\MURA_valid.zip

--mura zip dosyası ya da açılmış klasör olabilir. Kaldığı yerden devam eder.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "benchmark_out" / "mura_skorlar.csv"
LOW_CONF = 0.01  # eşik altı skorlar da yazılsın; yoksa sıfır sayılır ve YOLO'nun AUC'si düşük çıkar
FIELDS = ["path", "abnormal", "region", "yolo", "convnext"]
FILM = re.compile(r"(valid/XR_([A-Z]+)/patient\d+/study\d+_(positive|negative)/[^/._][^/]*\.png)$")


def find_films(source: Path) -> tuple:
    """Döner: ({kısa yol: (etiket, bölge)}, açıcı)."""
    if source.is_dir():
        names = {p.as_posix(): p for p in source.rglob("*.png")}
        opener = lambda full: open(names[full], "rb")  # noqa: E731
    else:
        z = zipfile.ZipFile(source)
        names, opener = z.namelist(), z.open
    films, full_path = {}, {}
    for full in names:
        m = FILM.search(full)
        if m:
            films[m[1]] = (int(m[3] == "positive"), m[2].lower())
            full_path[m[1]] = full
    return films, lambda short: opener(full_path[short])


def auc(labels, scores) -> float:
    """Mann-Whitney; eşit skorlar yarım sayılır."""
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    pos, neg = s[y], np.sort(s[~y])
    if not len(pos) or not len(neg):
        return float("nan")
    below = np.searchsorted(neg, pos, "left")
    return float((below + np.searchsorted(neg, pos, "right")).sum() / (2 * len(pos) * len(neg)))


def by_study(rows: list) -> list:
    """Çalışmanın skoru, filmlerindeki en yüksek skordur."""
    studies = {}
    for r in rows:
        s = studies.setdefault(r["path"].rsplit("/", 1)[0], dict(r))
        for k in ("yolo", "convnext"):
            s[k] = max(s[k], r[k])
    return list(studies.values())


def report(rows: list, yolo_thr: float, clf_thr: float) -> None:
    rules = {
        "YOLOv7": lambda r: r["yolo"] >= yolo_thr,
        "ConvNeXt": lambda r: r["convnext"] >= clf_thr,
        "biri kırık diyor": lambda r: r["yolo"] >= yolo_thr or r["convnext"] >= clf_thr,
        "ikisi de kırık diyor": lambda r: r["yolo"] >= yolo_thr and r["convnext"] >= clf_thr,
    }
    for title, group in (("Film", rows), ("Çalışma", by_study(rows))):
        y = [r["abnormal"] for r in group]
        n1, n0 = sum(y), len(y) - sum(y)
        print(f"\n{title} düzeyi: {n1} anormal, {n0} normal")
        for k in ("yolo", "convnext"):
            print(f"  AUC {k:9s} {auc(y, [r[k] for r in group]):.3f}")
        for name, rule in rules.items():
            hit = sum(rule(r) for r in group if r["abnormal"])
            ok = sum(not rule(r) for r in group if not r["abnormal"])
            print(f"  {name:21s} anormali işaretleyen {hit}/{n1}, normale normal diyen {ok}/{n0}")
    print("\nBölgeye göre AUC (film)")
    for region in sorted({r["region"] for r in rows}):
        g = [r for r in rows if r["region"] == region]
        y = [r["abnormal"] for r in g]
        print(f"  {region:9s} n={len(g):4d}  yolo {auc(y, [r['yolo'] for r in g]):.3f}"
              f"  convnext {auc(y, [r['convnext'] for r in g]):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mura", type=Path, required=True, help="MURA_valid.zip ya da açılmış klasör")
    ap.add_argument("--limit", type=int, default=0, help="rastgele seçilmiş ilk N film (0: hepsi)")
    a = ap.parse_args()

    films, open_film = find_films(a.mura)
    if not films:
        sys.exit("MURA doğrulama filmleri bulunamadı (valid/XR_*/patient*/study*/*.png).")
    ids = sorted(films)
    random.Random(0).shuffle(ids)
    ids = ids[:a.limit or None]

    from yerel_sunucu import ensure_weights
    ensure_weights()
    from PIL import Image

    import api.main as api
    from fracture_classifier import THRESHOLD

    done = {}
    if OUT.exists():
        with open(OUT, newline="", encoding="utf-8") as f:
            done = {r["path"]: r for r in csv.DictReader(f) if r["convnext"]}
    todo = [i for i in ids if i not in done]
    OUT.parent.mkdir(exist_ok=True)
    print(f"{len(ids)} film, {len(todo)} tanesi okunacak. Durdurup sonra devam edebilirsiniz.", flush=True)
    if todo:
        # Yer gösterici oylamaya girmez; kapatmak süreyi kısaltır.
        api.get_locator = lambda: None
        t0 = time.perf_counter()
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(done.values())
            for k, i in enumerate(todo, 1):
                with open_film(i) as fh, Image.open(fh) as im:
                    res = api.analyze(np.array(im.convert("RGB")), LOW_CONF, llm=False)
                if res["classifier"] is None:
                    sys.exit(f"ConvNeXt çalışmadı: {res['classifier_error']}")
                done[i] = dict(zip(FIELDS, (i, *films[i], f"{res['max_confidence']:.4f}",
                                            f"{res['classifier']['probability']:.4f}")))
                w.writerow(done[i])
                f.flush()
                if k % 25 == 0 or k == len(todo):
                    left = (time.perf_counter() - t0) / k * (len(todo) - k) / 60
                    print(f"{k}/{len(todo)}  kalan ~{left:.0f} dk", flush=True)

    rows = [{**done[i], "abnormal": int(done[i]["abnormal"]), "yolo": float(done[i]["yolo"]),
             "convnext": float(done[i]["convnext"])} for i in ids]
    report(rows, api.DEFAULT_CONF, THRESHOLD)
    print(f"\nFilm başına skorlar: {OUT}")


if __name__ == "__main__":
    main()
