"""Claude, GPT ve Gemini'yi ekleyince sonuç düzeliyor mu? FracAtlas'ın 100 test filminde ölçer.

Filmler ConvNeXt'in eğitiminde kullanılmayan bölümden rastgele seçildi (50 kırık, 50 normal,
implantsız). ÜCRETLİDİR: her film, anahtarı olan her okuyucuya birer kez gönderilir. Kaldığı yerden
devam eder; yalnız eksik ya da hata alan okumalar gönderilir. Gemini'nin oy kuralını iyileştirip
iyileştirmediği görülsün diye kural Gemini'li ve Gemini'siz yazılır.

    python tools/olc_oylama.py --fracatlas D:\\claude\\BFAI\\FracAtlas\\FracAtlas --limit 10
    python tools/olc_oylama.py --fracatlas D:\\claude\\BFAI\\FracAtlas\\FracAtlas
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "benchmark_out" / "oylama.json"
PRICE = {"claude": (4, 20), "gpt": (8, 40), "gemini": (4, 20)}  # $ / 1M token (giriş, çıkış), Aralık 2026


def rate(rows: list, rule) -> str:
    f = [r for r in rows if r["label"]]
    n = [r for r in rows if not r["label"]]
    return f"yakalanan kırık {sum(map(rule, f))}/{len(f)}, doğru normal {sum(not rule(r) for r in n)}/{len(n)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracatlas", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--evet", action="store_true", help="onay sorma")
    a = ap.parse_args()

    from yerel_sunucu import ensure_weights, load_keys
    ensure_weights()
    load_keys()
    os.environ["BONESCAN_LOCAL"] = "1"
    import cloud_readers
    names = cloud_readers.available()
    if not names:
        sys.exit("API anahtarı yok. anahtarlar.ornek.env dosyasına bakın.")

    with open(a.fracatlas / "dataset.csv", newline="") as f:
        labels = {r["image_id"]: int(r["fractured"]) for r in csv.DictReader(f)}
    ids = (ROOT / "tools" / "fracatlas_test100.txt").read_text().split()[:a.limit]
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    missing = {i: [n for n in names if done.get(i, {}).get(n) is None] for i in ids}
    todo = [i for i in ids if missing[i]]
    if todo and not a.evet:
        reads = ", ".join(f"{n} {sum(n in m for m in missing.values())}" for n in names)
        print(f"Gönderilecek film sayısı: {reads}. Bu ücretlidir.")
        if input("Devam edilsin mi? (e/h) ").strip().lower() != "e":
            sys.exit("Durduruldu.")

    import numpy as np
    from PIL import Image

    from api.main import DEFAULT_CONF, analyze
    from fracture_classifier import THRESHOLD
    OUT.parent.mkdir(exist_ok=True)
    spent = 0.0
    for k, i in enumerate(todo, 1):
        folder = "Fractured" if labels[i] else "Non_fractured"
        with Image.open(a.fracatlas / "images" / folder / i) as im:
            res = analyze(np.array(im.convert("RGB")), DEFAULT_CONF, llm=missing[i])
        row = done.setdefault(i, {})
        row.update(label=labels[i], yolo=res["count"] > 0, convnext=res["classifier"]["probability"] >= THRESHOLD)
        for n, r in res["readers"].items():
            if r["error"]:
                row.setdefault(n, None)
                print(f"  {n}: {r['error']}")
            else:
                row[n], row[n + "_yer"], row[n + "_kutu"] = r["fracture"], r["place"], r["box"]
                spent += (r["input_tokens"] * PRICE[n][0] + r["output_tokens"] * PRICE[n][1]) / 1e6
        OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{k}/{len(todo)} {i}  {res['inference_ms'] / 1000:.0f} sn  toplam ~{spent:.2f} $", flush=True)

    rows = [done[i] for i in ids if i in done and all(done[i].get(n) for n in names)]
    print(f"\n{len(rows)} film (fiyat farklıysa PRICE satırını güncelleyin):")
    voters = ["yolo", "convnext", *names]
    yes = lambda r, v: r[v] is True or r[v] == "yes"  # noqa: E731
    for v in voters:
        print(f"  {v:9s} {rate(rows, lambda r, v=v: yes(r, v))}")
    groups = [[v for v in voters if v != "gemini"], voters] if "gemini" in names else [voters]
    for group in groups:
        print(f"Oy verenler: {', '.join(group)}")
        for m in range(1, len(group) + 1):
            print(f"  en az {m} oy: {rate(rows, lambda r, m=m, g=group: sum(yes(r, v) for v in g) >= m)}")


if __name__ == "__main__":
    main()
