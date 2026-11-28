"""Tek bir grafiyi TypeSafe Jev'e sorar ve sonucu gösterir.

Kullanım:
  export TYPESAFE_API_KEY=...        # https://console.typesafe.ai/
  python tools/try_jev.py grafi.jpg [--model jev-1.14.0] [--out jev_sonuc.jpg]

Çıktı: kırık olasılığı (Noul, 0..1), Jev'in kutusu ve kutu güveni.
Kutulu görüntü --out dosyasına yazılır. Grafi TypeSafe sunucularına gönderilir;
ad veya kimlik bilgisi içermediğinden emin olun. TypeSafe görüntü ve Box
özelliklerini henüz üretime hazır saymıyor; sonuçlar yalnızca deneme amaçlıdır.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_models import JevRunner  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", default="jev-1.14.0")
    ap.add_argument("--out", type=Path, default=Path("jev_sonuc.jpg"))
    args = ap.parse_args(argv)

    bgr = cv2.imread(str(args.image))
    if bgr is None:
        sys.exit(f"Görüntü okunamadı: {args.image}")
    runner = JevRunner(args.model)
    res = runner.ask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    p = res["probability"]
    verdict = "kırık olası" if p >= 0.7 else ("kırık yok" if p <= 0.3 else "emin değil, hekime bırak")
    print(f"Model: {res['model']}")
    print(f"Kırık olasılığı: {p:.2f} ({verdict})")
    if res["box"]:
        x0, y0, x1, y1 = [int(round(v)) for v in res["box"]]
        print(f"Kutu (piksel): ({x0}, {y0}) - ({x1}, {y1}), kutu güveni: {res['box_confidence']}")
        cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 200, 255), max(2, max(bgr.shape[:2]) // 400))
        cv2.putText(bgr, f"Jev {p:.2f}", (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, max(bgr.shape[:2]) / 1200), (0, 200, 255), 2)
        cv2.imwrite(str(args.out), bgr)
        print(f"Kutulu görüntü: {args.out}")
    print("Ham yanıt:", json.dumps(runner.raw[-1], ensure_ascii=False))


if __name__ == "__main__":
    main()
