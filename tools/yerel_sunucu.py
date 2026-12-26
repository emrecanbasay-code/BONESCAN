"""BoneScan API'sini bu bilgisayarda çalıştırır (Google Cloud gerekmez).

Windows'ta yerel_baslat.bat bunu çağırır. Yalnızca 127.0.0.1'i dinler: ağdaki başka
bilgisayarlar erişemez. Görüntüler, eklentide "Claude, GPT ve Gemini'ye de sor" açılmadıkça
bilgisayardan çıkmaz.

    python tools/yerel_sunucu.py
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "weights" / "best.pt"
URL = "https://media.githubusercontent.com/media/emrecanbasay-code/BONESCAN/main/weights/best.pt"
SHA256 = "10d1e94c303989651df954dcb57404b063bf3eb74da96d8e3e362665e5e77830"


def ensure_weights(path: Path = WEIGHTS) -> None:
    """Git LFS kurulu değilse best.pt küçük bir metin dosyasıdır; gerçeğini indirir."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    print("YOLOv7 ağırlığı indiriliyor (221 MB)...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp, digest = path.with_suffix(".part"), hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        tmp.unlink()
        sys.exit("İndirilen best.pt beklenen dosya değil. Tekrar deneyin.")
    tmp.replace(path)


def load_keys(path: Path = ROOT / "anahtarlar.env") -> None:
    """anahtarlar.env içindeki AD=değer satırlarını ortama ekler; var olanı değiştirmez."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.strip().partition("=")
        value = value.strip().strip("\"'")
        if sep and value and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    ensure_weights()
    load_keys()
    os.environ["BONESCAN_LOCAL"] = "1"  # yalnız 127.0.0.1 dinlenir
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import cloud_readers
    names = cloud_readers.available()
    print("Dış okuyucular: " + (", ".join(names) + " hazır" if names else "kapalı (anahtarlar.env yok ya da boş)"), flush=True)
    print(f"Hazır olunca eklentideki API adresi: http://127.0.0.1:{args.port}", flush=True)
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
