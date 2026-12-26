"""BoneScan API'sini bu bilgisayarda çalıştırır (Google Cloud gerekmez).

Windows'ta yerel_baslat.bat bunu çağırır. Yalnızca 127.0.0.1'i dinler: ağdaki başka
bilgisayarlar erişemez. Görüntüler bilgisayardan çıkmaz.

    python tools/yerel_sunucu.py
    python tools/yerel_sunucu.py --internet   (dışarıdan erişim, tools/tunel.py)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--internet", action="store_true", help="ngrok ile dışarıdan, şifreli erişim")
    args = ap.parse_args()

    ensure_weights()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import uvicorn
    if not args.internet:
        print(f"Hazır olunca eklentideki API adresi: http://127.0.0.1:{args.port}", flush=True)
        uvicorn.run("api.main:app", host="127.0.0.1", port=args.port)
        return

    import tunel
    tunel.require_free_port(args.port)  # ngrok başka bir programı internete açmasın
    password = tunel.load_password()
    os.environ["BONESCAN_API_KEY"] = password  # api.main içe aktarılmadan önce
    process, address = tunel.start(args.port)
    try:
        tunel.keep_awake()
        print(f"""
  Eklenti ayarlarına bunları yazın:
    API adresi   : {address}
    API anahtarı : {password}

  Bu ikisini bilen herkes sunucunuzu kullanabilir; paylaşmayın.
  Bilgisayar açık, bu pencere de açık kalmalı. Modeller yüklenirken bekleyin.
""", flush=True)
        uvicorn.run("api.main:app", host="127.0.0.1", port=args.port)
    finally:
        process.terminate()


if __name__ == "__main__":
    main()
