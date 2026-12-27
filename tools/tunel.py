"""BoneScan'e dışarıdan erişim: ngrok tüneli (yerel_sunucu.py --internet kullanır).

Modemde port açmak ya da ev IP'sini vermek gerekmez. Sunucu yine yalnız 127.0.0.1'i dinler,
ngrok ona şifreli (HTTPS) sabit bir adres verir. Tünel asla şifresiz açılmaz: her istekte
X-API-Key istenir. Şifre ilk açılışta üretilir ve sifre.txt dosyasında kalır (GitHub'a gitmez).

Görüntüler ngrok sunucularından geçer. Kurum onayı olmadan hasta grafisi göndermeyin.
"""

from __future__ import annotations

import os
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PASSWORD_FILE = ROOT / "sifre.txt"
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # karışan harfler (l, 1, o, 0, i) yok; elle yazılabilir
TOKEN_ERRORS = {"ERR_NGROK_4018", "ERR_NGROK_105", "ERR_NGROK_107"}  # anahtar yok ya da geçersiz
START_TIMEOUT = 40


def load_password(path: Path = PASSWORD_FILE) -> str:
    if path.exists():
        password = path.read_text(encoding="utf-8-sig").strip()
        if len(password) < 12:
            sys.exit(f"{path.name} içindeki şifre çok kısa (en az 12 karakter). Dosyayı silin, yenisi üretilir.")
        return password
    password = "-".join("".join(secrets.choice(ALPHABET) for _ in range(4)) for _ in range(4))
    path.write_text(password + "\n", encoding="utf-8")
    return password


def require_free_port(port: int) -> None:
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"{port} portu kullanımda. Açık bir BoneScan penceresi varsa kapatıp yeniden deneyin.")


def find_ngrok() -> str:
    found = shutil.which("ngrok") or shutil.which("ngrok", path=str(ROOT))
    if not found:
        sys.exit("ngrok kurulu değil. https://ngrok.com/download/windows adresinden kurup yeniden deneyin.")
    return found


def stop(process) -> None:
    """ngrok'u alt süreçleriyle kapatır. pyngrok'un ngrok komutu asıl ngrok'u ayrı süreçte açar;
    yalnız üsttekini kapatmak tüneli açık bırakır, sonra açılan şifresiz sunucu internete çıkardı."""
    if os.name == "nt":
        subprocess.call(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        process.terminate()


def _launch(ngrok: str, port: int) -> tuple:
    """ngrok'u açar. Döner: (süreç, adres, hata kodu); adres ya da hata kodu None'dır."""
    # inspect kapalı: ngrok'un yerel paneli görüntüleri ve şifreyi göstermesin.
    process = subprocess.Popen(
        [ngrok, "http", str(port), "--inspect=false", "--log=stdout", "--log-format=logfmt"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    lines: queue.Queue = queue.Queue()

    def drain():  # süreç boyunca okunur; yoksa boru dolunca ngrok durur
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=drain, daemon=True).start()
    deadline = time.monotonic() + START_TIMEOUT
    while (left := deadline - time.monotonic()) > 0:
        try:
            line = lines.get(timeout=left)
        except queue.Empty:
            break
        if line is None:
            break
        if m := re.search(r"\burl=\"?(https://[^\s\"]+)", line):
            return process, m[1], None
        if m := re.search(r"ERR_NGROK_\d+", line):
            stop(process)
            return process, None, m[0]
    stop(process)
    return process, None, "yanıt yok"


def start(port: int) -> tuple:
    """Tüneli açar. Döner: (süreç, https adresi). ngrok hesabı bağlı değilse anahtarı sorar."""
    ngrok = find_ngrok()
    for attempt in range(2):
        process, address, error = _launch(ngrok, port)
        if address:
            return process, address
        if error not in TOKEN_ERRORS or attempt:
            break
        print("\nngrok hesabınız bu bilgisayara bağlı değil (yalnız ilk seferde gerekir).\n"
              "https://dashboard.ngrok.com/get-started/your-authtoken sayfasındaki anahtarı kopyalayın.")
        token = input("Anahtarı buraya yapıştırıp Enter'a basın: ").strip().strip("\"'")
        token = token.split()[-1] if token else ""  # tam komut yapıştırılmış olabilir
        if not re.fullmatch(r"[A-Za-z0-9_-]{20,}", token):
            sys.exit("Bu bir ngrok anahtarına benzemiyor.")
        subprocess.run([ngrok, "config", "add-authtoken", token], check=True, stdout=subprocess.DEVNULL)
    if error == "ERR_NGROK_334":
        sys.exit("ngrok adresiniz şu anda başka bir programda açık. Onu kapatıp yeniden deneyin.")
    sys.exit(f"ngrok açılamadı ({error}). Ayrıntı: https://ngrok.com/docs/errors")


def keep_awake() -> None:
    """Pencere açıkken Windows uykuya geçmesin (ekran kapanabilir)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
