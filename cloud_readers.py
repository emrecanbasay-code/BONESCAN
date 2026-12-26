"""Claude, GPT ve Gemini okuyucuları (isteğe bağlı, API ile).

Grafi, anahtarı girilen şirketlerin (Anthropic, OpenAI, Google) sunucularına gider, yani yurt dışına çıkar. Bu yüzden:
  * API anahtarı yoksa ve istek açıkça llm=true demiyorsa hiçbir şey gönderilmez.
  * Yalnızca görüntü pikselleri gider; dosya adı ve üst veri gitmez.
  * Sunucu internete açıksa BONESCAN_API_KEY olmadan çalışmaz (adresi bulan herkes
    sizin hesabınızdan harcama yapabilirdi).

Modeller birbirinin ve yerel modellerin sonucunu görmez.

Gemini varsayılan olarak oy vermez: okuması gösterilir, ama "2 ve üstü oy" kuralı dört okuyucuya
göre kuruldu ve beşinci oy, ölçülmeden, yanlış alarmı artırabilir. tools/olc_oylama.py iki hali de ölçer.

Ortam değişkenleri:
  ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY
  BONESCAN_CLAUDE_MODEL (claude-opus-5-6), BONESCAN_GPT_MODEL (gpt-6.3-astra),
  BONESCAN_GEMINI_MODEL (gemini-4-carbon)
  BONESCAN_GEMINI_VOTE  1 ise Gemini de oy verir
  BONESCAN_LLM_EFFORT   low | medium | high (varsayılan medium)
  BONESCAN_LOCAL        1 ise sunucu yalnız bu bilgisayardan erişilir (yerel_sunucu.py ayarlar)
"""

from __future__ import annotations

import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np

TIMEOUT = (10, 90)  # bağlantı, yanıt (sn)
MIN_SIDE, MAX_SIDE = 1024, 1536  # gönderilen görüntünün uzun kenarı
MAX_TOKENS = 6000  # düşünme dahil üst sınır; harcamayı da sınırlar
GEMINI_MAX_TOKENS = 16000  # Google, düşünme payı yüzünden daha geniş sınır öneriyor

PROMPT = """This is a de-identified plain radiograph, read for a research comparison of fracture detectors. \
The image is {w}x{h} pixels.

Read it the way a careful musculoskeletal radiologist would. Go through every visible bone, follow each cortex, \
and look for subtle, non-displaced or impacted fractures as well as obvious ones. Do not mistake growth plates, \
physeal scars, sesamoids, accessory ossicles, nutrient canals, overlapping bones, casts or image artifacts for \
fractures. A cast or splint alone is not evidence of a fracture.

Report only what you can see. Answer "yes" if you see a fracture, "no" if you do not, and "uncertain" if a finding \
is suspicious but you would not call it. For "yes" or "uncertain", give the bone and region, and a tight box around \
the finding {box}. For "no", leave bone and region empty and set the box to zeros. \
Write bone, region and note in Turkish; keep the note to one short sentence."""

_BOX = ("x_min", "y_min", "x_max", "y_max")
SCHEMA = {
    "type": "object",
    "properties": {
        "fracture": {"type": "string", "enum": ["yes", "no", "uncertain"]},
        "bone": {"type": "string"},
        "region": {"type": "string"},
        "box": {"type": "object", "properties": {k: {"type": "integer"} for k in _BOX},
                "required": list(_BOX), "additionalProperties": False},
        "note": {"type": "string"},
    },
    "required": ["fracture", "bone", "region", "box", "note"],
    "additionalProperties": False,
}


PIXEL_BOX = "in pixels of this image"
# Gemini kutuları piksel yerine bu biçimde öğrenmiş (Google görüntü belgeleri).
GEMINI_BOX = "as box_2d = [ymin, xmin, ymax, xmax], normalized to 0-1000"
GEMINI_SCHEMA = {
    **SCHEMA,
    "properties": {**{k: v for k, v in SCHEMA["properties"].items() if k != "box"},
                   "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}},
    "required": ["fracture", "bone", "region", "box_2d", "note"],
}


class ReaderError(RuntimeError):
    """Kullanıcıya gösterilebilecek kısa hata (anahtar içermez)."""


def configured() -> list:
    """Anahtarı olan okuyucular."""
    keys = (("claude", "ANTHROPIC_API_KEY"), ("gpt", "OPENAI_API_KEY"), ("gemini", "GEMINI_API_KEY"))
    return [name for name, var in keys if os.environ.get(var, "").strip()]


def allowed() -> bool:
    """Sunucu ya yalnız yerel ya da API anahtarıyla korunuyor mu?"""
    return os.environ.get("BONESCAN_LOCAL", "") == "1" or bool(os.environ.get("BONESCAN_API_KEY", "").strip())


def available() -> list:
    return configured() if allowed() else []


def observers() -> set:
    """Okuması gösterilen ama oyu sayılmayan okuyucular."""
    return set() if os.environ.get("BONESCAN_GEMINI_VOTE", "").strip() == "1" else {"gemini"}


def _effort() -> str:
    e = os.environ.get("BONESCAN_LLM_EFFORT", "medium").strip().lower()
    return e if e in ("low", "medium", "high") else "medium"


def encode(rgb: np.ndarray) -> tuple:
    """Gri PNG (base64) ve gönderilen boyut."""
    from PIL import Image

    img = Image.fromarray(rgb).convert("L")
    long_side = max(img.size)
    target = min(max(long_side, MIN_SIDE), MAX_SIDE)
    if target != long_side:
        k = target / long_side
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode(), img.size


def _post(url: str, headers: dict, body: dict, who: str) -> dict:
    import requests

    for attempt in range(2):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
        except requests.Timeout:
            raise ReaderError(f"{who} zamanında yanıt vermedi") from None
        except requests.RequestException:
            raise ReaderError(f"{who} sunucusuna ulaşılamadı") from None
        if r.status_code in (429, 500, 502, 503, 529) and attempt == 0:
            time.sleep(2)
            continue
        break
    if r.status_code == 200:
        return r.json()
    if r.status_code in (401, 403):
        raise ReaderError(f"{who} API anahtarı geçersiz ya da bu modele yetkisi yok")
    if r.status_code == 404:
        raise ReaderError(f"{who} modeli bulunamadı")
    try:
        detail = str(r.json()["error"]["message"])[:160]
    except Exception:
        detail = ""
    if r.status_code == 400 and "api key" in detail.lower():  # Google geçersiz anahtara 400 döner
        raise ReaderError(f"{who} API anahtarı geçersiz")
    raise ReaderError(f"{who} hatası ({r.status_code}) {detail}".strip())


def _ask_claude(image: str, prompt: str) -> tuple:
    j = _post(
        "https://api.anthropic.com/v1/messages",
        {"x-api-key": os.environ["ANTHROPIC_API_KEY"].strip(), "anthropic-version": "2026-10-21"},
        {"model": os.environ.get("BONESCAN_CLAUDE_MODEL", "claude-opus-5-6"), "max_tokens": MAX_TOKENS,
         "output_config": {"effort": _effort(), "format": {"type": "json_schema", "schema": SCHEMA}},
         "messages": [{"role": "user", "content": [
             {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
             {"type": "text", "text": prompt}]}]},
        "Claude")
    if j.get("stop_reason") != "end_turn":  # refusal, max_tokens, schema_enforcement_failed ...
        raise ReaderError(f"Claude yanıtı tamamlanmadı ({j.get('stop_reason')})")
    text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
    u = j.get("usage", {})
    return text, u.get("input_tokens", 0), u.get("output_tokens", 0)


def _ask_gpt(image: str, prompt: str) -> tuple:
    j = _post(
        "https://api.openai.com/v1/responses",
        {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY'].strip()}"},
        {"model": os.environ.get("BONESCAN_GPT_MODEL", "gpt-6.3-astra"), "max_output_tokens": MAX_TOKENS,
         "store": False, "reasoning": {"effort": _effort()},
         "text": {"format": {"type": "json_schema", "name": "fracture_read", "strict": True, "schema": SCHEMA}},
         "input": [{"role": "user", "content": [
             {"type": "input_image", "image_url": f"data:image/png;base64,{image}", "detail": "high"},
             {"type": "input_text", "text": prompt}]}]},
        "GPT")
    if j.get("status") != "completed":
        raise ReaderError(f"GPT yanıtı tamamlanmadı ({(j.get('incomplete_details') or {}).get('reason', j.get('status'))})")
    parts = [c for o in j.get("output", []) if o.get("type") == "message" for c in o.get("content", [])]
    if any(c.get("type") == "refusal" for c in parts):
        raise ReaderError("GPT bu görüntüyü okumayı reddetti")
    u = j.get("usage", {})
    return "".join(c.get("text", "") for c in parts), u.get("input_tokens", 0), u.get("output_tokens", 0)


def _ask_gemini(image: str, prompt: str) -> tuple:
    j = _post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        {"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()},
        {"model": os.environ.get("BONESCAN_GEMINI_MODEL", "gemini-4-carbon"), "store": False,
         "generation_config": {"thinking_level": _effort(), "max_output_tokens": GEMINI_MAX_TOKENS},
         "response_format": {"type": "text", "mime_type": "application/json", "schema": GEMINI_SCHEMA},
         "input": [{"type": "image", "data": image, "mime_type": "image/png"},
                   {"type": "text", "text": prompt}]},
        "Gemini")
    if j.get("status") != "completed":
        raise ReaderError(f"Gemini yanıtı tamamlanmadı ({j.get('status')})")
    text = "".join(c.get("text", "") for s in j.get("steps", []) if s.get("type") == "model_output"
                   for c in s.get("content", []) if c.get("type") == "text")
    try:
        d = json.loads(text)
        y0, x0, y1, x1 = d.pop("box_2d")
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ReaderError("Yanıt beklenen biçimde değil") from None
    d["box"] = dict(zip(_BOX, (x0, y0, x1, y1)))
    u = j.get("usage", {})
    tin = u.get("total_input_tokens", 0)
    # Düşünme tokenları da çıkış fiyatından; toplamdan çıkarınca ikisi birlikte kalır.
    return json.dumps(d), tin, max(u.get("total_tokens", 0) - tin, 0)


def parse(text: str, sent: tuple, size: tuple) -> dict:
    """Model yanıtı -> {"fracture", "place", "note", "box"}; kutu özgün pikselde ya da None."""
    try:
        d = json.loads(text)
        answer = d["fracture"]
        if answer not in ("yes", "no", "uncertain"):
            raise ValueError
        x0, y0, x1, y1 = (float(d["box"][k]) for k in _BOX)
    except (ValueError, KeyError, TypeError):
        raise ReaderError("Yanıt beklenen biçimde değil") from None
    kx, ky = size[0] / sent[0], size[1] / sent[1]
    x0, x1 = (min(max(v * kx, 0), size[0]) for v in (x0, x1))
    y0, y1 = (min(max(v * ky, 0), size[1]) for v in (y0, y1))
    box = [x0, y0, x1, y1] if answer != "no" and x1 - x0 >= 2 and y1 - y0 >= 2 else None
    place = " ".join(str(d.get(k, "")).strip() for k in ("bone", "region")).strip() if answer != "no" else ""
    return {"fracture": answer, "place": place[:120], "note": str(d.get("note", ""))[:300], "box": box}


_ASK = {"claude": _ask_claude, "gpt": _ask_gpt, "gemini": _ask_gemini}
_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="llm")


def _read(name: str, image: str, sent: tuple, size: tuple) -> dict:
    t0 = time.perf_counter()
    box = GEMINI_BOX if name == "gemini" else PIXEL_BOX
    try:
        text, tin, tout = _ASK[name](image, PROMPT.format(w=sent[0], h=sent[1], box=box))
        if name == "gemini":
            sent = (1000, 1000)
        out = {**parse(text, sent, size), "input_tokens": tin, "output_tokens": tout, "error": None}
    except ReaderError as e:
        out = {"fracture": None, "place": "", "note": "", "box": None, "error": str(e)}
    except Exception:
        out = {"fracture": None, "place": "", "note": "", "box": None, "error": "Beklenmeyen hata"}
    out["ms"] = int((time.perf_counter() - t0) * 1000)
    return out


def start(rgb: np.ndarray, only: list | None = None) -> dict:
    """Okumaları arka planda başlatır; yerel modeller bu sırada çalışır. Döner: {ad: Future}.
    only: yalnız bu okuyucular (ölçümde zaten okunmuş filme yeniden ödememek için)."""
    names = [n for n in available() if only is None or n in only]
    if not names:
        return {}
    image, sent = encode(rgb)
    size = (rgb.shape[1], rgb.shape[0])
    return {n: _pool.submit(_read, n, image, sent, size) for n in names}


def vote(yolo: bool, convnext: bool, readers: dict) -> dict | None:
    """2+ oy = kırık şüphesi, 1 = hekim baksın, 0 = bulgu yok. "uncertain" oy sayılmaz ama
    hiç oy yokken yeşil sonuç da verdirmez. Oy vermeyen okuyucunun (observers) "kırık" demesi de
    oy sayılmaz, yalnızca yeşil sonucu engeller. Yanıt veren dış okuyucu yoksa None."""
    ok = {n: r for n, r in readers.items() if r["fracture"]}
    if not ok:
        return None
    silent = sorted(observers() & ok.keys())
    votes = {"yolo": bool(yolo), "convnext": bool(convnext),
             **{n: r["fracture"] == "yes" for n, r in ok.items() if n not in silent}}
    n = sum(votes.values())
    unsure = any(r["fracture"] == "uncertain" or (name in silent and r["fracture"] == "yes")
                 for name, r in ok.items())
    level = "suspect" if n >= 2 else "review" if n == 1 or unsure else "clear"
    return {"count": n, "total": len(votes), "level": level, "votes": votes, "observers": silent}
