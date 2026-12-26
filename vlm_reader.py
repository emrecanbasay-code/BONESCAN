"""MSK-LLaVA üçüncü okuyucu (isteğe bağlı).

Model: ECOFRI/MSK-LLaVA (arXiv 2611.39669). Kas-iskelet grafisinden İngilizce rapor
yazan 1,9 milyar parametreli görüntü-dil modeli. Ağırlıklar CC BY-NC 4.0: ticari
kullanım yasaktır. Yaklaşık 7,7 GB indirilir, çalışırken yaklaşık 5 GB bellek ister.

Rapordan yalnızca "kırık var / yok" oyu alınır. Raporun ayrıntıları (kemik adı, alçı,
implant, ameliyat öyküsü) sık sık yanlıştır; kırığın yerini YOLOv7 gösterir.

BONESCAN_MSK=1 ile açılır. BONESCAN_MSK_PATH yerel bir klasör ya da Hugging Face
kimliği olabilir.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

MODEL_ID = os.environ.get("BONESCAN_MSK_PATH", "ECOFRI/MSK-LLaVA")
SIZE = 1024
# Eğitimdeki 16 bit normalizasyonun 8 bit karşılığı (model kartı)
MEAN, STD = 16250.71 / 256.0, 17877.68 / 256.0
MAX_NEW_TOKENS = 110

SYSTEM = ("You are an expert radiologist specializing in musculoskeletal X-rays. "
          "Provide accurate and concise analyses based on the input data.")
USER = "Illustrate the plain radiograph through a descriptive explanation."


def enabled() -> bool:
    return os.environ.get("BONESCAN_MSK", "").strip().lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------ rapor -> oy

_NEGATED = re.compile(
    r"\bno\b[^.]*fractur|\bwithout\b[^.]*fractur|fractur\w*[^.]*\bnot (?:seen|identified|noted|evident|visible)"
    r"|negative for[^.]*fractur")
_OLD_ONLY = re.compile(
    r"\b(?:prior|previous|old|healed|history of)\b(?:\s+[\w-]+){0,3}\s+fractur")


def report_flags_fracture(report: str) -> bool:
    """Rapor yeni bir kırıktan söz ediyor mu? Olumsuz ve eski kırık cümleleri sayılmaz."""
    for sentence in re.split(r"(?<=[.;])\s+", report.replace("\n", " ")):
        s = sentence.lower()
        if "fractur" not in s or _NEGATED.search(s) or _OLD_ONLY.search(s):
            continue
        return True
    return False


# ------------------------------------------------------------ model

def _build(config):
    import torch
    from timm.models.convnext import ConvNeXt
    from transformers import Qwen3ForCausalLM

    class Reader(Qwen3ForCausalLM):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.vision_encoder = ConvNeXt(
                in_chans=3, num_classes=0, global_pool="avg", depths=[3, 3, 27, 3],
                dims=[192, 384, 768, 1536], ls_init_value=1e-6, norm_eps=1e-6)
            self.projector = torch.nn.Sequential(
                torch.nn.Linear(1536, cfg.hidden_size), torch.nn.GELU(),
                torch.nn.Linear(cfg.hidden_size, cfg.hidden_size))

    # Boş (meta) kur: ağırlıklar bir kez belleğe girsin, iki kez değil.
    with torch.device("meta"):
        return Reader(config)


class MskReader:
    def __init__(self, path: str = MODEL_ID):
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer, GenerationConfig, Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        folder = Path(path)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download
            folder = Path(snapshot_download(path, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"]))

        gpu = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 6e9
        self.device = "cuda:0" if gpu else "cpu"
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        known = Qwen3Config().to_dict().keys() - {"model_type", "architectures"}
        config = Qwen3Config(**{k: v for k, v in raw.items() if k in known})
        config._attn_implementation = "sdpa"
        model = _build(config)

        # Tüm ağırlıklar bfloat16: bellek yarıya iner.
        state = {}
        for shard in sorted(folder.glob("*.safetensors")):
            with safe_open(str(shard), "pt") as f:
                for name in f.keys():
                    if name.startswith("model.vision_tower0.head."):
                        continue
                    new = (name.replace("model.vision_tower0.trunk.", "vision_encoder.")
                           .replace("model.mm_projector0.", "projector."))
                    state[new] = f.get_tensor(name).to(device=self.device, dtype=torch.bfloat16, copy=True)
        if config.tie_word_embeddings:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        model.tie_weights()
        # Kayıtlı olmayan tampon meta aygıtta kaldı; yeniden hesapla.
        model.model.rotary_emb = Qwen3RotaryEmbedding(config).to(self.device)
        model.generation_config = GenerationConfig.from_pretrained(folder)
        model.config.use_cache = model.generation_config.use_cache = True
        self.model = model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(folder)

    @staticmethod
    def preprocess(rgb: np.ndarray):
        """Siyah dolguyla kare, eksen devriği (eğitimdeki okuyucu gibi), 1024x1024."""
        import torch
        import torch.nn.functional as F
        from PIL import Image

        gray = np.asarray(Image.fromarray(rgb).convert("L"))
        h, w = gray.shape
        side = max(h, w)
        canvas = np.zeros((side, side), np.float32)
        top, left = (side - h) // 2, (side - w) // 2
        canvas[top:top + h, left:left + w] = gray
        x = torch.from_numpy(canvas.T.copy())[None, None]
        x = (F.interpolate(x, size=(SIZE, SIZE), mode="area") - MEAN) / STD
        return x.repeat(1, 3, 1, 1)

    def report(self, rgb: np.ndarray, protocol: str = "") -> str:
        import torch

        with torch.inference_mode():
            m, tok = self.model, self.tokenizer
            feats = m.vision_encoder.forward_features(self.preprocess(rgb).to(self.device, torch.bfloat16))
            pooled = m.vision_encoder.forward_head(feats).unsqueeze(1)
            visual = m.projector(torch.cat([pooled, feats.flatten(2).transpose(1, 2)], 1))[0]
            before = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{USER}\n{protocol}")
            after = "<|im_end|>\n<|im_start|>assistant\n"
            embed = m.get_input_embeddings()

            def text(t):
                return embed(torch.tensor(tok.encode(t, add_special_tokens=False), device=self.device))

            x = torch.cat([text(before), visual, text(after)])[None]
            out = m.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=self.device),
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            answer = tok.decode(out[0], skip_special_tokens=True).strip()
        return re.sub(r"^<think>\s*</think>\s*", "", answer)

    def predict(self, rgb: np.ndarray, protocol: str = "") -> dict:
        report = self.report(rgb, protocol)
        return {"fracture": report_flags_fracture(report), "report": report}


# ------------------------------------------------------------ oylama

def vote(yolo: bool, clf_probability: float, clf_threshold: float, msk: bool) -> dict:
    """Üç okuyucunun oyu: 2-3 = kırık şüphesi, 1 = hekim baksın, 0 = bulgu yok."""
    votes = {"yolo": bool(yolo), "convnext": bool(clf_probability >= clf_threshold), "msk": bool(msk)}
    n = sum(votes.values())
    level = "suspect" if n >= 2 else "review" if n == 1 else "clear"
    return {"count": n, "level": level, "votes": votes}
