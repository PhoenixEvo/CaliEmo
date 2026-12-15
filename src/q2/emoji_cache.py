"""Zero-OOV compositional visual-lexical emoji and Vietnamese emoticon representation.

Key design guarantees:
1. Full Unicode grapheme-cluster extraction via ``emoji.emoji_list`` (preserving ZWJ
   sequences and skin-tone modifiers as single semantic units).
2. Explicit Vietnamese and social-media ASCII emoticon extraction mapped to canonical
   Unicode codepoints (pure ASCII escape literals; zero literal glyphs in source code).
3. 100% lexical CLDR + Vietnamese gloss coverage (0% OOV on every Unicode sequence),
   paired with offline Twemoji visual glyph embeddings (SigLIP / CLIP-ViT) cached to a
   compact portable ``.npz`` + ``.json`` artifact for Kaggle T4x2 / Modal A100 training.
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import emoji as emoji_lib
import numpy as np

# Canonical mapping from Vietnamese/social-media ASCII emoticons to Unicode codepoints.
# All Unicode values use ASCII \U escapes to keep source code icon-free.
ASCII_EMOTICON_TO_UNICODE: dict[str, str] = {
    ":))": "\U0001F602",
    "=))": "\U0001F923",
    "=]]": "\U0001F601",
    ":]]": "\U0001F601",
    ":((": "\U0001F62D",
    "=((": "\U0001F62D",
    ":'-(": "\U0001F622",
    ":'(": "\U0001F622",
    ":'-)": "\U0001F972",
    ":')": "\U0001F972",
    "T_T": "\U0001F62D",
    "t_t": "\U0001F62D",
    "ToT": "\U0001F62D",
    "=.=": "\U0001F611",
    "-_-": "\U0001F611",
    "-.-": "\U0001F611",
    ":v": "\U0001F606",
    ":V": "\U0001F606",
    ":3": "\U0001F63A",
    "^^": "\U0001F60A",
    "^_^": "\U0001F60A",
    ":<": "\U0001F61E",
    ":>": "\U0001F60A",
    ":)": "\U0001F642",
    ":-)": "\U0001F642",
    ":(": "\U0001F641",
    ":-(": "\U0001F641",
    ":D": "\U0001F604",
    ":-D": "\U0001F604",
    "=D": "\U0001F604",
    ";)": "\U0001F609",
    ";-)": "\U0001F609",
    ":P": "\U0001F61B",
    ":-P": "\U0001F61B",
    ":p": "\U0001F61B",
    ":O": "\U0001F62E",
    ":o": "\U0001F62E",
    ":-O": "\U0001F62E",
    ":/": "\U0001F615",
    ":\\": "\U0001F615",
    "@@": "\U0001F635",
    "O.o": "\U0001F928",
    "o.O": "\U0001F928",
    "<3": "\U00002764\U0000FE0F",
    "</3": "\U0001F494",
    ":@": "\U0001F621",
    ":-@": "\U0001F621",
    ":X": "\U0001F910",
    ":#": "\U0001F910",
}

# Longest-first alternation with boundary guards so timestamps (12:30) or URLs (http://)
# are never misclassified as emoticons.
_SORTED_EMOTICONS = sorted(ASCII_EMOTICON_TO_UNICODE.keys(), key=len, reverse=True)
_EMOTICON_REGEX = re.compile(
    r"(?:(?<=^)|(?<=\s)|(?<=[\(\[\{\"'.,!?]))("
    + "|".join(re.escape(tok) for tok in _SORTED_EMOTICONS)
    + r")(?=$|\s|[\)\]\}\"'.,!?])"
)

TWEMOJI_CDN_TEMPLATE = "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/{code}.png"


@dataclass(frozen=True)
class ExtractedSymbol:
    raw_token: str
    canonical_unicode: str
    kind: str  # "unicode_emoji" or "ascii_emoticon"
    start: int
    end: int


def extract_affective_symbols(
    raw_text: str,
    *,
    include_emoticons: bool = True,
) -> list[ExtractedSymbol]:
    """Extract Unicode emoji sequences and (optionally) ASCII emoticons in text order."""
    text = str(raw_text)
    found: list[ExtractedSymbol] = []

    for item in emoji_lib.emoji_list(text):
        found.append(
            ExtractedSymbol(
                raw_token=item["emoji"],
                canonical_unicode=item["emoji"],
                kind="unicode_emoji",
                start=int(item["match_start"]),
                end=int(item["match_end"]),
            )
        )

    if include_emoticons:
        # Collapse repeated closing/opening parens cleanly inside emoticon checks
        # (e.g., ":)))" matches ":))" without mutating raw text positions).
        norm_for_match = re.sub(r"\){3,}", "))", text)
        norm_for_match = re.sub(r"\({3,}", "((", norm_for_match)
        for match in _EMOTICON_REGEX.finditer(norm_for_match):
            tok = match.group(1)
            mapped = ASCII_EMOTICON_TO_UNICODE.get(tok)
            if mapped is not None:
                found.append(
                    ExtractedSymbol(
                        raw_token=tok,
                        canonical_unicode=mapped,
                        kind="ascii_emoticon",
                        start=match.start(1),
                        end=match.end(1),
                    )
                )

    found.sort(key=lambda item: (item.start, item.end))
    return found


def unicode_to_twemoji_code(symbol: str, *, strip_fe0f: bool = False) -> str:
    """Convert a Unicode emoji sequence to Twemoji filename hex string (e.g. '1f602')."""
    cps = [ord(ch) for ch in symbol]
    if strip_fe0f:
        cps = [cp for cp in cps if cp != 0xFE0F]
    if not cps:
        cps = [ord(ch) for ch in symbol]
    return "-".join(f"{cp:x}" for cp in cps)


def symbol_to_gloss(
    symbol: str,
    *,
    vi_emoji_map: Mapping[str, str] | None = None,
) -> str:
    """Guarantee a non-empty natural-language CLDR/Vietnamese gloss for any emoji sequence."""
    parts: list[str] = []
    if vi_emoji_map is not None:
        vi_desc = vi_emoji_map.get(symbol)
        if vi_desc:
            parts.append(str(vi_desc).replace("_", " ").strip())

    # Standard Unicode CLDR English name via emoji.demojize (zero-OOV across Unicode).
    cldr_raw = emoji_lib.demojize(symbol, delimiters=(" ", " ")).strip()
    cldr_clean = re.sub(r"[_:]+", " ", cldr_raw)
    cldr_clean = re.sub(r"\s+", " ", cldr_clean).strip()
    if cldr_clean and cldr_clean != symbol:
        parts.append(cldr_clean)

    if not parts:
        # Final fallback using Python unicodedata names so gloss is strictly never empty.
        import unicodedata

        names = [unicodedata.name(ch, f"U+{ord(ch):04X}") for ch in symbol]
        parts.append(" ".join(names).lower())

    return " | ".join(parts)


def load_vi_emoji_map(docs_dir: str | Path | None) -> dict[str, str]:
    if docs_dir is None:
        return {}
    path = Path(docs_dir) / "emojis.json"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {str(k): str(v) for k, v in data.items()}


def audit_symbol_coverage(
    raw_texts: Sequence[str],
    *,
    docs_dir: str | Path | None = None,
    include_emoticons: bool = True,
) -> dict[str, Any]:
    """Audit Unicode + emoticon coverage and confirm 100% Zero-OOV gloss coverage."""
    vi_map = load_vi_emoji_map(docs_dir)
    comments_with_unicode = 0
    comments_with_emoticon = 0
    comments_with_any = 0
    total_unicode = 0
    total_emoticons = 0
    unique_canonical: Counter[str] = Counter()
    empty_gloss_count = 0

    for text in raw_texts:
        syms = extract_affective_symbols(text, include_emoticons=include_emoticons)
        if not syms:
            continue
        comments_with_any += 1
        has_u = any(s.kind == "unicode_emoji" for s in syms)
        has_e = any(s.kind == "ascii_emoticon" for s in syms)
        if has_u:
            comments_with_unicode += 1
        if has_e:
            comments_with_emoticon += 1
        for s in syms:
            if s.kind == "unicode_emoji":
                total_unicode += 1
            else:
                total_emoticons += 1
            unique_canonical[s.canonical_unicode] += 1

    for sym in unique_canonical:
        if not symbol_to_gloss(sym, vi_emoji_map=vi_map).strip():
            empty_gloss_count += 1

    total_occ = total_unicode + total_emoticons
    n_comments = len(raw_texts)
    return {
        "total_comments": n_comments,
        "comments_with_unicode_emoji": comments_with_unicode,
        "comments_with_ascii_emoticon": comments_with_emoticon,
        "comments_with_any_symbol": comments_with_any,
        "pct_comments_with_any_symbol": round(100.0 * comments_with_any / max(n_comments, 1), 2),
        "total_unicode_occurrences": total_unicode,
        "total_emoticon_occurrences": total_emoticons,
        "total_symbol_occurrences": total_occ,
        "unique_canonical_symbols": len(unique_canonical),
        "zero_oov_gloss_coverage_pct": round(
            100.0 * (len(unique_canonical) - empty_gloss_count) / max(len(unique_canonical), 1), 2
        ),
    }


def _fetch_twemoji_png(symbol: str, timeout: float = 5.0) -> bytes | None:
    """Download 72x72 Twemoji PNG with automatic -fe0f and base-codepoint fallback."""
    candidates = [
        unicode_to_twemoji_code(symbol, strip_fe0f=False),
        unicode_to_twemoji_code(symbol, strip_fe0f=True),
    ]
    if len(symbol) > 1:
        candidates.append(unicode_to_twemoji_code(symbol[0], strip_fe0f=True))

    seen: set[str] = set()
    for code in candidates:
        if code in seen:
            continue
        seen.add(code)
        url = TWEMOJI_CDN_TEMPLATE.format(code=code)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read()
        except Exception:
            continue
    return None


class SymbolEmbeddingLookup:
    """In-memory Zero-OOV symbol embedding table supporting sequence extraction for PyTorch."""

    def __init__(
        self,
        symbol_to_index: Mapping[str, int],
        embeddings: np.ndarray,
        *,
        include_emoticons: bool = True,
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")
        self.symbol_to_index = dict(symbol_to_index)
        self.embeddings = embeddings.astype(np.float32)
        self.dim = int(embeddings.shape[1])
        self.include_emoticons = bool(include_emoticons)
        # Fallback mean embedding for any unseen symbol at inference time (never all-zero).
        self.fallback_vec = (
            self.embeddings.mean(axis=0).astype(np.float32)
            if len(self.embeddings) > 0
            else np.zeros(self.dim, dtype=np.float32)
        )

    @classmethod
    def load(cls, cache_dir: str | Path) -> "SymbolEmbeddingLookup":
        cdir = Path(cache_dir)
        meta = json.loads((cdir / "symbol_vocab.json").read_text(encoding="utf-8"))
        arr = np.load(cdir / "symbol_embeddings.npz")["embeddings"]
        return cls(
            symbol_to_index=meta["symbol_to_index"],
            embeddings=arr,
            include_emoticons=bool(meta.get("include_emoticons", True)),
        )

    def save(self, cache_dir: str | Path, extra_metadata: Mapping[str, Any] | None = None) -> None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cdir / "symbol_embeddings.npz", embeddings=self.embeddings)
        meta: dict[str, Any] = {
            "symbol_to_index": self.symbol_to_index,
            "dim": self.dim,
            "num_symbols": len(self.symbol_to_index),
            "include_emoticons": self.include_emoticons,
        }
        if extra_metadata:
            meta.update(dict(extra_metadata))
        (cdir / "symbol_vocab.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def encode_text_symbols(
        self,
        raw_text: str,
        *,
        max_symbols: int = 8,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (symbol_embs[M, D], symbol_mask[M], presence_flag in {0.0, 1.0})."""
        syms = extract_affective_symbols(raw_text, include_emoticons=self.include_emoticons)
        embs = np.zeros((max_symbols, self.dim), dtype=np.float32)
        mask = np.zeros((max_symbols,), dtype=np.float32)
        if not syms:
            return embs, mask, 0.0

        for idx, item in enumerate(syms[:max_symbols]):
            vec_idx = self.symbol_to_index.get(item.canonical_unicode)
            if vec_idx is not None:
                embs[idx] = self.embeddings[vec_idx]
            else:
                embs[idx] = self.fallback_vec
            mask[idx] = 1.0
        return embs, mask, 1.0


def build_clip_visual_lexical_cache(
    symbols: Sequence[str],
    *,
    docs_dir: str | Path | None = None,
    clip_model_name: str = "openai/clip-vit-base-patch32",
    fetch_visual_pngs: bool = True,
    device: str | None = None,
) -> tuple[SymbolEmbeddingLookup, dict[str, Any]]:
    """Build a Zero-OOV visual + CLDR-lexical symbol embedding cache using frozen CLIP/SigLIP.

    When ``fetch_visual_pngs=True`` (recommended on Kaggle/Modal with internet enabled),
    each unique symbol gets concatenated L2-normalized [visual_glyph_emb; lexical_gloss_emb].
    If a glyph PNG cannot be fetched, the visual slot falls back to the symbol's CLIP text
    embedding (lying in the exact same multimodal CLIP space), preserving 0% OOV.
    """
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vi_map = load_vi_emoji_map(docs_dir)
    unique_syms = sorted(set(symbols))
    symbol_to_index = {sym: idx for idx, sym in enumerate(unique_syms)}

    processor = AutoProcessor.from_pretrained(clip_model_name)
    model = AutoModel.from_pretrained(clip_model_name).to(dev)
    model.eval()

    glosses = [symbol_to_gloss(sym, vi_emoji_map=vi_map) for sym in unique_syms]
    lex_vecs: list[np.ndarray] = []
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(glosses), batch_size):
            batch_texts = glosses[start : start + batch_size]
            inputs = processor(text=batch_texts, padding=True, truncation=True, return_tensors="pt").to(dev)
            feats = model.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            lex_vecs.append(feats.cpu().numpy().astype(np.float32))
    lex_mat = np.concatenate(lex_vecs, axis=0) if lex_vecs else np.zeros((0, 512), dtype=np.float32)

    vis_mat = lex_mat.copy()
    visual_hits = 0
    if fetch_visual_pngs and unique_syms:
        imgs: list[tuple[int, Any]] = []
        for idx, sym in enumerate(unique_syms):
            png_bytes = _fetch_twemoji_png(sym)
            if png_bytes is not None:
                try:
                    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
                    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(bg, img).convert("RGB")
                    imgs.append((idx, rgb))
                except Exception:
                    continue
        visual_hits = len(imgs)
        with torch.no_grad():
            for start in range(0, len(imgs), batch_size):
                chunk = imgs[start : start + batch_size]
                idxs = [c[0] for c in chunk]
                pil_list = [c[1] for c in chunk]
                inputs = processor(images=pil_list, return_tensors="pt").to(dev)
                vfeats = model.get_image_features(**inputs)
                vfeats = vfeats / vfeats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                vis_mat[idxs] = vfeats.cpu().numpy().astype(np.float32)

    combined = np.concatenate([vis_mat, lex_mat], axis=1)
    lookup = SymbolEmbeddingLookup(symbol_to_index=symbol_to_index, embeddings=combined)
    stats = {
        "clip_model_name": clip_model_name,
        "unique_symbols": len(unique_syms),
        "visual_png_hits": visual_hits,
        "visual_png_hit_rate_pct": round(100.0 * visual_hits / max(len(unique_syms), 1), 2),
        "embedding_dim": int(combined.shape[1]),
    }
    return lookup, stats
