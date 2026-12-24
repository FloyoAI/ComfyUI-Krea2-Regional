"""Shared helpers for Krea2 regional nodes: caption parsing, mask
rasterization (rect + polygon), LoRA tag extraction and loading, prompt
encoding. Imported by the canvas builder and the optional Ideogram bridge."""

from __future__ import annotations

import json
import logging
import math
import re

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# caption parsing
# ---------------------------------------------------------------------------


def _loads_caption(text: str):
    """Parse the caption JSON; tolerate markdown fences and stray prose."""
    if not text or not text.strip():
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
    try:
        data = json.loads(s)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if 0 <= a < b:
            try:
                data = json.loads(s[a:b + 1])
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
    return None


_CAPTION_PARTS = {"high_level_description", "style_description",
                  "compositional_deconstruction"}


def _read_caption(text: str):
    """FLOYO: _loads_caption, but a caption whose regions or LoRAs would be
    missing is an error. The run went on without them. None: not a caption."""
    cap = _loads_caption(text)
    if cap is None:
        if re.search(r'\{\s*"', text or ""):
            raise ValueError(
                "The caption is not complete JSON, so its regions and LoRAs "
                "would be missing. Make it again, with a higher token limit "
                "if a language model writes it.")
        return None
    cd = cap.get("compositional_deconstruction") or {}
    elements = (cd.get("elements") or []) if isinstance(cd, dict) else None
    fits = (_CAPTION_PARTS & cap.keys() and isinstance(elements, list)
            and isinstance(cap.get("style_description") or {}, dict))
    if fits:
        read = [cap.get("high_level_description"), cd.get("background")]
        read += [e.get("desc") for e in elements if isinstance(e, dict)]
        tags = lambda part: len(_extract_lora_tags(part)[1])
        fits = tags(text) <= tags(json.dumps(read))
    if not fits:
        raise ValueError(
            "The caption is not in the expected form, so its regions or LoRAs "
            "would be missing. The regions belong into "
            "compositional_deconstruction > elements, each with a desc and a "
            "bbox. A LoRA tag belongs into a desc, the high_level_description "
            "or the background.")
    return cap


def _bbox_to_frac(bbox, coord_mode, bbox_order, width, height):
    """bbox -> (x0, y0, x1, y1) fractions of the canvas, or None."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if bbox_order == "xy":
        xmin, ymin, xmax, ymax = vals
    else:  # "yx" — Ideogram's [ymin, xmin, ymax, xmax]
        ymin, xmin, ymax, xmax = vals
    sx, sy = (width, height) if coord_mode == "absolute" else (1000.0, 1000.0)
    x0, x1 = sorted((xmin / sx, xmax / sx))
    y0, y1 = sorted((ymin / sy, ymax / sy))
    x0, x1 = max(0.0, x0), min(1.0, x1)
    y0, y1 = max(0.0, y0), min(1.0, y1)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return x0, y0, x1, y1


def _element_prompt(el, include_palettes):
    desc = str(el.get("desc", "") or "").strip()
    parts = []
    if el.get("type") == "text":
        text = str(el.get("text", "") or "").strip()
        if text:
            parts.append(f'the text "{text}"')
    if desc:
        parts.append(desc)
    if include_palettes:
        pal = [c for c in (el.get("color_palette") or []) if isinstance(c, str)]
        if pal:
            parts.append("color palette: " + ", ".join(pal))
    return ", ".join(parts)


def _base_prompt(cap, unplaced_prompts, prepend, append, include_style):
    sentences = []
    if prepend.strip():
        sentences.append(prepend.strip())
    hld = str(cap.get("high_level_description", "") or "").strip()
    if hld:
        sentences.append(hld)
    cd = cap.get("compositional_deconstruction") or {}
    bg = str(cd.get("background", "") or "").strip()
    if bg:
        sentences.append(bg)
    sentences.extend(p for p in unplaced_prompts if p)
    if include_style:
        sd = cap.get("style_description") or {}
        bits = [str(sd.get(k, "") or "").strip()
                for k in ("aesthetics", "lighting", "photo", "art_style", "medium")]
        style = ", ".join(b for b in bits if b)
        if style:
            sentences.append(style)
    if append.strip():
        sentences.append(append.strip())
    return ". ".join(s.rstrip(". ") for s in sentences if s).strip()


# ---------------------------------------------------------------------------
# mask building
# ---------------------------------------------------------------------------


def _gaussian_kernel1d(sigma: float, device):
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(xs ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()), radius


def _grow_feather(m, grow_px, feather_px):
    """(H, W) float mask -> dilated + gaussian-feathered."""
    m = m[None, None]
    if grow_px > 0:
        k = 2 * int(grow_px) + 1
        m = F.max_pool2d(m, kernel_size=k, stride=1, padding=k // 2)
    if feather_px > 0:
        k, r = _gaussian_kernel1d(float(feather_px) / 2.0, m.device)
        m = F.conv2d(m, k.view(1, 1, 1, -1), padding=(0, r))
        m = F.conv2d(m, k.view(1, 1, -1, 1), padding=(r, 0))
    return m[0, 0].clamp(0, 1)


def _rect_mask(frac, width, height, grow_px, feather_px, device="cpu"):
    x0, y0, x1, y1 = frac
    m = torch.zeros(height, width, device=device)
    px0, px1 = int(round(x0 * width)), max(int(round(x1 * width)), int(round(x0 * width)) + 1)
    py0, py1 = int(round(y0 * height)), max(int(round(y1 * height)), int(round(y0 * height)) + 1)
    m[py0:py1, px0:px1] = 1.0
    return _grow_feather(m, grow_px, feather_px)


def _poly_mask(points, width, height, grow_px, feather_px):
    """points: [[x, y], ...] fractions -> (H, W) rasterized polygon mask."""
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("L", (width, height), 0)
    px = [(float(x) * width, float(y) * height) for x, y in points]
    if len(px) >= 3:
        ImageDraw.Draw(img).polygon(px, fill=255)
    m = torch.from_numpy(np.asarray(img, dtype="float32") / 255.0)
    return _grow_feather(m, grow_px, feather_px)


# ---------------------------------------------------------------------------
# per-region LoRA assignment
# ---------------------------------------------------------------------------
#
# Two concise ways to put a LoRA on a region, no extra nodes:
#
# 1. Inline tags in the element's desc (typed on the KJ canvas, or written by
#    the captioning LLM):        a wizard in blue robes <lora:mychar:0.9>
#    Tags in high_level_description / background become BASE (global) LoRAs.
#
# 2. `lora_map` widget — one rule per line:
#        matcher => lora_name @ strength
#    matcher: `*` (every region), an integer (1-based region order),
#    or a case-insensitive substring of the region's desc.
#        wizard => characters/mychar.safetensors @ 0.9
#        1 => watercolor @ 1.0
#        * => detail_boost @ 0.5

_LORA_TAG_RE = re.compile(r"<\s*lora\s*:([^>]*)>?", re.IGNORECASE)
# LoRA state-dict cache: bounded LRU keyed by resolved file IDENTITY
# (path, mtime_ns, size), so replacing a file on disk invalidates its
# entry and aliases/alternate paths of the same file share one slot.
from collections import OrderedDict as _OrderedDict

_LORA_SD_CACHE: "_OrderedDict[tuple, dict]" = _OrderedDict()

# Bounds are generous by default: evicting a LoRA means re-reading hundreds
# of MB from disk on the next run that wants it, which shows up as slow
# "prep" time. Override via environment if RAM is tight:
#   KREA2_LORA_CACHE_MAX  (entries, default 24)
#   KREA2_LORA_CACHE_GB   (total size, default 0)
# FLOYO: off by default (was 12 GB). Our workers serve one team after another,
# and nothing would take a team's LoRAs out of this cache in between.
import os as _os

_LORA_CACHE_MAX = max(int(_os.environ.get("KREA2_LORA_CACHE_MAX", 24)), 1)
_LORA_CACHE_BYTES = int(
    float(_os.environ.get("KREA2_LORA_CACHE_GB", 0)) * (1 << 30))


def _sd_nbytes(sd):
    try:
        return sum(int(t.numel()) * int(t.element_size())
                   for t in sd.values() if hasattr(t, "numel"))
    except Exception:
        return 0


def _cache_evict():
    total = sum(_sd_nbytes(v) for v in _LORA_SD_CACHE.values())
    while _LORA_SD_CACHE and (len(_LORA_SD_CACHE) > _LORA_CACHE_MAX
                              or total > _LORA_CACHE_BYTES):
        key, sd = _LORA_SD_CACHE.popitem(last=False)
        total -= _sd_nbytes(sd)
        logging.info(
            "[Krea2Regional] lora cache evicted '%s' (%.0f MB) — it will "
            "re-read from disk next use. Raise KREA2_LORA_CACHE_MAX / "
            "KREA2_LORA_CACHE_GB if this churns every run.",
            _os.path.basename(str(key[0])), _sd_nbytes(sd) / (1 << 20))


def clear_lora_cache():
    """Drop all cached LoRA state dicts (e.g. after refreshing model
    folders or replacing files)."""
    _LORA_SD_CACHE.clear()


def _extract_lora_tags(text: str):
    """Return (clean_text, [(name, strength), ...])."""
    found = []
    for tag in _LORA_TAG_RE.finditer(text or ""):
        name, colon, value = tag.group(1).partition(":")
        strength = _finite(value) if colon else 1.0
        if not name.strip() or strength is None:
            # FLOYO: a tag with a typo went into the prompt as text
            raise ValueError(f'The LoRA tag "{tag.group(0)[:80]}" cannot be '
                             "read. Write it like this: <lora:mychar:0.8>")
        if strength:  # FLOYO: 0 is off
            found.append((name.strip(), strength))
    clean = _LORA_TAG_RE.sub("", text or "")
    clean = re.sub(r"\s{2,}", " ", clean).strip(" ,")
    return clean, found


def _parse_lora_map(text: str):
    """-> list of (matcher, lora_name, strength)."""
    rules = []
    for number, line in enumerate((text or "").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        matcher, arrow, rhs = line.partition("=>")
        if not (matcher.strip() and arrow and rhs.split("@")[0].strip()):
            # FLOYO: a line with a typo was left out without a word
            raise ValueError(f"lora_map, line {number}: write it like this: "
                             "wizard => mychar @ 0.8")
        name, strength = rhs, 1.0
        if "@" in rhs:
            name, s = rhs.rsplit("@", 1)
            try:
                strength = float(s.strip())
            except ValueError:
                name = rhs
        if strength:  # FLOYO: 0 is off
            rules.append((matcher.strip(), name.strip(), strength))
    return rules


def _finite(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clamp01(v):
    return min(max(v, 0.0), 1.0)


def _normalize_lora_rows(v):
    """Lora rows from state JSON -> list of {name:str, strength:float, ...};
    malformed rows dropped."""
    out = []
    if isinstance(v, list):
        for e in v:
            if not isinstance(e, dict):
                continue
            name = e.get("name") if isinstance(e.get("name"), str) \
                else (e.get("label") if isinstance(e.get("label"), str)
                      else None)
            if not name or not name.strip():
                continue
            row = dict(e)
            row["name"] = name
            st = _finite(e.get("strength", 1.0))
            row["strength"] = st if st is not None else 1.0
            out.append(row)
    return out


def normalize_builder_state(raw):
    """Single validation/normalization gate for Builder state.

    Every state entry point (widget JSON, caption import, migrations) goes
    through here. Guarantees: dict root; `regions` and `base_loras` lists;
    each region a dict with a valid shape — rects have four finite,
    clamped x/y/w/h; polys have finite clamped points
    (bbox fields recomputed); desc/text coerced to str; rtype in
    {obj, text}; lora rows normalized. Malformed entries are skipped with
    a warning instead of crashing the node. Unknown fields are preserved.
    """
    if not isinstance(raw, dict):
        if raw not in (None, "", [], {}):
            logging.warning("[Krea2Regional] builder state root is %s, "
                            "expected object — starting empty.",
                            type(raw).__name__)
        raw = {}
    out = dict(raw)
    regions_in = raw.get("regions")
    if regions_in is not None and not isinstance(regions_in, list):
        logging.warning("[Krea2Regional] builder state 'regions' is %s, "
                        "expected list — ignored.",
                        type(regions_in).__name__)
        regions_in = []
    kept, skipped = [], 0
    for r in regions_in or []:
        if not isinstance(r, dict):
            skipped += 1
            continue
        r = dict(r)
        r["desc"] = str(r.get("desc") or "")
        if "text" in r:
            r["text"] = str(r.get("text") or "")
        if r.get("rtype") not in ("obj", "text"):
            r["rtype"] = "obj"
        r["loras"] = _normalize_lora_rows(r.get("loras"))
        if r.get("shape") == "poly":
            good = []
            for p in (r.get("points") or []):
                if isinstance(p, (list, tuple)) and len(p) == 2:
                    x, y = _finite(p[0]), _finite(p[1])
                    if x is not None and y is not None:
                        good.append([_clamp01(x), _clamp01(y)])
            # FLOYO: a region without an area was dropped in here, with its
            # LoRAs. The Builder leaves it out, or stops when it has one.
            r["points"] = good
            xs = [p[0] for p in good] or [0.0]
            ys = [p[1] for p in good] or [0.0]
            r["x"], r["y"] = min(xs), min(ys)
            r["w"] = max(xs) - min(xs)
            r["h"] = max(ys) - min(ys)
        else:
            vals = [_finite(r.get(k)) for k in ("x", "y", "w", "h")]
            x, y, w, h = [v or 0.0 for v in vals]
            x, y = _clamp01(x), _clamp01(y)
            w = min(max(w, 0.0), 1.0 - x)
            h = min(max(h, 0.0), 1.0 - y)
            r["shape"] = "rect"
            r.update(x=x, y=y, w=w, h=h)
            r.pop("points", None)
        kept.append(r)
    if skipped:
        logging.warning("[Krea2Regional] builder state: kept %d region(s), "
                        "skipped %d malformed.", len(kept), skipped)
    out["regions"] = kept
    out["base_loras"] = _normalize_lora_rows(raw.get("base_loras"))
    return out


_MODEL_FILE_ENDS = (".safetensors", ".sft", ".pt", ".pth", ".ckpt", ".bin")


def _resolve_lora_name(name: str):
    """Find the file in models/loras that a name means.

    FLOYO: a file name or a path has to be exact. A short name (typed in a tag
    or a rule) may stand for the one file it fits. Everything else is an error:
    it was skipped with a line in the server log, or a file with a similar name
    was taken, and the run "succeeded" with the wrong picture."""
    import folder_paths

    candidates = folder_paths.get_filename_list("loras")
    if name in candidates:
        return name
    norm = name.replace("\\", "/").lower()
    files = [(c.replace("\\", "/").lower(), c) for c in candidates]
    fits = ([c for f, c in files if f == norm]
            or [c for f, c in files if f == norm + ".safetensors"])
    if not fits and "/" not in norm and not norm.endswith(_MODEL_FILE_ENDS):
        fits = ([c for f, c in files
                 if f.rsplit("/", 1)[-1].rsplit(".", 1)[0] == norm]
                or [c for f, c in files if norm in f])
    if len(fits) == 1:
        return fits[0]
    if fits:
        shown = ", ".join(fits[:5]) + (", ..." if len(fits) > 5 else "")
        raise ValueError(f'LoRA "{name}" fits more than one file: {shown}. '
                         "Use the full file name.")
    raise ValueError(f'LoRA "{name}" was not found. Check the name, or pick '
                     "the LoRA from the list in the Regional Builder. A LoRA "
                     "of your own must be in models/loras in your files.")


def _check_team_may_use(file: str):
    """FLOYO: a team can block model files. Floyo checks the file names of a
    run before it starts, but it cannot see a name inside a text (a <lora:...>
    tag, lora_map, a caption that is made during the run). So check it here."""
    try:
        from floyo import floyo
    except ImportError:  # not Floyo's ComfyUI
        return
    if file.replace("\\", "/").rsplit("/", 1)[-1] in (
            getattr(floyo, "restricted_open_source_filenames", None) or ()):
        raise ValueError(f'LoRA "{file}" is blocked for your team.')


def _load_lora_entry(name: str, strength: float):
    """-> {"sd", "strength", "label"} (Krea2ApplyRegional's format)."""
    import folder_paths
    import comfy.utils

    resolved = _resolve_lora_name(name)
    _check_team_may_use(resolved)
    import os

    path = folder_paths.get_full_path_or_raise("loras", resolved)
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        key = (path, 0, 0)
    sd = _LORA_SD_CACHE.get(key)
    if sd is None:
        # evict stale entries for this file (edited/replaced on disk)
        for k in [k for k in _LORA_SD_CACHE if k[0] == path]:
            del _LORA_SD_CACHE[k]
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        if _LORA_CACHE_BYTES > 0:
            _LORA_SD_CACHE[key] = sd
            _cache_evict()
    else:
        _LORA_SD_CACHE.move_to_end(key)
    return {"sd": sd, "strength": strength,
            "label": resolved, "path": path}


def _lora_without_region(names, why: str):
    """FLOYO: the error for LoRAs whose region will not be in the picture."""
    shown = ", ".join(f'"{n}"' for n in names)
    return ValueError(f"LoRA {shown} would change nothing: {why}")


BASE_LORAS_KEY = "krea2_base_loras"


def _note_base_loras(cond, regions, base_loras):
    """FLOYO: put the names of a node's base LoRAs into its base conditioning
    and its regions. Apply Regional compares them with its base_loras input:
    when that output was not connected, the run went on without them."""
    for part in [cond[0][1]] + regions:
        part[BASE_LORAS_KEY] = [e["label"] for e in base_loras]
    return cond


def _loras_for_region(idx0, desc, inline_tags, rules, used):
    """Merge inline tags + matching lora_map rules for one region. The rules
    that match are added to `used`."""
    picked = list(inline_tags)
    low = (desc or "").lower()
    for rule in rules:
        matcher, name, strength = rule
        if (matcher == "*" or (int(matcher) == idx0 + 1 if matcher.isdigit()
                               else matcher.lower() in low)):
            picked.append((name, strength))
            used.add(rule)
    out, seen = [], set()
    for name, strength in picked:
        key = (_resolve_lora_name(name), strength)
        if key in seen:
            continue
        seen.add(key)
        entry = _load_lora_entry(name, strength)
        if entry:
            out.append(entry)
    return out


# ---------------------------------------------------------------------------
# node
# ---------------------------------------------------------------------------


def _encode(clip, text: str):
    # FLOYO: a tag that is still in the text would do nothing, or be drawn
    tag = _LORA_TAG_RE.search(text)
    if tag:
        raise ValueError(
            f'"{tag.group(0)[:80]}" is in a text box that takes no LoRA tags. Put '
            "it into a region prompt, the high-level description or the "
            "background, or pick the LoRA from a list.")
    tokens = clip.tokenize(text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    return cond  # CONDITIONING: [[tensor, dict], ...]


