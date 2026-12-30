"""Vision-guided adaptive photo pipeline (RawTherapee 5.13 + Adobe DCP + StarNet2 + Ollama).

Replaces the earlier duplicated modules with one cohesive, bug-fixed pipeline:
- Measures real shot noise from native raw Bayer pixels (never masked by 960 px proxy downscaling!)
  plus EXIF ISO / NoiseProfile so grainy dusk/night frames reliably receive adaptive denoising.
- Routes conditional restoration passes (`denoise`, `defringe`, `exposure_wb`, `shadow_highlight`,
  `clarity`, `sky_restore`) strictly when diagnosed — never forces unneeded passes.
- Runs diagnosis and `BEFORE | AFTER` QA review on fast 960 px proxies (`gemma4:e4b`, `think=False`,
  `keep_alive='30m'`), replays the exact approved recipe ONCE at full native resolution, and exports
  archival `q100 4:4:4` ICC+EXIF JPEGs (plus optional 16-bit TIFF & 1:1 crops when `final_only=False`).
- Generates spontaneous, scene-grounded styles for normal photos with a rolling 40-title ban list,
  automatic slug fallback (no `_1_s1.jpg`), and pairwise parameter diversity checks.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw

from .color_lab import (
    apply_calibrate_primaries,
    apply_color_wheels,
    apply_monochrome_bw,
    apply_tone_curve,
    apply_wb_adjust,
)
from .config import default_tool_paths, find_exe, load_config
from .llm_client import apply_provider_overrides, chat_json, resolve_provider
from .image_io import (
    build_sky_mask,
    detect_mode,
    extract_dng_exif_bytes,
    gaussian_blur_2d,
    is_raw_file,
    is_valid_jpg,
    luma,
    run_stripwise,
    save_jpg,
    save_tiff_16bit,
)
from .layers import (
    analyze_spatial_zones,
    apply_layer_stack,
    build_auto_layers,
    linear_to_srgb,
    make_layer_qa_strip,
    neutralize_astro_shadow_cast,
    remove_sky_trails,
    srgb_to_linear,
    tighten_layers,
)
from .orchestrator import apply_candidate, run_best_of_n
from .rawtherapee import default_rt_params, render_with_rawtherapee
from .telemetry import make_detail_crops_1to1

try:
    import rawpy
except ImportError:
    rawpy = None

_HIST_MAX = 40
_OVERUSED_WORDS = {
    "editorial", "heaton", "gibbs", "tucker", "webb", "fan ho", "sculptural",
    "monochrome study", "muted slate", "crisp editorial", "golden hour",
    "kodak portra", "dramatic contrast",
}
_EXTS = {".dng", ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}


def _find_rt(cfg: Dict[str, Any]) -> str:
    exe = find_exe(cfg, "rawtherapee_cli", "RAWTHERAPEE_CLI", default_tool_paths("rawtherapee_cli"))
    if not exe:
        raise RuntimeError("rawtherapee-cli.exe not found.")
    return exe


def _find_starnet(cfg: Dict[str, Any]) -> Optional[str]:
    return find_exe(cfg, "starnet", "STARNET_EXE", default_tool_paths("starnet"))


def _rgb_to_ycbcr(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return y, (b - y) / 1.8556, (r - y) / 1.5748


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + 1.5748 * cr
    b = y + 1.8556 * cb
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def _measure_native_raw_noise(src: Path) -> Dict[str, float]:
    """
    Estimate true high-frequency sensor noise directly from the native raw Bayer center patch
    (~0.05s) so 960 px proxy downscaling never hides grain on high-ISO dusk/night frames.
    """
    if rawpy is None or not is_raw_file(src):
        return {"native_bayer_sigma": 0.0, "native_p50_lin": 0.0, "native_nsr": 0.0}
    try:
        with rawpy.imread(str(src)) as raw:
            vis = raw.raw_image_visible
            h, w = vis.shape
            ch, cw = min(512, h), min(512, w)
            y0, x0 = ((h - ch) // 2) & ~1, ((w - cw) // 2) & ~1
            patch = vis[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
            bl = float(np.mean(raw.black_level_per_channel[:4]))
            wl = float(raw.white_level)
            norm = np.clip((patch - bl) / max(1.0, wl - bl), 0.0, 1.0)
            # Same-CFA neighbor residual (step=2) isolates sensor shot/read noise independent of Bayer pattern.
            diff = norm[:-2, :-2] - 0.5 * (norm[2:, :-2] + norm[:-2, 2:])
            mad_sigma = float(np.median(np.abs(diff - np.median(diff)))) * 1.4826 * 255.0
            med_lin = float(np.median(norm))
            # Noise-to-signal ratio catches dark high-gain frames whose raw sigma looks small before +3 EV lift!
            nsr = mad_sigma / max(0.5, med_lin * 255.0)
            return {
                "native_bayer_sigma": round(mad_sigma, 3),
                "native_p50_lin": round(med_lin, 5),
                "native_nsr": round(nsr, 3),
            }
    except Exception:
        return {"native_bayer_sigma": 0.0, "native_p50_lin": 0.0, "native_nsr": 0.0}


def _measure_metrics(img: np.ndarray) -> Dict[str, Any]:
    lum = luma(img)
    s = lum[::4, ::4]
    sub = img[::4, ::4]
    p01, p05, p50, p95, p99 = [round(float(np.percentile(s, q)), 3) for q in (1, 5, 50, 95, 99)]
    clip_pct = round(float((sub.max(axis=-1) >= 0.995).mean() * 100.0), 3)
    crush_pct = round(float((s <= 0.015).mean() * 100.0), 2)
    mx, mn = sub.max(axis=-1), sub.min(axis=-1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    sky_top = sub[: max(1, int(sub.shape[0] * 0.14))].mean(axis=(0, 1))
    bot = sub[int(sub.shape[0] * 0.75) :].mean(axis=(0, 1))
    h, w, _ = img.shape
    tc = img[int(h * 0.08) : min(h, int(h * 0.08) + 320), int(w * 0.35) : min(w, int(w * 0.35) + 320)]
    if tc.shape[0] >= 2 and tc.shape[1] >= 2:
        y, cb, cr = _rgb_to_ycbcr(tc)
        hf_l = round(float(np.std(y[:-1, :-1] - 0.5 * (y[1:, :-1] + y[:-1, 1:])) * 255.0), 2)
        hf_c = round(float(0.5 * (np.std(cb[:-1, :-1] - 0.5 * (cb[1:, :-1] + cb[:-1, 1:])) + np.std(cr[:-1, :-1] - 0.5 * (cr[1:, :-1] + cr[:-1, 1:]))) * 255.0), 2)
    else:
        hf_l = 0.0
        hf_c = 0.0
    return {
        "p01": p01, "p05": p05, "p50": p50, "p95": p95, "p99": p99,
        "clip_pct": clip_pct, "crush_pct": crush_pct,
        "sat_mean": round(float(sat.mean()), 3),
        "sat_p95": round(float(np.percentile(sat, 95)), 3),
        "sky_top_rgb": [round(float(v), 3) for v in sky_top],
        "bot_rgb": [round(float(v), 3) for v in bot],
        "hf_luma": hf_l, "hf_chroma": hf_c,
    }


def _img_to_b64(img01: np.ndarray, max_side: int = 960, quality: int = 86) -> str:
    pil = Image.fromarray(np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_review_strip(img01: np.ndarray, before01: Optional[np.ndarray] = None) -> np.ndarray:
    h, w, _ = img01.shape
    cs = min(224, h, w)
    crops = []
    for ry, rx in ((0.18, 0.50), (0.48, 0.50), (0.78, 0.50)):
        y0 = max(0, min(h - cs, int(ry * h) - cs // 2))
        x0 = max(0, min(w - cs, int(rx * w) - cs // 2))
        crops.append(img01[y0 : y0 + cs, x0 : x0 + cs])
    crop_row = np.concatenate(crops, axis=1)

    if before01 is not None:
        b_im = Image.fromarray(np.clip(before01 * 255 + 0.5, 0, 255).astype(np.uint8))
        a_im = Image.fromarray(np.clip(img01 * 255 + 0.5, 0, 255).astype(np.uint8))
        b_im.thumbnail((420, 420), Image.Resampling.LANCZOS)
        a_im.thumbnail((420, 420), Image.Resampling.LANCZOS)
        cw = max(b_im.width + a_im.width + 6, crop_row.shape[1])
        top_h = max(b_im.height, a_im.height) + 22
        cv = Image.new("RGB", (cw, top_h + crop_row.shape[0] + 6), (18, 20, 24))
        dr = ImageDraw.Draw(cv)
        dr.text((6, 4), "BEFORE", fill=(230, 200, 180))
        dr.text((b_im.width + 12, 4), "AFTER", fill=(190, 245, 200))
        cv.paste(b_im, (0, 22))
        cv.paste(a_im, (b_im.width + 6, 22))
        cv.paste(Image.fromarray(np.clip(crop_row * 255 + 0.5, 0, 255).astype(np.uint8)), (0, top_h + 6))
        return np.asarray(cv, dtype=np.float32) / 255.0

    main_im = Image.fromarray(np.clip(img01 * 255 + 0.5, 0, 255).astype(np.uint8))
    main_im.thumbnail((720, 620), Image.Resampling.LANCZOS)
    cw = max(main_im.width, crop_row.shape[1])
    cv = Image.new("RGB", (cw, main_im.height + crop_row.shape[0] + 6), (18, 20, 24))
    cv.paste(main_im, ((cw - main_im.width) // 2, 0))
    cv.paste(Image.fromarray(np.clip(crop_row * 255 + 0.5, 0, 255).astype(np.uint8)), ((cw - crop_row.shape[1]) // 2, main_im.height + 6))
    return np.asarray(cv, dtype=np.float32) / 255.0


def _ollama_json(
    ollama_url: str,
    model: str,
    prompt: str,
    images_b64: List[str],
    *,
    temperature: float = 0.25,
    num_predict: int = 1200,
    timeout: int = 120,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    eff_cfg = dict(cfg) if cfg is not None else {"provider": "ollama", "ollama_url": ollama_url}
    if eff_cfg.get("provider", "ollama") == "ollama" and ollama_url and not eff_cfg.get("base_url"):
        eff_cfg["ollama_url"] = ollama_url
    return chat_json(
        eff_cfg,
        [{"role": "user", "content": prompt, "images": images_b64}],
        model=model,
        schema=None,
        temperature=temperature,
        num_predict=num_predict,
        timeout=timeout,
        retries=3,
        keep_alive="30m",
    )


# ---------------------------------------------------------------------------
# Color / Tone Helpers (verified float32 math)
# ---------------------------------------------------------------------------
def _vibrance(img: np.ndarray, amount: float) -> np.ndarray:
    lum = luma(img)[..., None]
    mx = img.max(axis=-1, keepdims=True)
    mn = img.min(axis=-1, keepdims=True)
    w = 1.0 - np.clip((mx - mn) / np.maximum(mx, 1e-4), 0.0, 1.0)
    return np.clip(lum + (img - lum) * (1.0 + float(amount) * w), 0.0, 1.0).astype(np.float32)


def _sky_adjust(img: np.ndarray, lum_drop: float = 0.0, sat_delta: float = 0.0) -> np.ndarray:
    """Fast algebraic blue-sky adjustment (avoids full-frame rgb_to_hsl/hsl_to_rgb on 50 MP frames)."""
    if abs(lum_drop) < 1e-4 and abs(sat_delta) < 1e-4:
        return img
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    l = 0.5 * (mx + mn)
    blue_dom = np.clip((b - np.maximum(r * 1.12, g * 0.92)) / np.maximum(mx - mn, 1e-4), 0.0, 1.0)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    w = (blue_dom ** 1.4) * np.clip((sat - 0.14) / 0.32, 0.0, 1.0) * np.clip((0.88 - l) / 0.28, 0.0, 1.0)
    if float(w.max()) <= 1e-4:
        return img
    lum_scale = (1.0 - float(lum_drop) * w)[..., None]
    out = img * lum_scale
    if abs(sat_delta) > 1e-4:
        lm = luma(out)[..., None]
        out = lm + (out - lm) * (1.0 + float(sat_delta) * w)[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _vignette_strip(img: np.ndarray, strength: float, y0: int, y1: int, h: int, w: int) -> np.ndarray:
    s = float(np.clip(strength, 0.0, 0.10))
    if s < 1e-4:
        return img
    y = np.linspace(
        -1.0 + 2.0 * (float(y0) / max(1, h - 1)),
        -1.0 + 2.0 * (float(y1 - 1) / max(1, h - 1)),
        y1 - y0,
        dtype=np.float32,
    )[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    mask = np.clip(1.0 - s * np.clip((x * x + y * y - 0.42) / 1.45, 0.0, 1.0) ** 1.4, 0.75, 1.0)
    return np.clip(img * mask[..., None], 0.0, 1.0).astype(np.float32)


def _color_density(img: np.ndarray, density: float) -> np.ndarray:
    d = float(np.clip(density, 0.0, 0.20))
    if d < 1e-4:
        return img
    chroma = img.max(axis=-1, keepdims=True) - img.min(axis=-1, keepdims=True)
    return np.clip(img * (1.0 - d * chroma), 0.0, 1.0).astype(np.float32)


_EV_LUT_N = 4096
_EV_LUT_GRID = np.linspace(0.0, 1.0, _EV_LUT_N + 1, dtype=np.float32)


def _build_ev_safe_lut(ev_delta: float, hl_rolloff_protect: float = 0.0) -> Optional[np.ndarray]:
    ev = float(np.clip(ev_delta, -0.50, 0.25))
    if abs(ev) < 1e-4 and hl_rolloff_protect < 1e-4:
        return None
    lin = srgb_to_linear(_EV_LUT_GRID)
    gain = float(2.0 ** ev)
    lin = lin * gain
    if hl_rolloff_protect > 1e-4 or gain > 1.0:
        sh = max(0.0, hl_rolloff_protect) + max(0.0, (gain - 1.0) * 0.45)
        knee = max(0.45, 0.78 - 0.35 * sh)
        hi = np.maximum(lin - knee, 0.0)
        lin = np.where(lin > knee, knee + hi / (1.0 + hi * (1.2 + 2.5 * sh)), lin)
    return linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32)


def _apply_lut_rgb(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    scaled = np.clip(img, 0.0, 1.0) * float(_EV_LUT_N)
    idx = np.minimum(scaled.astype(np.int32), _EV_LUT_N - 1)
    v0 = lut[idx]
    return (v0 + (lut[idx + 1] - v0) * (scaled - idx)).astype(np.float32)


def _apply_ev_safe(img: np.ndarray, ev_delta: float, hl_rolloff_protect: float = 0.0) -> np.ndarray:
    lut = _build_ev_safe_lut(ev_delta, hl_rolloff_protect)
    return img if lut is None else _apply_lut_rgb(img, lut)


def _slugify(text: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    slug = "_".join(slug.split("_")[:4])[:32].strip("_")
    return slug if len(slug) >= 4 else fallback


def _sanitize_style(raw: Dict[str, Any], idx: int = 1) -> Dict[str, Any]:
    title = str(raw.get("title") or f"Variant {idx}").strip()[:48]
    raw_name = _slugify(str(raw.get("name") or ""), "")
    # Reject unhelpful IDs like "s1" / "look1" emitted by small VLMs.
    if len(raw_name) < 4 or re.fullmatch(r"(s|look|style|var)_?\d+", raw_name):
        name = _slugify(title, f"variant_{idx}")
    else:
        name = raw_name
    bw_f = str(raw.get("bw_filter") or "neutral").lower()
    if bw_f not in {"neutral", "red_dramatic", "orange_contrast", "yellow_classic", "green_foliage", "blue_haze"}:
        bw_f = "neutral"
    return {
        "name": name,
        "title": title,
        "rationale": str(raw.get("rationale") or "").strip()[:220],
        "ev_delta": round(float(np.clip(raw.get("ev_delta", 0.0), -0.35, 0.20)), 3),
        "black_lift": round(float(np.clip(raw.get("black_lift", 0.0), -0.025, 0.028)), 3),
        "shadows": round(float(np.clip(raw.get("shadows", 0.0), -0.10, 0.16)), 3),
        "midtones": round(float(np.clip(raw.get("midtones", 0.0), -0.08, 0.08)), 3),
        "highlights": round(float(np.clip(raw.get("highlights", 0.0), -0.25, 0.04)), 3),
        "contrast_s": round(float(np.clip(raw.get("contrast_s", 0.10), 0.0, 0.24)), 3),
        "hl_rolloff": round(float(np.clip(raw.get("hl_rolloff", 0.12), 0.0, 0.35)), 3),
        "white_boost": round(float(np.clip(raw.get("white_boost", 0.0), -0.08, 0.05)), 3),
        "temp": round(float(np.clip(raw.get("temp", 0.0), -0.28, 0.28)), 3),
        "tint": round(float(np.clip(raw.get("tint", 0.0), -0.12, 0.12)), 3),
        "vibrance": round(float(np.clip(raw.get("vibrance", 0.0), -0.28, 0.20)), 3),
        "color_density": round(float(np.clip(raw.get("color_density", 0.0), 0.0, 0.20)), 3),
        "sky_darken": round(float(np.clip(raw.get("sky_darken", 0.0), 0.0, 0.14)), 3),
        "sky_sat": round(float(np.clip(raw.get("sky_sat", 0.0), -0.12, 0.06)), 3),
        "red_hue": round(float(np.clip(raw.get("red_hue", 0.0), -14.0, 14.0)), 1),
        "green_hue": round(float(np.clip(raw.get("green_hue", 0.0), -16.0, 18.0)), 1),
        "green_sat": round(float(np.clip(raw.get("green_sat", 0.0), -0.24, 0.16)), 3),
        "blue_hue": round(float(np.clip(raw.get("blue_hue", 0.0), -18.0, 12.0)), 1),
        "blue_sat": round(float(np.clip(raw.get("blue_sat", 0.0), -0.26, 0.10)), 3),
        "shadow_hue": round(float(raw.get("shadow_hue", 210.0)) % 360.0, 1),
        "shadow_sat": round(float(np.clip(raw.get("shadow_sat", 0.0), 0.0, 0.06)), 3),
        "hi_hue": round(float(raw.get("hi_hue", 40.0)) % 360.0, 1),
        "hi_sat": round(float(np.clip(raw.get("hi_sat", 0.0), 0.0, 0.06)), 3),
        "vignette": round(float(np.clip(raw.get("vignette", 0.0), 0.0, 0.10)), 3),
        "monochrome": bool(raw.get("monochrome", False)),
        "bw_filter": bw_f,
    }


def apply_style(base: np.ndarray, spec: Dict[str, Any], idx: int = 1) -> np.ndarray:
    """Apply a complete creative style fused into one multi-threaded cache-hot stripwise pass."""
    s = _sanitize_style(spec, idx=idx)
    do_wb = abs(s["temp"]) > 1e-3 or abs(s["tint"]) > 1e-3
    do_prim = any(abs(s[k]) > 1e-3 for k in ("red_hue", "green_hue", "green_sat", "blue_hue", "blue_sat"))
    do_sky = abs(s["sky_darken"]) > 1e-4 or abs(s["sky_sat"]) > 1e-4
    do_vib = abs(s["vibrance"]) > 1e-3
    do_wheels = s["shadow_sat"] > 1e-3 or s["hi_sat"] > 1e-3
    ev_lut = _build_ev_safe_lut(s["ev_delta"], hl_rolloff_protect=s["hl_rolloff"])

    def _style_chunk(p: np.ndarray, y0: int, y1: int, h: int, w: int) -> np.ndarray:
        out = _apply_lut_rgb(p, ev_lut) if ev_lut is not None else p
        if s["monochrome"]:
            out = apply_monochrome_bw(out, mono=1.0, bw_filter=s["bw_filter"])
            out = apply_color_wheels(out, shadow_hue=s["shadow_hue"], shadow_sat=s["shadow_sat"], hi_hue=s["hi_hue"], hi_sat=s["hi_sat"], mono_mode=True)
        else:
            if do_wb:
                out = apply_wb_adjust(out, temp=s["temp"], tint=s["tint"])
            if do_prim:
                out = apply_calibrate_primaries(out, red_hue=s["red_hue"], green_hue=s["green_hue"], green_sat=s["green_sat"], blue_hue=s["blue_hue"], blue_sat=s["blue_sat"])
            if do_sky:
                out = _sky_adjust(out, lum_drop=s["sky_darken"], sat_delta=s["sky_sat"])
            if do_vib:
                out = _vibrance(out, s["vibrance"])
            out = _color_density(out, s["color_density"])
            if do_wheels:
                out = apply_color_wheels(out, shadow_hue=s["shadow_hue"], shadow_sat=s["shadow_sat"], hi_hue=s["hi_hue"], hi_sat=s["hi_sat"])
        out = apply_tone_curve(
            out, black_lift=s["black_lift"], shadows=s["shadows"], midtones=s["midtones"],
            highlights=s["highlights"], contrast_s=s["contrast_s"], hl_rolloff=s["hl_rolloff"], white_boost=s["white_boost"],
        )
        return _vignette_strip(out, s["vignette"], y0, y1, h, w)

    out = run_stripwise(base, _style_chunk)
    for _ in range(2):
        sub = out[::4, ::4]
        if float((sub.max(axis=-1) >= 0.995).mean() * 100.0) > 0.45:
            out = run_stripwise(out, lambda p, _y0, _y1, _h, _w: _apply_ev_safe(p, -0.15, hl_rolloff_protect=0.25))
        else:
            break
    return np.ascontiguousarray(out, dtype=np.float32)


def _starnet_sky_restore(
    base: np.ndarray,
    cfg: Dict[str, Any],
    *,
    bg_sub: float = 0.65,
    chroma_sigma: float = 2.6,
    luma_micro_sigma: float = 0.45,
    dust_contrast: float = 0.14,
    natural_sat: float = 1.10,
    fg_lift: float = 0.0,
) -> Optional[np.ndarray]:
    exe = _find_starnet(cfg)
    if not exe:
        return None
    sky_mask, _conf, _ = build_sky_mask(base, is_linear=False, force=True)
    if sky_mask is None:
        return None
    sm = gaussian_blur_2d(sky_mask.astype(np.float32), 2.5)
    h, w, _ = base.shape
    with tempfile.TemporaryDirectory(prefix="photoai_sn2_") as td:
        tdir = Path(td)
        in_f, sl_f, st_f = tdir / "in.fits", tdir / "sl.fits", tdir / "st.fits"
        fits.writeto(str(in_f), np.transpose(np.clip(base, 0.0, 1.0), (2, 0, 1)).astype(np.float32), overwrite=True)
        stride = "512" if max(h, w) >= 4000 else "256"
        r = subprocess.run(
            [exe, "--input", str(in_f), "--output", str(sl_f), "--unscreen", str(st_f), "--stride", stride, "-q"],
            capture_output=True, text=True, timeout=360,
        )
        if r.returncode != 0 or not sl_f.exists() or not st_f.exists():
            return None
        sl = np.clip(np.transpose(fits.getdata(str(sl_f)).astype(np.float32), (1, 2, 0)), 0.0, 1.0)
        st_u = np.clip(np.transpose(fits.getdata(str(st_f)).astype(np.float32), (1, 2, 0)), 0.0, 1.0)

    step = max(4, min(16, max(h, w) // 240))
    sy, sx = np.mgrid[0:h:step, 0:w:step]
    ys = (sy / max(1, h - 1)).ravel()
    xs = (sx / max(1, w - 1)).ravel()
    ok = (sm[::step, ::step]).ravel() > 0.72
    if ok.sum() > 200:
        A = np.column_stack([np.ones_like(xs), xs - 0.5, ys - 0.5, (xs - 0.5) ** 2])
        ys_f = (np.arange(h, dtype=np.float32) / max(1, h - 1))[:, None] - 0.5
        xs_f = (np.arange(w, dtype=np.float32) / max(1, w - 1))[None, :] - 0.5
        bg = np.zeros_like(sl)
        for c in range(3):
            yc = sl[::step, ::step, c].ravel()[ok]
            sel = yc <= np.percentile(yc, 32)
            if sel.sum() > 80:
                coef, *_ = np.linalg.lstsq(A[ok][sel], yc[sel], rcond=None)
                plane = coef[0] + coef[1] * xs_f + coef[2] * ys_f + coef[3] * (xs_f ** 2)
                bg[..., c] = np.maximum(0.0, plane - (0.072, 0.086, 0.132)[c]) * bg_sub
        sl_c = np.clip(sl - bg, 0.0, 1.0)
    else:
        sl_c = sl.copy()

    y_sl, cb_sl, cr_sl = _rgb_to_ycbcr(sl_c)
    scale = min(1.8, max(1.0, max(h, w) / 2200.0))
    cb_sl = gaussian_blur_2d(cb_sl, chroma_sigma * scale)
    cr_sl = gaussian_blur_2d(cr_sl, chroma_sigma * scale)
    if luma_micro_sigma > 0.1:
        y_sl = gaussian_blur_2d(y_sl, luma_micro_sigma)
    sl_clean = _ycbcr_to_rgb(y_sl, cb_sl, cr_sl)

    y_s = luma(sl_clean)
    sky_vals = y_s[sm > 0.65]
    if sky_vals.size > 100 and dust_contrast > 0:
        lo, hi = float(np.percentile(sky_vals, 35)), float(np.percentile(sky_vals, 97))
        core_w = np.clip((y_s - lo) / max(1e-4, hi - lo), 0.0, 1.0)
        sl_clean = np.clip(sl_clean * (1.0 + dust_contrast * (core_w - 0.25 * (1.0 - core_w)))[..., None], 0.0, 1.0)

    lum_n = luma(sl_clean)[..., None]
    sl_clean = np.clip(lum_n + (sl_clean - lum_n) * natural_sat, 0.0, 1.0)
    recomb = np.clip(sl_clean + st_u * (1.0 - sl_clean), 0.0, 1.0)
    fg = np.clip(np.power(np.maximum(base, 1e-6), 1.0 / (1.0 + fg_lift)), 0.0, 1.0) if fg_lift > 0.005 else base
    return np.ascontiguousarray(fg * (1.0 - sm[..., None]) + recomb * sm[..., None], dtype=np.float32)


# ---------------------------------------------------------------------------
# Conditional Orchestrator Passes
# ---------------------------------------------------------------------------
def _base_rt_params(src: Path, mode: str) -> Dict[str, Any]:
    params = default_rt_params(src, mode=mode)
    is_raw = is_raw_file(src)
    be = params.get("dng_baseline_ev")
    if mode in {"nightscape", "deep_sky"}:
        if is_raw:
            ev = float(np.clip(be if (be is not None and be > 1.0) else 3.2, 2.0, 3.45))
            params.update({
                "ev": round(ev, 2), "wb_mode": "Custom", "base_temp": 4200, "base_green": 1.0,
                "demosaic_method": "lmmse", "lmmse_iterations": 4, "highlight_compr": 25,
                "curve_mode": "FilmLike", "exposure_curve": "1;0;0;0.14;0.095;0.34;0.33;0.66;0.70;1;1;",
                "histogram_matching": False, "vibrance": 0, "dehaze": 0,
            })
        else:
            params.update({"ev": 0.0, "highlight_compr": 15, "curve_mode": "Standard", "histogram_matching": False})
    else:
        ev = round((float(be) if be is not None else 0.0) - (0.12 if is_raw else 0.0), 2)
        params.update({
            "ev": ev, "highlight_compr": 50 if is_raw else 15,
            "curve_mode": "FilmLike" if is_raw else "Standard",
            "demosaic_method": "amazevng4", "histogram_matching": False,
            "vibrance": 0, "dehaze": 0, "epd_strength": 0.0,
        })
    return params


def diagnose_image(
    proxy01: np.ndarray,
    metrics: Dict[str, Any],
    raw_noise: Dict[str, float],
    meta: Dict[str, Any],
    mode: str,
    is_stack: bool,
    ollama_url: str,
    model: str,
    zones: Optional[Dict[str, Any]] = None,
    user_prompt: str = "",
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    is_astro = mode in {"nightscape", "deep_sky"}
    strip = _make_review_strip(proxy01)
    images = [_img_to_b64(strip, 960)]
    zone_txt = ""
    if zones is not None:
        compact_z = {
            "hotspots": zones.get("hotspots", []),
            "shadow_pockets": zones.get("shadow_pockets", []),
            "sky_glow": zones.get("sky_glow", {}),
            "bright_zones_count": zones.get("bright_zones_count", 0),
        }
        zone_txt = f" Spatial zones (red=hotspots h*, cyan=shadows s*): {json.dumps(compact_z)}."
        if zones.get("overlay") is not None:
            images.append(_img_to_b64(zones["overlay"], 720))
    avail = (
        "denoise_adaptive, defringe_ca, exposure_wb, shadow_highlight, sky_restore"
        if is_astro
        else "denoise_adaptive, defringe_ca, exposure_wb, shadow_highlight, clarity_sharpen"
    )
    intent_txt = f' User request (verbatim): "{user_prompt.strip()}".' if user_prompt and user_prompt.strip() else ""
    prompt = (
        f"You are the lead image technician for a {mode} photo.{intent_txt} "
        "Image 1 = full photo + 3 crops; Image 2 (if present) = labeled hotspot/shadow boxes. "
        f"Objective metadata: ISO={meta.get('dng_iso')} exp_s={meta.get('dng_exposure_s')} "
        f"is_raw={meta.get('is_raw')} is_stack={is_stack} "
        f"native_nsr={raw_noise['native_nsr']}. Metrics: {json.dumps(metrics)}.{zone_txt}\n\n"
        f"Select ONLY passes genuinely NEEDED from: [{avail}]. Do NOT force unneeded passes. "
        "Call denoise_adaptive when grain is visible, ISO>=160, native_nsr>=0.065 (astro) / 0.08 (normal), or hf_luma is high. "
        "NEVER call clarity_sharpen on grainy frames. "
        "Call sky_restore ONLY for night skies with stars/Milky Way/horizon glow. "
        "For localized blown highlights/dark pockets, optionally emit targeted `layers` (never darken the whole frame just to fix 1 bright area!). "
        "Return STRICT JSON ONLY:\n"
        '{"scene":"short concrete description of real objects & light","issues":["..."],'
        '"passes":["..."],"denoise_strength":"low|med|high","ev_nudge":0.0,'
        '"wb_note":"neutral|cool_green (cut green/cool slightly)|warm_blue (warm up blue cast)",'
        '"clarity_strength":"low|med","layers":[]}'
    )
    try:
        d = _ollama_json(ollama_url, model, prompt, images, temperature=0.15, num_predict=700, cfg=cfg)
        if not isinstance(d, dict):
            raise ValueError("Non-dict JSON diagnosis")
    except Exception:
        d = {"scene": "photo", "issues": [], "passes": [], "denoise_strength": "med", "ev_nudge": 0.0, "wb_note": "neutral", "layers": []}

    # Objective safety net: 960 px proxies can mask sensor noise; enforce denoise on genuinely noisy raw captures!
    passes = [str(s).strip().lower() for s in (d.get("passes") or [])]
    iso = int(meta.get("dng_iso") or 0)
    nsr = float(raw_noise.get("native_nsr") or 0.0)
    nsr_thr = 0.065 if is_astro else 0.08
    noisy_raw = (not is_stack) and (iso >= 200 or nsr >= nsr_thr or metrics["hf_luma"] >= (4.8 if is_astro else 4.2))
    if noisy_raw and "denoise_adaptive" not in passes:
        passes.append("denoise_adaptive")
        d["denoise_strength"] = "high" if (iso >= 800 or nsr >= 0.25 or metrics["hf_luma"] >= 10.0) else "med"
    if "denoise_adaptive" in passes and "clarity_sharpen" in passes:
        passes.remove("clarity_sharpen")
    if is_astro and meta.get("is_raw") and metrics["p50"] < 0.30 and "sky_restore" not in passes:
        passes.append("sky_restore")
    d["passes"] = list(dict.fromkeys(passes))
    return d


def apply_pass(
    name: str,
    params: Dict[str, Any],
    diag: Dict[str, Any],
    metrics: Dict[str, Any],
    raw_noise: Dict[str, float],
    mode: str,
    is_raw: bool,
    is_stack: bool,
) -> Dict[str, Any]:
    p = dict(params)
    is_astro = mode in {"nightscape", "deep_sky"}
    if name == "denoise_adaptive":
        lvl = str(diag.get("denoise_strength") or "med").lower()
        nsr = float(raw_noise.get("native_nsr") or 0.0)
        if not is_stack and (metrics["hf_luma"] > 11.0 or (p.get("dng_iso") or 0) >= 800 or nsr >= 0.25):
            lvl = "high"
        elif is_stack and lvl == "high":
            lvl = "low"
        if is_raw:
            p["lab_auto_chroma_nr"] = True
            p["nr_median_ab"] = True
            p["nr_gamma"] = 1.7
            p["impulse_denoise"] = 45 if is_astro else 20
            lmap = {"low": (10, 68), "med": (20, 60), "high": (32, 52)} if is_astro else {"low": (6, 75), "med": (14, 65), "high": (24, 55)}
            p["luma_denoise"], p["nr_ldetail"] = lmap.get(lvl, (16, 62))
            p["chroma_denoise"] = 0
        else:
            p["nr_median_ab"] = True
            p["luma_denoise"] = {"low": 6, "med": 14, "high": 22}.get(lvl, 12)
            p["chroma_denoise"] = {"low": 10, "med": 18, "high": 28}.get(lvl, 16)
    elif name == "defringe_ca" and is_raw:
        p["defringe"] = True
        p["defringe_radius"] = 3.0 if is_astro else 2.5
        p["defringe_threshold"] = 15
        p["false_color_steps"] = 2 if is_astro else 3
    elif name == "exposure_wb":
        wb_note = str(diag.get("wb_note") or "neutral").lower()
        if is_astro and is_raw:
            ev_adj = float(np.clip((0.17 - metrics["p50"]) * 3.6, -0.55, 0.35))
            p["ev"] = round(float(np.clip(p["ev"] + ev_adj, 2.0, 3.55)), 2)
            sr, sg, sb = metrics["sky_top_rgb"]
            p["base_green"] = round(float(np.clip(1.0 - max(0.0, sg - 0.5 * (sr + sb)) * 0.65, 0.96, 1.02)), 3)
            p["base_temp"] = int(np.clip(4200 - (sr - sb) * 900.0, 3950, 4350))
        elif is_astro:
            p["ev"] = round(float(np.clip((0.16 - metrics["p50"]) * 2.0, -0.45, 0.45)), 2)
        else:
            nudge = float(np.clip(diag.get("ev_nudge") or 0.0, -0.35, 0.30))
            if metrics["clip_pct"] > 0.4:
                nudge = min(nudge, -0.18)
            p["ev"] = round(float(p["ev"] + nudge), 2)
            if is_raw:
                # Keep RawTherapee on Setting=Camera (spec-exact AsShotNeutral) rather than switching to rough McCamy Custom.
                if wb_note == "cool_green":
                    p["wb_post_temp"] = -0.04
                    p["wb_post_tint"] = 0.04
                elif wb_note == "warm_blue":
                    p["wb_post_temp"] = 0.05
            else:
                if wb_note == "cool_green":
                    p["temp_shift"] = -200
                    p["tint_shift"] = 0.04
                elif wb_note == "warm_blue":
                    p["temp_shift"] = 250
    elif name == "shadow_highlight":
        if metrics["clip_pct"] > 0.35:
            p["highlight_compr"] = min(85, int(p.get("highlight_compr", 50)) + 20)
        if not is_astro and metrics["p05"] < 0.04:
            # Keep RT's radius=40 Shadows & Highlights restrained to avoid ridge halos.
            p["shadows"] = min(12, max(int(p.get("shadows", 0)), 10))
    elif name == "clarity_sharpen" and not is_astro:
        if metrics["hf_luma"] < 5.0 and int(p.get("luma_denoise", 0)) < 14:
            lvl = str(diag.get("clarity_strength") or "low").lower()
            p["epd_strength"] = 0.14 if lvl == "med" else 0.09
            p["dehaze"] = 4 if lvl == "med" else 2
    return p


def _render_stage(
    rt_cli: str,
    src: Path,
    params: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    max_side: Optional[int],
    use_sky_restore: bool,
    chroma_sigma: float = 2.6,
    luma_micro_sigma: float = 0.45,
    is_astro: bool = False,
) -> np.ndarray:
    img = render_with_rawtherapee(rt_cli, src, params, max_side=max_side)
    wb_pt = float(params.get("wb_post_temp") or 0.0)
    wb_pn = float(params.get("wb_post_tint") or 0.0)
    if abs(wb_pt) > 1e-4 or abs(wb_pn) > 1e-4:
        img = apply_wb_adjust(img, temp=wb_pt, tint=wb_pn)
    if is_astro:
        img, _, _ = neutralize_astro_shadow_cast(img)
    if use_sky_restore:
        fg_lift = 0.08 if float(luma(np.array(_measure_metrics(img)["bot_rgb"], dtype=np.float32))) < 0.03 else 0.0
        restored = _clean_or_none(img, cfg, chroma_sigma=chroma_sigma, luma_micro_sigma=luma_micro_sigma, fg_lift=fg_lift)
        if restored is not None:
            img = restored
    return img


def _clean_or_none(img: np.ndarray, cfg: Dict[str, Any], *, chroma_sigma: float, luma_micro_sigma: float, fg_lift: float) -> Optional[np.ndarray]:
    return _starnet_sky_restore(
        img, cfg, bg_sub=0.65, chroma_sigma=chroma_sigma,
        luma_micro_sigma=luma_micro_sigma, dust_contrast=0.14, natural_sat=1.10, fg_lift=fg_lift,
    )


def review_pass(
    before01: np.ndarray,
    after01: np.ndarray,
    applied: List[str],
    m_after: Dict[str, Any],
    mode: str,
    ollama_url: str,
    model: str,
    mask01: Optional[np.ndarray] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    strip = _make_review_strip(after01, before01=before01)
    images = [_img_to_b64(strip, 960)]
    mask_note = ""
    if mask01 is not None and float(np.max(mask01)) > 0.05:
        qa_mask = make_layer_qa_strip(before01, after01, mask01, label="ACTIVE MASKS")
        images.append(_img_to_b64(qa_mask, 960))
        mask_note = " Image 2 shows active layer mask overlay (magenta = affected pixels)."
    prompt = (
        f"Review this {mode} photo edit BEFORE (left) vs AFTER (right) with crops below.{mask_note} "
        f"Applied passes/layers: {applied}. AFTER metrics: {json.dumps(m_after)}.\n"
        "Check for: localized blown highlights, mask spill onto trees/sky/faces, excess grain, blur/watercolor, crushed shadows, or weird cast. "
        "Verdicts: PASS | STRONGER_HL | STRONGER_SH | TIGHTEN_MASK | STRONGER_NR | LESS_EV | MORE_EV | LESS_SHARP | REVERT.\n"
        'Return STRICT JSON ONLY: {"verdict":"PASS","reason":"1 short sentence"}'
    )
    try:
        out_qa = _ollama_json(ollama_url, model, prompt, images, temperature=0.1, num_predict=220, cfg=cfg)
        return out_qa if isinstance(out_qa, dict) else {"verdict": "PASS", "reason": "qa_non_dict"}
    except Exception:
        return {"verdict": "PASS", "reason": "qa_fallback"}


_RUN_LOG_PATH = Path(__file__).resolve().parent.parent / ".photoai_runs.jsonl"
_RUN_LOG_MAX_BYTES = 512 * 1024


def _emit_run_event(event: Dict[str, Any]) -> None:
    """Append one compact structured JSONL telemetry event (size-capped at 512 KB, zero secrets)."""
    try:
        if _RUN_LOG_PATH.exists() and _RUN_LOG_PATH.stat().st_size > _RUN_LOG_MAX_BYTES:
            lines = _RUN_LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-1000:]
            tmp = _RUN_LOG_PATH.with_name(f".{_RUN_LOG_PATH.name}.tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(str(tmp), str(_RUN_LOG_PATH))
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
        with _RUN_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except OSError:
        pass


def _load_history(hist_path: Optional[Path]) -> List[str]:
    if hist_path and hist_path.exists():
        try:
            return list(json.loads(hist_path.read_text(encoding="utf-8")))[-_HIST_MAX:]
        except Exception:
            pass
    return []


def _save_history(hist_path: Optional[Path], titles: List[str]) -> None:
    if not hist_path:
        return
    try:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(json.dumps(titles[-_HIST_MAX:], indent=2), encoding="utf-8")
    except Exception:
        pass


def _is_repetitive(title: str, banned: List[str]) -> bool:
    low = title.lower()
    if any(g in low for g in _OVERUSED_WORDS):
        return True
    toks = set(re.findall(r"[a-z]{4,}", low))
    for b in banned:
        bt = set(re.findall(r"[a-z]{4,}", b.lower()))
        if toks and bt and len(toks & bt) >= 2:
            return True
    return False


def _ensure_param_diversity(styles: List[Dict[str, Any]]) -> None:
    if len(styles) < 3:
        return
    vecs = np.array([[s["ev_delta"] * 3, s["temp"] * 3, s["vibrance"] * 3, s["contrast_s"] * 3] for s in styles])
    if float(np.std(vecs)) < 0.14:
        color_idxs = [i for i, st in enumerate(styles) if not st.get("monochrome")]
        if len(color_idxs) >= 3:
            i_warm, i_cool = color_idxs[1], color_idxs[2]
        elif len(color_idxs) == 2:
            i_warm, i_cool = color_idxs[0], color_idxs[1]
        else:
            if color_idxs:
                ic = color_idxs[0]
                styles[ic]["temp"] = round(float(np.clip(styles[ic]["temp"] + 0.16, -0.25, 0.25)), 3)
                styles[ic]["hl_rolloff"] = max(styles[ic]["hl_rolloff"], 0.20)
            styles[1]["contrast_s"] = round(min(0.22, styles[1]["contrast_s"] + 0.10), 3)
            return
        styles[i_warm]["temp"] = round(float(np.clip(styles[i_warm]["temp"] + 0.16, -0.25, 0.25)), 3)
        styles[i_warm]["hl_rolloff"] = max(styles[i_warm]["hl_rolloff"], 0.20)
        styles[i_cool]["temp"] = round(float(np.clip(styles[i_cool]["temp"] - 0.14, -0.25, 0.25)), 3)
        styles[i_cool]["contrast_s"] = round(min(0.22, styles[i_cool]["contrast_s"] + 0.10), 3)


def plan_unique_styles(
    approved_proxy: np.ndarray,
    metrics: Dict[str, Any],
    scene: str,
    src_name: str,
    ollama_url: str,
    model: str,
    n_styles: int,
    recent_titles: Deque[str],
    user_prompt: str = "",
    cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    banned_list = list(recent_titles)[-25:]
    b64 = _img_to_b64(approved_proxy, 768, quality=85)
    intent_line = f'\nUser request (verbatim): "{user_prompt.strip()}"\n' if user_prompt and user_prompt.strip() else ""
    for attempt in range(3):
        avoid_txt = ", ".join(banned_list) if banned_list else "none yet"
        prompt = (
            f"Analyze THIS photo ({src_name} — scene: {scene}). Metrics: {json.dumps(metrics)}{intent_line}\n\n"
            f"Create EXACTLY {n_styles} SPONTANEOUS, DISTINCT color/tone variants tailored solely to this image.\n"
            "RULES:\n"
            "- Every title MUST name a concrete visible element in THIS photo.\n"
            "- Use a descriptive snake_case `name` (2-4 words, never `s1`/`look1`).\n"
            "- No photographer names or generic stock labels.\n"
            f"- Avoid these recent titles/phrases: [{avoid_txt}].\n"
            "- Vary temperature, contrast, saturation, and curves across the variants (at most 1 B&W, only if justified).\n"
            "- Protect highlights (ev_delta <= 0.15 when p99 >= 0.85).\n"
            "- Return STRICT JSON ONLY:\n"
            '{"styles":[{"name":"descriptive_snake_id","title":"Concrete Scene Title","rationale":"1 short sentence",'
            '"ev_delta":0.0,"black_lift":0.0,"shadows":0.0,"midtones":0.0,"highlights":-0.05,'
            '"contrast_s":0.10,"hl_rolloff":0.15,"white_boost":0.0,"temp":0.0,"tint":0.0,'
            '"vibrance":0.0,"color_density":0.05,"sky_darken":0.0,"sky_sat":0.0,'
            '"red_hue":0,"green_hue":0,"green_sat":0.0,"blue_hue":0,"blue_sat":0.0,'
            '"shadow_hue":215,"shadow_sat":0.02,"hi_hue":40,"hi_sat":0.02,"vignette":0.03,'
            '"monochrome":false,"bw_filter":"neutral"}]}'
        )
        data = _ollama_json(ollama_url, model, prompt, [b64], temperature=0.85 if attempt == 0 else 0.65, num_predict=3200, cfg=cfg)
        raw_styles = [st for st in (data.get("styles") or []) if isinstance(st, dict)][:n_styles] if isinstance(data, dict) else []
        styles = [_sanitize_style(st, idx=i + 1) for i, st in enumerate(raw_styles)]
        if len(styles) < (3 if attempt < 2 else 2):
            continue
        seen_names = set()
        for i, st in enumerate(styles):
            if st["name"] in seen_names:
                st["name"] = f"{st['name']}_{i+1}"[:32]
            seen_names.add(st["name"])
        _ensure_param_diversity(styles)
        rep_hits = sum(1 for st in styles if _is_repetitive(st["title"], banned_list))
        if rep_hits <= 1 or attempt == 2:
            return styles
        banned_list.extend(st["title"] for st in styles)
    raise RuntimeError(f"Unique style planning failed for {src_name}")


def _write_recipe_sidecar(path: Path, recipe: Dict[str, Any]) -> str:
    """Atomically write a compact replayable JSON sidecar recipe (zero raw bytes, zero secrets)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))
    return str(path)


def reexport_from_recipe(
    recipe_path: str | Path,
    output_dir: Optional[str | Path] = None,
    *,
    style_filter: Optional[str] = None,
    ev_override: Optional[float] = None,
    temp_override: Optional[float] = None,
    contrast_override: Optional[float] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Re-render full-resolution JPEG(s) from a saved `*_recipe.json` sidecar without calling Ollama."""
    cfg = cfg or load_config()
    rt_cli = _find_rt(cfg)
    rp = Path(recipe_path).resolve()
    data = json.loads(rp.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("source"):
        raise ValueError(f"Invalid recipe JSON: {rp}")
    src = Path(str(data["source"])).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Recipe source photo missing: {src}")
    dest = Path(output_dir).resolve() if output_dir else rp.parent
    dest.mkdir(parents=True, exist_ok=True)

    eff_mode = str(data.get("mode") or "normal").lower()
    is_astro = eff_mode in {"nightscape", "deep_sky"}
    rt_params = dict(data.get("rt_params") or default_rt_params(src, eff_mode))
    if ev_override is not None:
        rt_params["ev"] = round(float(np.clip(float(rt_params.get("ev", 0.0)) + float(ev_override), -3.0, 5.0)), 2)
    use_sky_restore = bool(data.get("use_sky_restore", False))
    chroma_sig = float(data.get("chroma_sigma", 2.6))
    luma_sig = float(data.get("luma_micro_sigma", 0.45))
    active_layers = [l for l in (data.get("active_layers") or []) if isinstance(l, dict)]
    exif_b = extract_dng_exif_bytes(src)

    full_rt = _render_stage(
        rt_cli, src, rt_params, cfg, max_side=None,
        use_sky_restore=use_sky_restore, chroma_sigma=chroma_sig,
        luma_micro_sigma=luma_sig, is_astro=is_astro,
    )
    if (temp_override is not None or contrast_override is not None) and is_astro:
        if temp_override is not None:
            full_rt = apply_wb_adjust(full_rt, temp=float(np.clip(temp_override, -0.35, 0.35)))
        if contrast_override is not None:
            full_rt = apply_tone_curve(full_rt, contrast_s=float(np.clip(contrast_override, -0.20, 0.35)))
    full_sky_mask = build_sky_mask(full_rt, is_linear=False, force=True)[0] if is_astro else None
    win_spec = {
        "layers": active_layers,
        "post_ev": float(data.get("candidate_post_ev", 0.0)),
        "tone": dict(data.get("candidate_tone") or {}),
    }
    full_img, _, _ = apply_candidate(full_rt, win_spec, sky_mask=full_sky_mask)
    trails_removed = 0
    if is_astro and bool(data.get("remove_trails", True)):
        full_img, trails_removed, _ = remove_sky_trails(full_img, full_sky_mask)

    outputs: List[str] = []
    if is_astro:
        out_p = dest / f"{src.stem}_BEST.jpg"
        save_jpg(full_img, out_p, max_side=0, quality=100, exif_bytes=exif_b)
        outputs.append(str(out_p))
    else:
        indexed_styles = [(i, st) for i, st in enumerate(data.get("styles") or [], 1) if isinstance(st, dict)]
        if style_filter:
            flt = style_filter.strip().lower()
            indexed_styles = [(i, st) for i, st in indexed_styles if flt in str(st.get("name", "")).lower() or flt in str(st.get("title", "")).lower()]
        for orig_idx, st in indexed_styles:
            st_mod = dict(st)
            if temp_override is not None:
                st_mod["temp"] = float(st_mod.get("temp", 0.0)) + float(temp_override)
            if contrast_override is not None:
                st_mod["contrast_s"] = float(st_mod.get("contrast_s", 0.10)) + float(contrast_override)
            san = _sanitize_style(st_mod, idx=orig_idx)
            img = apply_style(full_img, san, idx=orig_idx)
            out_p = dest / f"{src.stem}_{orig_idx}_{san['name']}.jpg"
            save_jpg(img, out_p, max_side=0, quality=100, exif_bytes=exif_b)
            outputs.append(str(out_p))
    return {"recipe": str(rp), "source": str(src), "mode": eff_mode, "trails_removed": trails_removed, "outputs": outputs}


def run_photo_pipeline(
    src_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "auto",
    model: Optional[str] = None,
    n_styles: int = 5,
    is_stack: bool = False,
    final_only: bool = True,
    save_recipes: bool = False,
    recipe_dir: Optional[str | Path] = None,
    best_of: Optional[int] = None,
    user_prompt: str = "",
    recent_titles: Optional[Deque[str]] = None,
    hist_path: Optional[Path] = None,
    cfg: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = apply_provider_overrides(cfg or load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    prov_name = prov_spec["provider"]
    eff_model = prov_spec["model"]
    ollama_url = prov_spec["base_url"]
    rt_cli = _find_rt(cfg)
    src = Path(src_path).resolve()
    dest = Path(output_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    eff_mode = detect_mode(src, mode)
    is_raw = is_raw_file(src)
    is_astro = eff_mode in {"nightscape", "deep_sky"}
    eff_best_of = int(best_of) if best_of is not None else (3 if is_astro else 1)
    exif_b = extract_dng_exif_bytes(src)
    t0 = time.time()

    raw_noise = _measure_native_raw_noise(src)
    base_params = _base_rt_params(src, eff_mode)
    t_s = time.time()
    before_proxy = render_with_rawtherapee(rt_cli, src, base_params, max_side=960)
    m0 = _measure_metrics(before_proxy)
    zones0 = analyze_spatial_zones(before_proxy, mode=eff_mode)
    stage_s: Dict[str, float] = {"rt_proxy": round(time.time() - t_s, 2)}

    t_s = time.time()
    diag = diagnose_image(
        before_proxy, m0, raw_noise, base_params, eff_mode, is_stack,
        ollama_url, eff_model, zones=zones0, user_prompt=user_prompt, cfg=cfg,
    )
    stage_s["diag_vlm"] = round(time.time() - t_s, 2)
    chosen = list(diag["passes"])

    cur_params = dict(base_params)
    for p_name in chosen:
        if p_name != "sky_restore":
            cur_params = apply_pass(p_name, cur_params, diag, m0, raw_noise, eff_mode, is_raw, is_stack)
    if is_astro and is_raw:
        cur_params["vibrance"] = 10
        cur_params["dehaze"] = 4

    use_sky_restore = is_astro and ("sky_restore" in chosen)
    chroma_sig, luma_sig = 2.6, 0.45
    t_s = time.time()
    rt_after_proxy = _render_stage(
        rt_cli, src, cur_params, cfg, max_side=960,
        use_sky_restore=use_sky_restore, chroma_sigma=chroma_sig,
        luma_micro_sigma=luma_sig, is_astro=is_astro,
    )
    # Reuse one guided sky mask on astro proxies so dome before/after metrics compare identical sky pixels.
    proxy_sky_mask = build_sky_mask(rt_after_proxy, is_linear=False, force=True)[0] if is_astro else None
    zones_dev = analyze_spatial_zones(rt_after_proxy, mode=eff_mode, sky_mask=proxy_sky_mask)
    active_layers = build_auto_layers(zones_dev, eff_mode, diag=diag)
    after_proxy, layer_mask, proxy_sky_mask, _ = apply_layer_stack(rt_after_proxy, active_layers, sky_mask=proxy_sky_mask)
    m_after = _measure_metrics(after_proxy)
    layer_names = [l["name"] for l in active_layers]
    stage_s["proxy_apply"] = round(time.time() - t_s, 2)

    t_s = time.time()
    qa = review_pass(before_proxy, after_proxy, chosen + layer_names, m_after, eff_mode, ollama_url, eff_model, mask01=layer_mask if active_layers else None, cfg=cfg)
    stage_s["qa_vlm"] = round(time.time() - t_s, 2)
    verdict = str(qa.get("verdict") or "PASS").upper()
    qa_actions = [f"round1:{verdict} ({qa.get('reason','')})"]

    # Targeted single correction pass (always replays the exact same sky_restore + layer stack!)
    skip_round2 = False
    reverted = (verdict == "REVERT")
    if verdict != "PASS":
        if verdict == "STRONGER_NR":
            cur_params["lab_auto_chroma_nr"] = is_raw
            cur_params["nr_median_ab"] = True
            cur_params["luma_denoise"] = min(38, int(cur_params.get("luma_denoise", 0)) + 14)
            cur_params["nr_ldetail"] = max(45, int(cur_params.get("nr_ldetail", 68)) - 12)
            cur_params["epd_strength"] = 0.0
            chroma_sig, luma_sig = 3.2, 0.65
            if "denoise_adaptive" not in chosen:
                chosen.append("denoise_adaptive")
        elif verdict in {"TIGHTEN_MASK", "STRONGER_HL", "STRONGER_SH"}:
            updated_layers = tighten_layers(active_layers, verdict)
            if updated_layers == active_layers:
                skip_round2 = True
            active_layers = updated_layers
        elif verdict == "LESS_EV":
            cur_params["ev"] = round(float(cur_params["ev"]) - 0.28, 2)
            cur_params["highlight_compr"] = min(90, int(cur_params.get("highlight_compr", 50)) + 15)
        elif verdict == "MORE_EV":
            cur_params["ev"] = round(float(cur_params["ev"]) + 0.25, 2)
        elif verdict == "LESS_SHARP":
            cur_params["epd_strength"] = 0.0
            cur_params["dehaze"] = 0
        elif verdict == "REVERT":
            cur_params = dict(base_params)
            use_sky_restore = False
            active_layers = []
            chosen = ["reverted_to_neutral"]

        if verdict == "REVERT":
            after_proxy = before_proxy
            layer_mask = np.zeros(before_proxy.shape[:2], dtype=np.float32)
            m_after = m0
        elif not skip_round2:
            if verdict not in {"TIGHTEN_MASK", "STRONGER_HL", "STRONGER_SH"}:
                rt_after_proxy = _render_stage(
                    rt_cli, src, cur_params, cfg, max_side=960,
                    use_sky_restore=use_sky_restore, chroma_sigma=chroma_sig,
                    luma_micro_sigma=luma_sig, is_astro=is_astro,
                )
                proxy_sky_mask = build_sky_mask(rt_after_proxy, is_linear=False, force=True)[0] if is_astro else None
            after_proxy, layer_mask, proxy_sky_mask, _ = apply_layer_stack(rt_after_proxy, active_layers, sky_mask=proxy_sky_mask)
            m_after = _measure_metrics(after_proxy)
            layer_names = [l["name"] for l in active_layers]
            qa2 = review_pass(before_proxy, after_proxy, chosen + layer_names, m_after, eff_mode, ollama_url, eff_model, mask01=layer_mask if active_layers else None, cfg=cfg)
            v2 = str(qa2.get("verdict") or "PASS").upper()
            qa_actions.append(f"round2:{v2} ({qa2.get('reason','')})")
            if v2 == "REVERT":
                reverted = True
                cur_params = dict(base_params)
                use_sky_restore = False
                active_layers = []
                layer_names = []
                chosen = ["reverted_to_neutral"]
                after_proxy = before_proxy
                m_after = m0
            qa = qa2

    # Best-of-N proxy exploration + deterministic eval gate + fresh-context blind verifier
    win_spec: Dict[str, Any] = {"id": "A", "strategy": "builder_base", "layers": active_layers, "tone": {}, "post_ev": 0.0}
    best_of_meta: Optional[Dict[str, Any]] = None
    if eff_best_of >= 2 and not reverted:
        t_bn = time.time()
        is_noisy = "denoise_adaptive" in chosen or float(raw_noise.get("native_nsr") or 0.0) >= 0.15
        bn = run_best_of_n(
            rt_after_proxy, active_layers, eff_mode, eff_best_of,
            is_noisy=is_noisy, sky_mask=proxy_sky_mask,
            measure_fn=_measure_metrics, b64_fn=_img_to_b64,
            ollama_json_fn=lambda url, mdl, prm, imgs, **kw: _ollama_json(url, mdl, prm, imgs, cfg=cfg, **kw),
            ollama_url=ollama_url, model=eff_model, user_prompt=user_prompt,
        )
        win_spec = bn["spec"]
        active_layers = list(win_spec.get("layers") or [])
        after_proxy = bn["image"]
        layer_mask = bn["mask"]
        proxy_sky_mask = bn["sky_mask"]
        m_after = bn["metrics"]
        layer_names = [l["name"] for l in active_layers]
        best_of_meta = {
            "n": eff_best_of,
            "winner_id": bn["winner_id"],
            "winner_strategy": bn["winner_strategy"],
            "winner_score": bn["winner_score"],
            "winner_source": bn["winner_source"],
            "verifier_pick": bn["verifier_pick"],
            "verifier_reason": bn["verifier_reason"],
            "slot_map": bn.get("slot_map", {}),
            "candidates": bn["eval_rows"],
        }
        stage_s["best_of_verify"] = round(time.time() - t_bn, 2)

    def _render_full_bundle() -> Tuple[np.ndarray, int, float, float]:
        tf0 = time.time()
        f_rt = _render_stage(
            rt_cli, src, cur_params, cfg, max_side=None,
            use_sky_restore=use_sky_restore, chroma_sigma=chroma_sig,
            luma_micro_sigma=luma_sig, is_astro=is_astro,
        )
        rt_dt = round(time.time() - tf0, 2)
        tl0 = time.time()
        f_sky = build_sky_mask(f_rt, is_linear=False, force=True)[0] if is_astro else None
        full_spec = dict(win_spec, layers=active_layers)
        f_img, _f_mask, _ = apply_candidate(f_rt, full_spec, sky_mask=f_sky)
        n_trails = 0
        if is_astro:
            f_img, n_trails, _ = remove_sky_trails(f_img, f_sky)
        ly_dt = round(time.time() - tl0, 2)
        return f_img, n_trails, rt_dt, ly_dt

    zones_after = analyze_spatial_zones(after_proxy, mode=eff_mode, sky_mask=proxy_sky_mask)
    if not final_only:
        save_jpg(zones_dev["overlay"], dest / f"{src.stem}_zones.jpg", max_side=960, quality=92)
        if active_layers and float(np.max(layer_mask)) > 0.05:
            save_jpg(make_layer_qa_strip(before_proxy, after_proxy, layer_mask, label="ACTIVE MASKS"), dest / f"{src.stem}_mask_qa.jpg", max_side=1200, quality=92)

    recipe_base_dir = Path(recipe_dir).resolve() if recipe_dir else dest
    recipe_path_out = ""
    if is_astro:
        full_img, trails_removed, rt_dt, ly_dt = _render_full_bundle()
        stage_s["rt_full"] = rt_dt
        stage_s["layers_full"] = ly_dt
        t_s = time.time()
        jpg_p = dest / f"{src.stem}_BEST.jpg"
        save_jpg(full_img, jpg_p, max_side=0, quality=100, exif_bytes=exif_b)
        outputs = [str(jpg_p)]
        if not final_only:
            tif_p = dest / f"{src.stem}_BEST_16bit.tif"
            crop_p = dest / f"{src.stem}_BEST_1to1.jpg"
            save_tiff_16bit(full_img, tif_p)
            make_detail_crops_1to1(None, full_img, crop_p, crop_size=440)
            outputs += [str(tif_p), str(crop_p)]
        full_metrics = _measure_metrics(full_img)
        if save_recipes:
            recipe_path_out = _write_recipe_sidecar(recipe_base_dir / f"{src.stem}_recipe.json", {
                "version": 1, "source": str(src), "mode": eff_mode, "provider": prov_name, "model": eff_model,
                "is_stack": bool(is_stack), "rt_params": cur_params,
                "use_sky_restore": bool(use_sky_restore), "chroma_sigma": chroma_sig,
                "luma_micro_sigma": luma_sig, "active_layers": active_layers,
                "candidate_post_ev": float(win_spec.get("post_ev") or 0.0),
                "candidate_tone": dict(win_spec.get("tone") or {}),
                "best_of": best_of_meta,
                "remove_trails": True, "trails_removed": trails_removed,
                "qa_actions": qa_actions, "metrics": full_metrics,
            })
        stage_s["save"] = round(time.time() - t_s, 2)
        return {
            "source": str(src), "mode": eff_mode, "raw_noise": raw_noise, "passes": chosen,
            "layers": layer_names, "trails_removed": trails_removed,
            "best_of": best_of_meta,
            "sky_glow_before": zones_dev.get("sky_glow"), "sky_glow_after": zones_after.get("sky_glow"),
            "qa_actions": qa_actions, "shape": list(full_img.shape), "stage_s": stage_s,
            "metrics": full_metrics, "recipe_path": recipe_path_out, "outputs": outputs,
            "elapsed_s": round(time.time() - t0, 1),
        }

    if recent_titles is None:
        recent_titles = deque(_load_history(hist_path), maxlen=_HIST_MAX)
    # Overlap GPU Ollama style planning with CPU RawTherapee full-res decode + stripwise layers!
    t_ov = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_render = pool.submit(_render_full_bundle)
        fut_styles = pool.submit(
            plan_unique_styles, after_proxy, m_after,
            str(diag.get("scene") or "photo"), src.name, ollama_url, eff_model, n_styles, recent_titles, user_prompt, cfg,
        )
        full_img, _trails, rt_dt, ly_dt = fut_render.result()
        styles = fut_styles.result()
    stage_s["rt_full"] = rt_dt
    stage_s["layers_full"] = ly_dt
    stage_s["overlap_wall"] = round(time.time() - t_ov, 2)

    t_s = time.time()
    outputs, titles = [], []
    for idx, st in enumerate(styles, 1):
        img = apply_style(full_img, st, idx=idx)
        stem = f"{src.stem}_{idx}_{st['name']}"
        jpg_p = dest / f"{stem}.jpg"
        save_jpg(img, jpg_p, max_side=0, quality=100, exif_bytes=exif_b)
        outputs.append(str(jpg_p))
        if not final_only:
            tif_p = dest / f"{stem}_16bit.tif"
            crop_p = dest / f"{stem}_1to1.jpg"
            save_tiff_16bit(img, tif_p)
            make_detail_crops_1to1(None, img, crop_p, crop_size=420)
            outputs += [str(tif_p), str(crop_p)]
        titles.append(st["title"])
        recent_titles.append(st["title"])
    if save_recipes:
        recipe_path_out = _write_recipe_sidecar(recipe_base_dir / f"{src.stem}_recipe.json", {
            "version": 1, "source": str(src), "mode": eff_mode, "provider": prov_name, "model": eff_model,
            "scene": diag.get("scene"), "is_stack": bool(is_stack),
            "rt_params": cur_params, "active_layers": active_layers,
            "candidate_post_ev": float(win_spec.get("post_ev") or 0.0),
            "candidate_tone": dict(win_spec.get("tone") or {}),
            "best_of": best_of_meta,
            "styles": styles, "qa_actions": qa_actions, "metrics": m_after,
        })
    stage_s["styles_render_save"] = round(time.time() - t_s, 2)
    _save_history(hist_path, list(recent_titles))
    return {
        "source": str(src), "mode": eff_mode, "scene": diag.get("scene"), "raw_noise": raw_noise,
        "passes": chosen, "layers": layer_names, "best_of": best_of_meta,
        "hotspots_before": zones_dev.get("hotspots"), "hotspots_after": zones_after.get("hotspots"),
        "qa_actions": qa_actions, "titles": titles, "stage_s": stage_s,
        "shape": list(full_img.shape), "recipe_path": recipe_path_out,
        "outputs": outputs, "elapsed_s": round(time.time() - t0, 1),
    }


def run_pipeline(
    input_path: str,
    output_dir: str,
    *,
    mode: str = "auto",
    model: Optional[str] = None,
    n_styles: int = 5,
    is_stack: bool = False,
    final_only: bool = True,
    save_recipes: bool = False,
    recipe_dir: Optional[str] = None,
    best_of: Optional[int] = None,
    user_prompt: str = "",
    limit: Optional[int] = None,
    resume: bool = True,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = apply_provider_overrides(load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    eff_model = prov_spec["model"]
    p = Path(input_path).resolve()
    dest = Path(output_dir).resolve()
    n_styles = max(1, min(9, int(n_styles)))
    hist_path = Path(__file__).resolve().parent.parent / ".photoai_style_history.json"
    recent = deque(_load_history(hist_path), maxlen=_HIST_MAX)

    if p.is_file():
        return run_photo_pipeline(
            p, dest, mode=mode, model=eff_model, n_styles=n_styles, is_stack=is_stack,
            final_only=final_only, save_recipes=save_recipes, recipe_dir=recipe_dir,
            best_of=best_of, user_prompt=user_prompt,
            recent_titles=recent, hist_path=hist_path, cfg=cfg,
        )
    if not p.is_dir():
        raise FileNotFoundError(f"Input not found: {p}")

    dng_bases = {f.stem.split(".")[0] for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".dng"}
    files = sorted(
        f for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in _EXTS
        and not (f.suffix.lower() in {".jpg", ".jpeg"} and f.stem.split(".")[0] in dng_bases)
    )
    if limit is not None and limit > 0:
        files = files[: int(limit)]

    run_id = uuid.uuid4().hex[:8]
    entry_point = "cli"
    min_existing_styles = min(3, max(1, int(n_styles)))
    results, errors, skipped, repaired = [], [], 0, 0
    total = len(files)
    for idx, f in enumerate(files, 1):
        eff = detect_mode(f, mode)
        if resume:
            if eff in {"nightscape", "deep_sky"}:
                cand = dest / f"{f.stem}_BEST.jpg"
                if cand.exists():
                    if is_valid_jpg(cand):
                        skipped += 1
                        continue
                    print(f"[{idx}/{total}] RESUME_CORRUPT_RERUN {cand.name}", flush=True)
                    repaired += 1
            elif eff == "normal":
                existing = sorted(dest.glob(f"{glob.escape(f.stem)}_[1-9]_*.jpg"))
                valid_existing = [x for x in existing if is_valid_jpg(x)]
                if len(valid_existing) >= min_existing_styles and len(valid_existing) == len(existing):
                    skipped += 1
                    continue
                if existing and len(valid_existing) < len(existing):
                    print(f"[{idx}/{total}] RESUME_CORRUPT_RERUN {f.name} ({len(valid_existing)}/{len(existing)} valid)", flush=True)
                    repaired += 1
        try:
            res = run_photo_pipeline(
                f, dest, mode=eff, model=eff_model, n_styles=n_styles, is_stack=is_stack,
                final_only=final_only, save_recipes=save_recipes, recipe_dir=recipe_dir,
                best_of=best_of, user_prompt=user_prompt,
                recent_titles=recent, hist_path=hist_path, cfg=cfg,
            )
            results.append(res)
            _emit_run_event({
                "run_id": run_id, "entry_point": entry_point, "status": "ok",
                "provider": prov_spec["provider"], "model": eff_model,
                "file": f.name, "mode": eff, "total_s": res["elapsed_s"],
                "stage_s": res.get("stage_s"), "passes": res["passes"],
                "layers": res.get("layers", []), "qa": res.get("qa_actions", []),
                "best_of": res.get("best_of"),
            })
            print(
                f"[{idx}/{total}] OK {eff} {f.name} ({res['elapsed_s']}s) "
                f"passes={res['passes']} layers={res.get('layers', [])} stage={res.get('stage_s')}",
                flush=True,
            )
        except Exception as exc:
            errors.append({"file": str(f), "mode": eff, "error": str(exc)})
            _emit_run_event({
                "run_id": run_id, "entry_point": entry_point, "status": "err",
                "file": f.name, "mode": eff, "error": str(exc)[:240],
            })
            print(f"[{idx}/{total}] ERR {eff} {f.name}: {exc}", flush=True)
    return {
        "run_id": run_id, "processed": len(results), "skipped": skipped,
        "repaired": repaired, "failed": len(errors),
        "output_dir": str(dest), "items": results, "errors": errors,
    }
