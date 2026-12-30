"""Non-destructive linear-light layer stack, edge-aware compound masks, hotspot detection, and mask QA.

Uses vectorized NumPy + Pillow + PhotoAI's existing `image_io` primitives, plus an optional local
`u2netp.onnx` (4.57 MB, Apache-2.0) subject-segmentation runtime via `onnxruntime` for
`kind="semantic"` (`semantic_class="subject"|"background"`) masks.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .image_io import (
    build_sky_mask,
    gaussian_blur_2d,
    guided_filter_base,
    luma,
    resample_2d_bilinear,
    rgb_to_hsl,
    run_stripwise,
)

_U2NETP_PATH = Path(__file__).resolve().parent.parent / "tools" / "models" / "u2netp.onnx"
_U2NETP_SESSION: Any = None
_U2NETP_FAILED: bool = False

_VALID_MASK_KINDS = {
    "all", "sky", "foreground", "horizon", "radial", "linear_grad",
    "lum_range", "hsl_range", "semantic",
}
_VALID_COMBINE = {"intersect", "add", "subtract"}
_VALID_BLENDS = {"normal", "soft_light", "multiply", "screen", "luminosity"}


def _u2netp_subject_mask(img01: np.ndarray) -> Optional[np.ndarray]:
    """Run local `u2netp.onnx` (320x320 CPU ORT, ~0.13s) for salient subject segmentation."""
    global _U2NETP_SESSION, _U2NETP_FAILED
    if _U2NETP_FAILED or not _U2NETP_PATH.exists():
        return None
    if _U2NETP_SESSION is None:
        try:
            import onnxruntime as ort
            _U2NETP_SESSION = ort.InferenceSession(str(_U2NETP_PATH), providers=["CPUExecutionProvider"])
        except Exception:
            _U2NETP_FAILED = True
            return None
    h, w = img01.shape[:2]
    im = Image.fromarray(np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").resize(
        (320, 320), Image.Resampling.BILINEAR
    )
    inp = np.asarray(im, dtype=np.float32) / 255.0
    inp = (inp - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, ...])
    in_name = _U2NETP_SESSION.get_inputs()[0].name
    pred = _U2NETP_SESSION.run(None, {in_name: inp})[0][0, 0]
    span = float(pred.max() - pred.min())
    if span < 1e-6:
        return None
    pred = np.clip((pred - float(pred.min())) / span, 0.0, 1.0)
    mask_im = Image.fromarray((pred * 255.0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(mask_im, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Linear color space & joint edge-preserving mask refinement
# ---------------------------------------------------------------------------
# Precomputed 4096-entry linear-interpolated LUTs avoid slow np.power(..., 2.4) on 50 MP buffers (<2e-5 max err).
_LUT_N = 4096
_LUT_GRID = np.linspace(0.0, 1.0, _LUT_N + 1, dtype=np.float32)
_SRGB_TO_LIN_LUT = np.where(
    _LUT_GRID <= 0.04045, _LUT_GRID / 12.92, np.power((_LUT_GRID + 0.055) / 1.055, 2.4)
).astype(np.float32)
_LIN_TO_SRGB_LUT = np.where(
    _LUT_GRID <= 0.0031308, _LUT_GRID * 12.92, 1.055 * np.power(np.maximum(_LUT_GRID, 1e-8), 1.0 / 2.4) - 0.055
).astype(np.float32)


def _lut_lerp(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
    scaled = np.clip(arr, 0.0, 1.0) * float(_LUT_N)
    idx = np.minimum(scaled.astype(np.int32), _LUT_N - 1)
    frac = scaled - idx
    v0 = lut[idx]
    return (v0 + (lut[idx + 1] - v0) * frac).astype(np.float32)


def srgb_to_linear(img01: np.ndarray) -> np.ndarray:
    return _lut_lerp(img01, _SRGB_TO_LIN_LUT)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    return _lut_lerp(lin, _LIN_TO_SRGB_LUT)


def joint_guided_filter(
    mask: np.ndarray,
    guide_luma: np.ndarray,
    r_sigma: float = 12.0,
    eps: float = 0.008,
) -> np.ndarray:
    """
    Edge-preserving joint guided filter (He et al. 2010): snaps soft `mask` edges to
    high-contrast boundaries in `guide_luma` (trees, mountain ridges, tents, roofs) with zero halos.
    Solves coefficients on a fast downsampled grid, then evaluates stripwise at full resolution.
    """
    h, w = mask.shape[:2]
    m = np.clip(mask, 0.0, 1.0).astype(np.float32, copy=False)
    g = np.clip(guide_luma, 0.0, 1.0).astype(np.float32, copy=False)
    if min(h, w) < 16 or r_sigma <= 0.5:
        return m
    max_work = 480.0
    if max(h, w) > max_work:
        s = max_work / float(max(h, w))
        hs, ws = max(16, int(round(h * s))), max(16, int(round(w * s)))
        ms = resample_2d_bilinear(m, hs, ws)
        gs = resample_2d_bilinear(g, hs, ws)
        sig_s = max(1.0, float(r_sigma) * s)
        mi = gaussian_blur_2d(gs, sig_s)
        mp = gaussian_blur_2d(ms, sig_s)
        vi = np.maximum(gaussian_blur_2d(gs * gs, sig_s) - mi * mi, 0.0)
        cov = gaussian_blur_2d(gs * ms, sig_s) - mi * mp
        a_s = cov / (vi + float(eps))
        b_s = mp - a_s * mi
        a_full = resample_2d_bilinear(gaussian_blur_2d(a_s, sig_s), h, w)
        b_full = resample_2d_bilinear(gaussian_blur_2d(b_s, sig_s), h, w)
        return run_stripwise(g, lambda p, y0, y1, _h, _w: np.clip(a_full[y0:y1] * p + b_full[y0:y1], 0.0, 1.0))

    mi = gaussian_blur_2d(g, r_sigma)
    mp = gaussian_blur_2d(m, r_sigma)
    vi = np.maximum(gaussian_blur_2d(g * g, r_sigma) - mi * mi, 0.0)
    cov = gaussian_blur_2d(g * m, r_sigma) - mi * mp
    a = cov / (vi + float(eps))
    b = mp - a * mi
    return np.clip(gaussian_blur_2d(a, r_sigma) * g + gaussian_blur_2d(b, r_sigma), 0.0, 1.0).astype(np.float32)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


# ---------------------------------------------------------------------------
# Boundary validation / normalization
# ---------------------------------------------------------------------------
def normalize_mask_spec(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and normalize a JSON-serializable MaskSpec at the boundary."""
    d = dict(raw or {})
    kind = str(d.get("kind") or d.get("region") or "all").strip().lower()
    if kind not in _VALID_MASK_KINDS:
        kind = "all"
    combine = str(d.get("combine") or "intersect").strip().lower()
    if combine not in _VALID_COMBINE:
        combine = "intersect"
    spec: Dict[str, Any] = {
        "kind": kind,
        "invert": bool(d.get("invert", False)),
        "feather": float(np.clip(d.get("feather", 0.14), 0.01, 0.80)),
        "refine_guided": bool(d.get("refine_guided", kind in {"lum_range", "hsl_range", "sky", "foreground"})),
        "guided_radius_frac": float(np.clip(d.get("guided_radius_frac", 0.012 if kind == "semantic" else 0.03), 0.005, 0.10)),
        "guided_eps": float(np.clip(d.get("guided_eps", 0.002 if kind == "semantic" else 0.008), 0.0005, 0.08)),
        "combine": combine,
    }
    if kind == "radial":
        spec.update({
            "cx": float(np.clip(d.get("cx", 0.5), 0.0, 1.0)),
            "cy": float(np.clip(d.get("cy", 0.5), 0.0, 1.0)),
            "rx": float(np.clip(d.get("rx", 0.30), 0.04, 1.5)),
            "ry": float(np.clip(d.get("ry", 0.30), 0.04, 1.5)),
            "feather": float(np.clip(d.get("feather", 0.45), 0.05, 1.0)),
        })
    elif kind == "linear_grad":
        spec.update({
            "x0": float(np.clip(d.get("x0", 0.5), -0.5, 1.5)),
            "y0": float(np.clip(d.get("y0", 0.0), -0.5, 1.5)),
            "x1": float(np.clip(d.get("x1", 0.5), -0.5, 1.5)),
            "y1": float(np.clip(d.get("y1", 0.55), -0.5, 1.5)),
        })
    elif kind == "lum_range":
        lo = float(np.clip(d.get("lum_lo", 0.70), 0.0, 0.99))
        hi = float(np.clip(d.get("lum_hi", 1.0), lo + 0.01, 1.0))
        spec.update({"lum_lo": lo, "lum_hi": hi})
    elif kind == "hsl_range":
        lo = float(np.clip(d.get("lum_lo", 0.0), 0.0, 0.99))
        hi = float(np.clip(d.get("lum_hi", 1.0), lo + 0.01, 1.0))
        s_lo = float(np.clip(d.get("sat_min", 0.08), 0.0, 0.99))
        s_hi = float(np.clip(d.get("sat_max", 1.0), s_lo + 0.01, 1.0))
        spec.update({
            "hue_center": float(d.get("hue_center", 215.0)) % 360.0,
            "hue_width": float(np.clip(d.get("hue_width", 35.0), 4.0, 180.0)),
            "sat_min": s_lo,
            "sat_max": s_hi,
            "lum_lo": lo,
            "lum_hi": hi,
        })
    elif kind == "semantic":
        spec["semantic_class"] = str(d.get("semantic_class") or "sky").strip().lower()

    subs = d.get("submasks")
    if isinstance(subs, list) and subs:
        spec["submasks"] = [normalize_mask_spec(s) for s in subs[:4] if isinstance(s, dict)]
    return spec


def normalize_layer(raw: Dict[str, Any], default_name: str = "layer") -> Dict[str, Any]:
    """Validate and normalize a JSON-serializable Layer spec at the boundary."""
    name = str(raw.get("name") or default_name).strip()[:48] or default_name
    blend = str(raw.get("blend_mode") or "normal").strip().lower()
    if blend not in _VALID_BLENDS:
        blend = "normal"
    raw_ops = raw.get("ops")
    ops_in: Dict[str, Any] = raw_ops if isinstance(raw_ops, dict) else raw
    ops = {
        "ev": round(float(np.clip(ops_in.get("ev", 0.0), -2.0, 2.0)), 3),
        "highlights": round(float(np.clip(ops_in.get("highlights", 0.0), -1.0, 0.5)), 3),
        "shadows": round(float(np.clip(ops_in.get("shadows", 0.0), -0.5, 1.0)), 3),
        "contrast": round(float(np.clip(ops_in.get("contrast", 0.0), -0.5, 0.6)), 3),
        "clarity": round(float(np.clip(ops_in.get("clarity", 0.0), -0.3, 0.5)), 3),
        "dehaze": round(float(np.clip(ops_in.get("dehaze", 0.0), 0.0, 0.5)), 3),
        "temp_shift": round(float(np.clip(ops_in.get("temp_shift", 0.0), -0.35, 0.35)), 3),
        "tint_shift": round(float(np.clip(ops_in.get("tint_shift", 0.0), -0.35, 0.35)), 3),
        "saturation": round(float(np.clip(ops_in.get("saturation", 0.0), -0.8, 0.8)), 3),
        "sky_glow_clean": round(float(np.clip(ops_in.get("sky_glow_clean", 0.0), 0.0, 1.0)), 3),
        "chroma_nr": round(float(np.clip(ops_in.get("chroma_nr", 0.0), 0.0, 4.0)), 2),
    }
    raw_mask = raw.get("mask")
    if isinstance(raw_mask, str):
        mask_in: Dict[str, Any] = {"kind": raw_mask}
    elif isinstance(raw_mask, dict):
        mask_in = raw_mask
    else:
        mask_in = {"kind": raw.get("region", "all")}
    return {
        "name": name,
        "mask": normalize_mask_spec(mask_in),
        "ops": ops,
        "blend_mode": blend,
        "opacity": round(float(np.clip(raw.get("opacity", 1.0), 0.0, 1.0)), 3),
        "enabled": bool(raw.get("enabled", True)),
    }


def _layer_is_noop(layer: Dict[str, Any]) -> bool:
    if not layer.get("enabled", True) or float(layer.get("opacity", 1.0)) <= 1e-4:
        return True
    ops = layer.get("ops") or {}
    return all(abs(float(v)) <= 1e-4 for v in ops.values())


# ---------------------------------------------------------------------------
# Mask builders (pure float32)
# ---------------------------------------------------------------------------
def _range_mask(vals: np.ndarray, lo: float, hi: float, feather: float) -> np.ndarray:
    f = max(0.01, float(feather))
    low_edge = _smoothstep((vals - (lo - f)) / f) if lo > 0.0 else np.ones_like(vals, dtype=np.float32)
    high_edge = _smoothstep(((hi + f) - vals) / f) if hi < 1.0 else np.ones_like(vals, dtype=np.float32)
    return (low_edge * high_edge).astype(np.float32)


def _ensure_sky(
    img01: np.ndarray,
    sky_mask: Optional[np.ndarray],
    horizon_band: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img01.shape[:2]
    if sky_mask is None or sky_mask.shape[:2] != (h, w):
        sm, _conf, hb = build_sky_mask(img01, is_linear=False, force=True)
    else:
        sm, hb = sky_mask, horizon_band
    if sm is None:
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        sm = np.broadcast_to(_smoothstep((0.60 - yy) / 0.30), (h, w)).copy()
        hb = np.broadcast_to(np.exp(-0.5 * ((yy - 0.50) / 0.12) ** 2).astype(np.float32), (h, w)).copy()
    if hb is None or hb.shape[:2] != (h, w):
        hb = np.zeros((h, w), dtype=np.float32)
    return np.clip(sm, 0.0, 1.0).astype(np.float32), np.clip(hb, 0.0, 1.0).astype(np.float32)


def _eval_single_mask(
    img01: np.ndarray,
    spec: Dict[str, Any],
    guide_luma: np.ndarray,
    sky_mask: Optional[np.ndarray],
    horizon_band: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    h, w = img01.shape[:2]
    kind = spec["kind"]
    if kind == "all":
        m = np.ones((h, w), dtype=np.float32)
    elif kind in {"sky", "foreground", "horizon"}:
        sm, hb = _ensure_sky(img01, sky_mask, horizon_band)
        sky_mask, horizon_band = sm, hb
        m = sm if kind == "sky" else ((1.0 - sm).astype(np.float32) if kind == "foreground" else hb)
    elif kind == "radial":
        cx, cy = spec["cx"], spec["cy"]
        rx, ry = max(0.04, spec["rx"]), max(0.04, spec["ry"])
        feather = max(0.05, spec["feather"])
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        inner = max(0.0, 1.0 - feather)
        m = 1.0 - _smoothstep((dist - inner) / max(1e-4, 1.0 - inner))
    elif kind == "linear_grad":
        x0, y0, x1, y1 = spec["x0"], spec["y0"], spec["x1"], spec["y1"]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / max(1e-4, dx * dx + dy * dy), 0.0, 1.0)
        m = 0.5 + 0.5 * np.cos(t * math.pi)
    elif kind == "lum_range":
        m = _range_mask(guide_luma, spec["lum_lo"], spec["lum_hi"], spec["feather"])
    elif kind == "hsl_range":
        max_w = 640.0
        if max(h, w) > max_w:
            sc = max_w / float(max(h, w))
            hs, ws = max(16, int(round(h * sc))), max(16, int(round(w * sc)))
            small = np.stack([resample_2d_bilinear(img01[..., c], hs, ws) for c in range(3)], axis=-1)
        else:
            small = img01
        hh, ss, ll = rgb_to_hsl(small)
        hc = spec["hue_center"] / 360.0
        hw = spec["hue_width"] / 360.0
        hd = np.abs((hh - hc + 0.5) % 1.0 - 0.5)
        h_m = np.where(hd < hw, np.cos((hd / max(1e-4, hw)) * (math.pi / 2.0)) ** 2, 0.0).astype(np.float32)
        s_m = _range_mask(ss, spec["sat_min"], spec["sat_max"], 0.08)
        l_m = _range_mask(ll, spec["lum_lo"], spec["lum_hi"], spec["feather"])
        ms = (h_m * s_m * l_m).astype(np.float32)
        m = resample_2d_bilinear(ms, h, w) if ms.shape != (h, w) else ms
    elif kind == "semantic":
        cls_name = spec.get("semantic_class", "subject")
        if cls_name in {"subject", "background"}:
            sem = _u2netp_subject_mask(img01)
            if sem is not None:
                m = sem if cls_name == "subject" else (1.0 - sem).astype(np.float32)
            else:
                sm, hb = _ensure_sky(img01, sky_mask, horizon_band)
                sky_mask, horizon_band = sm, hb
                m = (1.0 - sm).astype(np.float32) if cls_name == "subject" else sm
        elif cls_name in {"sky", "foreground", "horizon"}:
            sm, hb = _ensure_sky(img01, sky_mask, horizon_band)
            sky_mask, horizon_band = sm, hb
            m = sm if cls_name == "sky" else ((1.0 - sm).astype(np.float32) if cls_name == "foreground" else hb)
        elif cls_name == "snow":
            m = _range_mask(guide_luma, 0.72, 1.0, 0.12)
        else:
            m = np.ones((h, w), dtype=np.float32)
    else:
        m = np.ones((h, w), dtype=np.float32)

    if spec.get("refine_guided") and kind in {"lum_range", "hsl_range", "sky", "foreground", "semantic"}:
        r_sig = max(4.0, min(h, w) * spec["guided_radius_frac"])
        m = joint_guided_filter(m, guide_luma, r_sigma=r_sig, eps=spec["guided_eps"])
    if spec.get("invert"):
        m = 1.0 - m
    return np.clip(m, 0.0, 1.0).astype(np.float32), sky_mask, horizon_band


def build_mask(
    img01: np.ndarray,
    raw_spec: Dict[str, Any],
    sky_mask: Optional[np.ndarray] = None,
    horizon_band: Optional[np.ndarray] = None,
    guide_luma: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Build a normalized [H,W] float32 mask supporting compound `submasks` (intersect/add/subtract)."""
    spec = normalize_mask_spec(raw_spec)
    g = guide_luma if guide_luma is not None else luma(img01)
    subs = spec.get("submasks")
    if subs:
        m, sky_mask, horizon_band = _eval_single_mask(img01, subs[0], g, sky_mask, horizon_band)
        comb = spec["combine"]
        for sub in subs[1:]:
            sm, sky_mask, horizon_band = _eval_single_mask(img01, sub, g, sky_mask, horizon_band)
            if comb == "intersect":
                m = m * sm
            elif comb == "add":
                m = np.clip(m + sm - m * sm, 0.0, 1.0)
            else:
                m = np.clip(m * (1.0 - sm), 0.0, 1.0)
        if spec.get("invert"):
            m = 1.0 - m
        return np.clip(m, 0.0, 1.0).astype(np.float32), sky_mask, horizon_band
    return _eval_single_mask(img01, spec, g, sky_mask, horizon_band)


# ---------------------------------------------------------------------------
# Linear-light blending & per-layer operations
# ---------------------------------------------------------------------------
def _blend_arrays(base: np.ndarray, top: np.ndarray, mode: str, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    if mode == "normal":
        mixed = top
    elif mode == "multiply":
        mixed = base * top
    elif mode == "screen":
        mixed = 1.0 - (1.0 - base) * (1.0 - top)
    elif mode == "soft_light":
        mixed = (1.0 - 2.0 * top) * (base * base) + 2.0 * top * base
    elif mode == "luminosity":
        lb = np.maximum(luma(base), 1e-4)[..., None]
        lt = luma(top)[..., None]
        # Scale base RGB by luminance ratio so highlight pulls preserve hue without gray/magenta drift.
        mixed = np.clip(base * (lt / lb), 0.0, 1.0)
    else:
        mixed = top
    return np.clip(base * (1.0 - a) + mixed * a, 0.0, 1.0).astype(np.float32)


def _subtract_skyglow_dome(img01: np.ndarray, sky_mask: np.ndarray, strength: float) -> np.ndarray:
    """Fit a 2D quadratic dome strictly on dark non-star sky pixels and subtract excess glow cleanly."""
    h, w = img01.shape[:2]
    lum = luma(img01)
    # Exclude pinpoint stars so the dome fit never subtracts star halos or faint Milky Way core structure.
    hi_freq = np.clip(lum - gaussian_blur_2d(lum, 2.2), 0.0, 1.0)
    star_mask = np.clip((hi_freq - 0.030) / 0.045, 0.0, 1.0)
    eff_sky = np.clip(sky_mask * (1.0 - star_mask), 0.0, 1.0)

    step = max(4, min(16, max(h, w) // 220))
    sm_s = eff_sky[::step, ::step]
    ok = sm_s.ravel() > 0.65
    if int(ok.sum()) < 160:
        return img01

    sy, sx = np.mgrid[0:h:step, 0:w:step]
    ys = (sy / max(1, h - 1)).ravel() - 0.5
    xs = (sx / max(1, w - 1)).ravel() - 0.5
    A = np.column_stack([np.ones_like(xs), xs, ys, xs * xs, ys * ys, xs * ys])

    sub_rgb = img01[::step, ::step]
    xs_f = (np.arange(w, dtype=np.float32) / max(1, w - 1))[None, :] - 0.5
    ys_f = (np.arange(h, dtype=np.float32) / max(1, h - 1))[:, None] - 0.5
    # Include up to the 88th percentile of non-star sky so a bright center light-pollution dome is actually modeled!
    p_stack = np.zeros_like(img01, dtype=np.float32)
    for c in range(3):
        yc = sub_rgb[..., c].ravel()[ok]
        sel = yc <= np.percentile(yc, 88)
        if int(sel.sum()) < 60:
            return img01
        coef, *_ = np.linalg.lstsq(A[ok][sel], yc[sel], rcond=None)
        plane = (
            coef[0] + coef[1] * xs_f + coef[2] * ys_f
            + coef[3] * (xs_f * xs_f) + coef[4] * (ys_f * ys_f) + coef[5] * (xs_f * ys_f)
        ).astype(np.float32)
        p_stack[..., c] = plane

    # Normalized wide-sigma convolution on non-star sky catches localized horizon domes steeper than a quadratic.
    sig = max(18.0, min(h, w) * 0.14)
    w_blur = np.maximum(gaussian_blur_2d(eff_sky, sig), 0.12)
    local_dome = np.stack([gaussian_blur_2d(img01[..., c] * eff_sky, sig) / w_blur for c in range(3)], axis=-1).astype(np.float32)
    model_bg = 0.55 * local_dome + 0.45 * p_stack

    sky_p18 = np.array([float(np.percentile(sub_rgb[..., c].ravel()[ok], 18)) for c in range(3)], dtype=np.float32)
    floor_luma = min(float(0.2126 * sky_p18[0] + 0.7152 * sky_p18[1] + 0.0722 * sky_p18[2]), 0.115)
    target_floor = np.array([floor_luma * 0.86, floor_luma * 0.96, floor_luma * 1.18], dtype=np.float32)
    bg = np.maximum(0.0, model_bg - target_floor[None, None, :]) * float(strength)
    # Never push sky pixels below a gentle dark night floor so dim nebulosity stays clean.
    return np.clip(img01 - bg * eff_sky[..., None], 0.0, 1.0).astype(np.float32)


def _apply_pointwise_layer_strip(p: np.ndarray, ops: Dict[str, Any]) -> np.ndarray:
    """Fast cache-hot stripwise execution for all pointwise linear-tone, contrast, WB, and sat ops."""
    out = p
    ev = float(ops.get("ev", 0.0))
    hi = float(ops.get("highlights", 0.0))
    sh = float(ops.get("shadows", 0.0))
    if abs(ev) > 1e-4 or abs(hi) > 1e-4 or abs(sh) > 1e-4:
        lin = srgb_to_linear(out)
        if abs(ev) > 1e-4:
            gain = float(2.0 ** ev)
            lin = lin * gain
            if gain > 1.0:
                knee = 0.72
                ex = np.maximum(lin - knee, 0.0)
                lin = np.where(lin > knee, knee + ex / (1.0 + ex * (1.5 + 1.8 * (gain - 1.0))), lin)
        if abs(hi) > 1e-4 or abs(sh) > 1e-4:
            lum_l = np.clip(luma(lin), 1e-5, 1.0)
            if hi < 0.0:
                hw = np.clip((lum_l - 0.18) / 0.82, 0.0, 1.0) ** 1.15
                lin = lin * (2.0 ** (hi * 1.65 * hw))[..., None]
            elif hi > 0.0:
                hw = np.clip((lum_l - 0.25) / 0.75, 0.0, 1.0) ** 1.2
                lin = lin * (1.0 + hi * 0.45 * hw)[..., None]
            if sh > 0.0:
                sw = np.clip((0.36 - lum_l) / 0.36, 0.0, 1.0) ** 1.3
                # Keep true blacks anchored: soft power-lift tapers to 0 at lum_l=0.
                lift_g = np.power(lum_l, -sh * 0.48 * sw)
                lin = np.clip(lin * np.clip(lift_g, 1.0, 2.8)[..., None], 0.0, 1.0)
            elif sh < 0.0:
                sw = np.clip((0.38 - lum_l) / 0.38, 0.0, 1.0) ** 1.3
                lin = lin * np.clip(1.0 + sh * 0.65 * sw, 0.35, 1.0)[..., None]
        out = linear_to_srgb(np.clip(lin, 0.0, 1.0))

    ct = float(ops.get("contrast", 0.0))
    if abs(ct) > 1e-4:
        out = np.clip(out + ct * ((out - np.sin(2.0 * math.pi * out) / (2.0 * math.pi)) - out), 0.0, 1.0)

    ts, tn = float(ops.get("temp_shift", 0.0)), float(ops.get("tint_shift", 0.0))
    if abs(ts) > 1e-4 or abs(tn) > 1e-4:
        gr = 1.0 + ts * 0.24 + tn * 0.10
        gg = 1.0 - tn * 0.22
        gb = 1.0 - ts * 0.24 + tn * 0.10
        norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb
        gains = np.array([gr / norm, gg / norm, gb / norm], dtype=np.float32)
        out = np.clip(out * gains, 0.0, 1.0)

    sat = float(ops.get("saturation", 0.0))
    if abs(sat) > 1e-4:
        lum = luma(out)[..., None]
        out = np.clip(lum + (out - lum) * (1.0 + sat), 0.0, 1.0)

    return out.astype(np.float32, copy=False)


def _apply_spatial_layer_ops(img01: np.ndarray, ops: Dict[str, Any], sky_mask: Optional[np.ndarray]) -> np.ndarray:
    """Apply only spatial ops that require neighbor pixels (skyglow dome, clarity, dehaze, chroma NR)."""
    out = img01
    copied = False

    if float(ops.get("sky_glow_clean", 0.0)) > 1e-4:
        sm = sky_mask if (sky_mask is not None and sky_mask.shape[:2] == out.shape[:2]) else _ensure_sky(out, None, None)[0]
        out = _subtract_skyglow_dome(out, sm, float(ops["sky_glow_clean"]))
        copied = True

    cl = float(ops.get("clarity", 0.0))
    if abs(cl) > 1e-4:
        lum = luma(out)
        base_l = guided_filter_base(lum, max(8.0, min(out.shape[:2]) * 0.025), eps=0.015)
        detail = lum - base_l
        mid_w = np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0)
        new_l = np.clip(lum + cl * detail * mid_w * 1.4, 0.0, 1.0)
        ratio = np.clip(new_l / np.maximum(lum, 1e-4), 0.4, 1.8)[..., None]
        out = np.clip(out * ratio, 0.0, 1.0).astype(np.float32)
        copied = True

    dh = float(ops.get("dehaze", 0.0))
    if dh > 1e-4:
        dark = gaussian_blur_2d(np.min(out, axis=-1), 12.0)
        air = max(0.35, float(np.percentile(luma(out[::8, ::8]), 98)))
        t = np.clip(1.0 - dh * 0.65 * (dark / air), 0.50, 1.0)[..., None]
        out = np.clip((out - air * (1.0 - t) * 0.50) / t, 0.0, 1.0).astype(np.float32)
        copied = True

    cdn = float(ops.get("chroma_nr", 0.0))
    if cdn > 0.2:
        r, g, b = out[..., 0], out[..., 1], out[..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        cb = gaussian_blur_2d((b - y) / 1.8556, cdn)
        cr = gaussian_blur_2d((r - y) / 1.5748, cdn)
        rn = y + 1.5748 * cr
        bn = y + 1.8556 * cb
        gn = (y - 0.2126 * rn - 0.0722 * bn) / 0.7152
        out = np.clip(np.stack([rn, gn, bn], axis=-1), 0.0, 1.0).astype(np.float32)
        copied = True

    return out if copied else out.astype(np.float32, copy=False)


def apply_layer(
    img01: np.ndarray,
    raw_layer: Dict[str, Any],
    sky_mask: Optional[np.ndarray] = None,
    horizon_band: Optional[np.ndarray] = None,
    guide_luma: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Apply one non-destructive Layer (fused stripwise blend, skipping zero-alpha rows) and return `(out, effective_mask, sky_mask, horizon_band)`."""
    layer = normalize_layer(raw_layer)
    if _layer_is_noop(layer):
        return img01.astype(np.float32, copy=False), np.zeros(img01.shape[:2], dtype=np.float32), sky_mask, horizon_band
    mask, sky_mask, horizon_band = build_mask(img01, layer["mask"], sky_mask=sky_mask, horizon_band=horizon_band, guide_luma=guide_luma)
    ops = layer["ops"]
    eff_alpha = np.clip(mask * float(layer["opacity"]), 0.0, 1.0).astype(np.float32)
    has_spatial = (
        float(ops.get("sky_glow_clean", 0.0)) > 1e-4
        or abs(float(ops.get("clarity", 0.0))) > 1e-4
        or float(ops.get("dehaze", 0.0)) > 1e-4
        or float(ops.get("chroma_nr", 0.0)) > 0.2
    )
    spatial_src = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    if has_spatial:
        h, w = img01.shape[:2]
        nz_y, nz_x = np.nonzero(eff_alpha > 1e-4)
        if nz_y.size == 0:
            return img01.astype(np.float32, copy=False), eff_alpha, sky_mask, horizon_band
        pad = max(16, int(min(h, w) * 0.04))
        y0b, y1b = max(0, int(nz_y.min()) - pad), min(h, int(nz_y.max()) + pad + 1)
        x0b, x1b = max(0, int(nz_x.min()) - pad), min(w, int(nz_x.max()) + pad + 1)
        if (y1b - y0b) * (x1b - x0b) < int(0.65 * h * w):
            bbox = (y0b, y1b, x0b, x1b)
            sub_sm = sky_mask[y0b:y1b, x0b:x1b] if (sky_mask is not None and sky_mask.shape[:2] == (h, w)) else None
            # Keep skyglow dome global so the 2D polynomial fits the whole sky, not a cropped box.
            if float(ops.get("sky_glow_clean", 0.0)) > 1e-4:
                bbox = None
                spatial_src = _apply_spatial_layer_ops(img01, ops, sky_mask=sky_mask)
            else:
                spatial_src = _apply_spatial_layer_ops(img01[y0b:y1b, x0b:x1b], ops, sky_mask=sub_sm)
        else:
            spatial_src = _apply_spatial_layer_ops(img01, ops, sky_mask=sky_mask)
    blend = layer["blend_mode"]

    def _fused_chunk(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
        a = eff_alpha[y0:y1]
        if float(a.max()) <= 1e-4:
            return p
        active = a > 1e-4
        if float(active.mean()) < 0.70:
            out_p = p.copy()
            if spatial_src is None:
                src_sel = p[active][None, ...]
            elif bbox is None:
                src_sel = spatial_src[y0:y1][active][None, ...]
            else:
                by0, by1, bx0, bx1 = bbox
                oy0, oy1 = max(y0, by0), min(y1, by1)
                if oy1 <= oy0:
                    return p
                sub_p = p[oy0 - y0 : oy1 - y0, bx0:bx1]
                sub_a = a[oy0 - y0 : oy1 - y0, bx0:bx1]
                sub_act = sub_a > 1e-4
                if not np.any(sub_act):
                    return p
                sub_top = _apply_pointwise_layer_strip(spatial_src[oy0 - by0 : oy1 - by0][sub_act][None, ...], ops)
                sub_out = sub_p.copy()
                sub_out[sub_act] = _blend_arrays(sub_p[sub_act][None, ...], sub_top, blend, sub_a[sub_act][None, ...])[0]
                out_p[oy0 - y0 : oy1 - y0, bx0:bx1] = sub_out
                return out_p
            top_sel = _apply_pointwise_layer_strip(src_sel, ops)
            out_p[active] = _blend_arrays(p[active][None, ...], top_sel, blend, a[active][None, ...])[0]
            return out_p
        if spatial_src is None:
            src_p = p
        elif bbox is None:
            src_p = spatial_src[y0:y1]
        else:
            by0, by1, bx0, bx1 = bbox
            src_p = p.copy()
            oy0, oy1 = max(y0, by0), min(y1, by1)
            if oy1 > oy0:
                src_p[oy0 - y0 : oy1 - y0, bx0:bx1] = spatial_src[oy0 - by0 : oy1 - by0]
        top_p = _apply_pointwise_layer_strip(src_p, ops)
        return _blend_arrays(p, top_p, blend, a)

    out = run_stripwise(img01, _fused_chunk)
    return out, eff_alpha, sky_mask, horizon_band


def apply_layer_stack(
    img01: np.ndarray,
    layers: List[Dict[str, Any]],
    sky_mask: Optional[np.ndarray] = None,
    horizon_band: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Execute an ordered non-destructive layer stack, returning `(out, union_mask, sky_mask, horizon_band)`."""
    cur = np.clip(img01, 0.0, 1.0).astype(np.float32)
    union = np.zeros(cur.shape[:2], dtype=np.float32)
    edge_guide = luma(cur)
    for raw in layers or []:
        if not isinstance(raw, dict):
            continue
        cur, eff_m, sky_mask, horizon_band = apply_layer(
            cur, raw, sky_mask=sky_mask, horizon_band=horizon_band, guide_luma=edge_guide
        )
        union = np.maximum(union, eff_m)
    return np.ascontiguousarray(cur, dtype=np.float32), union, sky_mask, horizon_band


# ---------------------------------------------------------------------------
# 4x4 Zone telemetry, connected-component hotspot/shadow detector & overlay
# ---------------------------------------------------------------------------
def _find_blobs(binary: np.ndarray, prefix: str, max_blobs: int, min_cells: int = 8) -> List[Dict[str, Any]]:
    gh, gw = binary.shape
    visited = np.zeros_like(binary, dtype=bool)
    blobs: List[Dict[str, Any]] = []
    for r in range(gh):
        for c in range(gw):
            if not binary[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            rmin = rmax = r
            cmin = cmax = c
            cnt = 0
            while q:
                cr, cc = q.popleft()
                cnt += 1
                if cr < rmin:
                    rmin = cr
                if cr > rmax:
                    rmax = cr
                if cc < cmin:
                    cmin = cc
                if cc > cmax:
                    cmax = cc
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and binary[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            if cnt < min_cells:
                continue
            y0, y1 = rmin / float(gh), (rmax + 1) / float(gh)
            x0, x1 = cmin / float(gw), (cmax + 1) / float(gw)
            blobs.append({
                "area_pct": round(100.0 * cnt / float(gh * gw), 2),
                "box": [round(y0, 3), round(x0, 3), round(y1, 3), round(x1, 3)],
                "cx": round(0.5 * (x0 + x1), 3),
                "cy": round(0.5 * (y0 + y1), 3),
                "rx": round(max(0.08, 0.62 * (x1 - x0)), 3),
                "ry": round(max(0.08, 0.62 * (y1 - y0)), 3),
                "_mask": (rmin, rmax + 1, cmin, cmax + 1),
            })
    blobs.sort(key=lambda b: b["area_pct"], reverse=True)
    out = []
    for i, b in enumerate(blobs[:max_blobs], 1):
        b["id"] = f"{prefix}{i}"
        out.append(b)
    return out


def analyze_spatial_zones(
    img01: np.ndarray,
    mode: str = "normal",
    sky_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fast pure-NumPy 4x4 zone analyzer + connected-component hotspot & shadow-pocket detector
    + astro skyglow dome stats + labeled overlay thumbnail for VLM inspection.
    """
    h, w = img01.shape[:2]
    max_s = 160.0
    sc = min(1.0, max_s / float(max(h, w)))
    gh, gw = max(16, int(round(h * sc))), max(16, int(round(w * sc)))
    small = np.stack([resample_2d_bilinear(img01[..., c], gh, gw) for c in range(3)], axis=-1)
    lum = luma(small)

    # 4x4 grid telemetry
    zones = []
    for r in range(4):
        for c in range(4):
            y0, y1 = (r * gh) // 4, ((r + 1) * gh) // 4
            x0, x1 = (c * gw) // 4, ((c + 1) * gw) // 4
            tile = lum[y0:y1, x0:x1]
            t_rgb = small[y0:y1, x0:x1]
            zones.append({
                "r": r, "c": c,
                "p05": round(float(np.percentile(tile, 5)), 3),
                "p50": round(float(np.percentile(tile, 50)), 3),
                "p98": round(float(np.percentile(tile, 98)), 3),
                "clip_pct": round(float((t_rgb.max(axis=-1) >= 0.985).mean() * 100.0), 2),
                "sh_pct": round(float((tile <= 0.08).mean() * 100.0), 1),
            })

    # Localized hotspot blobs (bright patches sitting far above median or near clipping)
    is_astro = mode in {"nightscape", "deep_sky"}
    med_all = float(np.median(lum))
    hi_thr = 0.80 if not is_astro else 0.72
    if not is_astro and med_all < 0.48:
        hi_thr = max(0.70, med_all + 0.30)
    hot_bin = (lum >= hi_thr) | (small.max(axis=-1) >= 0.95)
    hotspots = _find_blobs(hot_bin, "h", max_blobs=4, min_cells=max(10, int(gh * gw * 0.008)))
    for b in hotspots:
        r0, r1, c0, c1 = b.pop("_mask")
        patch = small[r0:r1, c0:c1]
        pl = lum[r0:r1, c0:c1]
        b["p98"] = round(float(np.percentile(pl, 98)), 3)
        b["clip_pct"] = round(float((patch.max(axis=-1) >= 0.985).mean() * 100.0), 2)
        b["mean_rgb"] = [round(float(v), 3) for v in patch.mean(axis=(0, 1))]

    # Deep shadow pockets (only meaningful when surrounding frame has bright areas)
    shadow_pockets: List[Dict[str, Any]] = []
    if not is_astro and float(np.percentile(lum, 90)) > 0.45:
        sh_bin = lum <= 0.14
        shadow_pockets = _find_blobs(sh_bin, "s", max_blobs=3, min_cells=max(20, int(gh * gw * 0.025)))
        for b in shadow_pockets:
            r0, r1, c0, c1 = b.pop("_mask")
            pl = lum[r0:r1, c0:c1]
            b["p05"] = round(float(np.percentile(pl, 5)), 3)
            b["p50"] = round(float(np.percentile(pl, 50)), 3)

    # Astro skyglow dome check (center sky vs upper corners)
    sky_glow: Dict[str, Any] = {"present": False, "center_minus_edge": 0.0}
    if is_astro:
        sm_s = resample_2d_bilinear(sky_mask, gh, gw) if (sky_mask is not None and sky_mask.shape[:2] == (h, w)) else np.ones((gh, gw), dtype=np.float32)
        cy0, cy1, cx0, cx1 = int(gh * 0.25), int(gh * 0.65), int(gw * 0.28), int(gw * 0.72)
        ctr_m = sm_s[cy0:cy1, cx0:cx1] > 0.6
        if int(ctr_m.sum()) > 40:
            ctr_rgb = small[cy0:cy1, cx0:cx1][ctr_m].mean(axis=0)
            tl = small[: max(4, gh // 4), : max(4, gw // 4)][sm_s[: max(4, gh // 4), : max(4, gw // 4)] > 0.5]
            tr = small[: max(4, gh // 4), -max(4, gw // 4) :][sm_s[: max(4, gh // 4), -max(4, gw // 4) :] > 0.5]
            edges = [x for x in (tl, tr) if x.size > 12]
            if edges:
                edge_rgb = np.concatenate(edges, axis=0).mean(axis=0)
                diff = float(luma(ctr_rgb) - luma(edge_rgb))
                cast_rg = float(ctr_rgb[0] / max(1e-4, ctr_rgb[1]))
                cast_bg = float(ctr_rgb[2] / max(1e-4, ctr_rgb[1]))
                sky_glow = {
                    "present": bool(diff > 0.025 or cast_rg > 1.08 or cast_bg > 1.38),
                    "center_minus_edge": round(diff, 3),
                    "center_rgb": [round(float(v), 3) for v in ctr_rgb],
                    "edge_rgb": [round(float(v), 3) for v in edge_rgb],
                    "cast_rg": round(cast_rg, 3),
                    "cast_bg": round(cast_bg, 3),
                }

    # Draw labeled overlay thumbnail (h* amber-red, s* cyan) for visual inspection
    ov = Image.fromarray(np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8))
    ov.thumbnail((720, 720), Image.Resampling.LANCZOS)
    ow, oh = ov.size
    dr = ImageDraw.Draw(ov)
    for b in hotspots:
        y0, x0, y1, x1 = b["box"]
        px0, py0, px1, py1 = int(x0 * ow), int(y0 * oh), int(x1 * ow), int(y1 * oh)
        dr.rectangle([px0, py0, px1, py1], outline=(255, 85, 65), width=2)
        dr.text((px0 + 4, max(2, py0 + 2)), f"{b['id']} p98={b['p98']:.2f}", fill=(255, 220, 120))
    for b in shadow_pockets:
        y0, x0, y1, x1 = b["box"]
        px0, py0, px1, py1 = int(x0 * ow), int(y0 * oh), int(x1 * ow), int(y1 * oh)
        dr.rectangle([px0, py0, px1, py1], outline=(70, 225, 255), width=2)
        dr.text((px0 + 4, max(2, py0 + 2)), f"{b['id']} p50={b['p50']:.2f}", fill=(160, 245, 255))

    return {
        "zones": zones,
        "hotspots": hotspots,
        "shadow_pockets": shadow_pockets,
        "sky_glow": sky_glow,
        "overlay": np.asarray(ov, dtype=np.float32) / 255.0,
        "bright_zones_count": sum(1 for z in zones if z["p98"] >= 0.85 or z["clip_pct"] >= 0.5),
    }


def build_auto_layers(
    analysis: Dict[str, Any],
    mode: str,
    diag: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Build targeted non-destructive layers from objective zone/hotspot measurements plus any
    validated custom `layers` requested by the vision model.
    """
    is_astro = mode in {"nightscape", "deep_sky"}
    layers: List[Dict[str, Any]] = []

    # 1. Include validated VLM-proposed layers first (boundary-checked)
    for idx, raw_l in enumerate((diag or {}).get("layers") or []):
        if isinstance(raw_l, dict):
            layers.append(normalize_layer(raw_l, default_name=f"vlm_layer_{idx+1}"))

    existing_names = {l["name"] for l in layers}

    # 2. Objective localized highlight recovery for genuinely near-blown blobs (luminosity blend keeps hues!).
    # Uses wide, softly feathered masks intersected with lum_lo=0.84 so flat blue sky never gets an oval ring!
    if not is_astro:
        has_wide_hl_layer = False
        for b in analysis.get("hotspots") or []:
            if b["p98"] < 0.88 and b["clip_pct"] < 0.50:
                continue
            lname = f"hotspot_recover_{b['id']}"
            if lname in existing_names:
                continue
            sev = float(np.clip((b["p98"] - 0.84) * 2.2 + b["clip_pct"] * 0.08, 0.15, 0.75))
            # Wide highlight regions use a pure edge-refined luminance mask (zero hard oval seam across sky).
            if float(b.get("area_pct", 0.0)) >= 3.0:
                has_wide_hl_layer = True
                h_mask: Dict[str, Any] = {"kind": "lum_range", "lum_lo": 0.84, "lum_hi": 1.0, "feather": 0.14, "refine_guided": True}
            else:
                h_mask = {
                    "combine": "intersect",
                    "submasks": [
                        {"kind": "radial", "cx": b["cx"], "cy": b["cy"], "rx": max(0.24, b["rx"] * 1.55), "ry": max(0.24, b["ry"] * 1.55), "feather": 0.92},
                        {"kind": "lum_range", "lum_lo": 0.84, "lum_hi": 1.0, "feather": 0.14, "refine_guided": True},
                    ],
                }
            layers.append(normalize_layer({
                "name": lname,
                "mask": h_mask,
                "ops": {
                    "ev": 0.0,
                    "highlights": round(-0.18 - 0.30 * sev, 3),
                    "clarity": round(0.06 * sev, 3),
                },
                "blend_mode": "luminosity",
                "opacity": 0.85,
            }))

        # Wide highlight rolloff safety net only when no full-frame lum_range hotspot layer already covers highlights.
        if (not has_wide_hl_layer) and int(analysis.get("bright_zones_count", 0)) >= 3 and "global_hl_rolloff" not in existing_names:
            layers.append(normalize_layer({
                "name": "global_hl_rolloff",
                "mask": {"kind": "lum_range", "lum_lo": 0.86, "lum_hi": 1.0, "feather": 0.12, "refine_guided": True},
                "ops": {"highlights": -0.24, "ev": 0.0},
                "blend_mode": "luminosity",
                "opacity": 0.72,
            }))

        # 3. Graduated sky ND only when top row is measurably brighter than bottom row
        zones = analysis.get("zones") or []
        if len(zones) == 16:
            top_p50 = float(np.mean([z["p50"] for z in zones[:4]]))
            bot_p50 = float(np.mean([z["p50"] for z in zones[12:]]))
            top_p98 = float(np.max([z["p98"] for z in zones[:4]]))
            if top_p50 - bot_p50 > 0.10 and top_p98 >= 0.72 and "sky_grad_nd" not in existing_names:
                layers.append(normalize_layer({
                    "name": "sky_grad_nd",
                    "mask": {
                        "combine": "intersect",
                        "submasks": [
                            {"kind": "sky", "refine_guided": True},
                            {"kind": "linear_grad", "x0": 0.5, "y0": 0.0, "x1": 0.5, "y1": 0.58},
                        ],
                    },
                    "ops": {"ev": -0.24, "highlights": -0.20, "dehaze": 0.08, "saturation": 0.08},
                    "blend_mode": "luminosity",
                    "opacity": 0.72,
                }))

        # 4. Localized shadow pocket lift (anchored so true blacks stay rich)
        for b in analysis.get("shadow_pockets") or []:
            if b["p50"] >= 0.13:
                continue
            lname = f"shadow_lift_{b['id']}"
            if lname in existing_names:
                continue
            lift = float(np.clip((0.15 - b["p50"]) * 3.5, 0.18, 0.55))
            layers.append(normalize_layer({
                "name": lname,
                "mask": {
                    "combine": "intersect",
                    "submasks": [
                        {"kind": "radial", "cx": b["cx"], "cy": b["cy"], "rx": b["rx"], "ry": b["ry"], "feather": 0.50},
                        {"kind": "lum_range", "lum_lo": 0.0, "lum_hi": 0.42, "feather": 0.16, "refine_guided": True},
                    ],
                },
                "ops": {"shadows": round(lift, 3), "clarity": 0.05},
                "blend_mode": "normal",
                "opacity": 0.75,
            }))
    else:
        # Astro: localized 2D skyglow dome neutralizer masked strictly to non-star sky.
        glow = analysis.get("sky_glow") or {}
        if glow.get("present") and "astro_skyglow_dome" not in existing_names:
            tint_fix = 0.0
            if float(glow.get("cast_rg", 1.0)) > 1.08 and float(glow.get("cast_bg", 1.0)) > 1.25:
                tint_fix = -0.10  # slight magenta-to-neutral nudge inside sky only
            layers.append(normalize_layer({
                "name": "astro_skyglow_dome",
                "mask": {"kind": "sky", "refine_guided": True},
                "ops": {"sky_glow_clean": 0.65, "tint_shift": tint_fix, "chroma_nr": 0.0},
                "blend_mode": "normal",
                "opacity": 0.88,
            }))

    return layers


def tighten_layers(layers: List[Dict[str, Any]], action: str) -> List[Dict[str, Any]]:
    """Apply QA correction verdict cleanly onto existing non-destructive layers (synthesizing one if missing)."""
    act = str(action or "").upper()
    out = [normalize_layer(l) for l in layers]
    matched_hl = matched_sh = False
    for l in out:
        if act == "TIGHTEN_MASK":
            l["opacity"] = round(max(0.25, l["opacity"] * 0.72), 3)
            m = l["mask"]
            subs = m.get("submasks") or [m]
            for s in subs:
                if s.get("kind") == "lum_range":
                    if s.get("lum_hi", 1.0) >= 0.95:
                        s["lum_lo"] = round(min(0.92, s.get("lum_lo", 0.70) + 0.08), 3)
                    else:
                        s["lum_hi"] = round(max(0.18, s.get("lum_hi", 0.42) - 0.06), 3)
        elif act == "STRONGER_HL" and ("hl" in l["name"] or "hotspot" in l["name"] or "sky_grad" in l["name"]):
            l["ops"]["ev"] = round(max(-1.4, l["ops"]["ev"] - 0.25), 3)
            l["ops"]["highlights"] = round(max(-1.0, l["ops"]["highlights"] - 0.25), 3)
            l["opacity"] = round(min(1.0, l["opacity"] + 0.12), 3)
            matched_hl = True
        elif act == "STRONGER_SH" and "shadow" in l["name"]:
            l["ops"]["shadows"] = round(min(1.0, l["ops"]["shadows"] + 0.22), 3)
            l["opacity"] = round(min(1.0, l["opacity"] + 0.12), 3)
            matched_sh = True
    if act == "STRONGER_HL" and not matched_hl:
        out.append(normalize_layer({
            "name": "qa_hl_recover",
            "mask": {"kind": "lum_range", "lum_lo": 0.82, "lum_hi": 1.0, "feather": 0.14, "refine_guided": True},
            "ops": {"highlights": -0.35, "ev": 0.0},
            "blend_mode": "luminosity",
            "opacity": 0.85,
        }))
    elif act == "STRONGER_SH" and not matched_sh:
        out.append(normalize_layer({
            "name": "qa_shadow_lift",
            "mask": {"kind": "lum_range", "lum_lo": 0.0, "lum_hi": 0.40, "feather": 0.16, "refine_guided": True},
            "ops": {"shadows": 0.35},
            "blend_mode": "normal",
            "opacity": 0.80,
        }))
    return out


# ---------------------------------------------------------------------------
# Visual QA strip: BEFORE | MASK_OVERLAY | AFTER
# ---------------------------------------------------------------------------
def make_layer_qa_strip(
    before01: np.ndarray,
    after01: np.ndarray,
    mask01: np.ndarray,
    label: str = "MASK",
) -> np.ndarray:
    """Render a 3-panel `BEFORE | MASK OVERLAY | AFTER` contact strip for VLM/human verification."""
    def _thumb(arr: np.ndarray, max_s: int = 400) -> Image.Image:
        im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
        im.thumbnail((max_s, max_s), Image.Resampling.LANCZOS)
        return im

    b_im = _thumb(before01)
    a_im = _thumb(after01)
    m_small = np.asarray(_thumb(np.clip(mask01, 0.0, 1.0)), dtype=np.float32) / 255.0
    b_arr = np.asarray(b_im, dtype=np.float32) / 255.0
    tint = np.array([1.0, 0.15, 0.65], dtype=np.float32)
    ov_arr = np.clip(b_arr * (1.0 - 0.62 * m_small[..., None]) + tint * (0.62 * m_small[..., None]), 0.0, 1.0)
    m_im = Image.fromarray(np.clip(ov_arr * 255.0 + 0.5, 0, 255).astype(np.uint8))

    w, h = b_im.size
    cv = Image.new("RGB", (w * 3 + 12, h + 26), (18, 20, 24))
    dr = ImageDraw.Draw(cv)
    dr.text((6, 5), "BEFORE", fill=(230, 200, 180))
    dr.text((w + 10, 5), f"{label} (magenta = active)", fill=(255, 160, 220))
    dr.text((w * 2 + 14, 5), "AFTER", fill=(190, 245, 200))
    cv.paste(b_im, (0, 24))
    cv.paste(m_im, (w + 6, 24))
    cv.paste(a_im, (w * 2 + 12, 24))
    return np.asarray(cv, dtype=np.float32) / 255.0


def neutralize_astro_shadow_cast(img01: np.ndarray) -> Tuple[np.ndarray, bool, Dict[str, float]]:
    """
    Neutralize severe purple-magenta shadow black-floor bias seen on low-SNR single-frame nightscapes
    (e.g., R/G > 1.28 and B/G > 1.38 in dark shadow pixels) BEFORE vibrance/color grades amplify it.
    Smoothly tapers to zero by luminance 0.22 so Milky Way colors, stars, and warm tents stay intact.
    """
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32, copy=False)
    lum = luma(arr)
    sub = arr[::4, ::4]
    slum = lum[::4, ::4]
    sh_sel = (slum >= 0.008) & (slum <= 0.10)
    if int(sh_sel.sum()) < 80:
        return arr, False, {}
    sh_rgb = sub[sh_sel]
    med_r, med_g, med_b = [float(np.median(sh_rgb[:, c])) for c in range(3)]
    if med_g < 0.005:
        return arr, False, {}
    rg, bg = med_r / med_g, med_b / med_g
    if not (rg > 1.32 and bg > 1.55):
        return arr, False, {"rg": round(rg, 3), "bg": round(bg, 3)}

    # Keep natural cool charcoal-slate hue while suppressing extreme neon magenta/purple floor drift.
    tgt = np.array([med_g * 0.96, med_g, med_g * 1.06], dtype=np.float32)
    excess = np.maximum(np.array([med_r, med_g, med_b], dtype=np.float32) - tgt, 0.0)
    excess[1] = 0.0
    strength = float(np.clip((rg - 1.10) * 1.45 + (bg - 1.25) * 0.35, 0.55, 0.95))

    def _fix_strip(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
        pl = lum[y0:y1]
        if float(pl.min()) >= 0.22:
            return p
        w = (1.0 - _smoothstep((pl - 0.04) / 0.18)) * strength
        # Anchor subtraction to pixel luminance so near-black shadows never dip negative or shift brightness abruptly.
        corr = np.maximum(0.0, p - excess[None, None, :] * w[..., None])
        cl = np.maximum(luma(corr), 1e-5)
        scale = np.clip((pl / cl), 0.75, 1.30)
        return np.clip(corr * (1.0 + (scale - 1.0) * 0.45)[..., None], 0.0, 1.0).astype(np.float32)

    out = run_stripwise(arr, _fix_strip)
    return out, True, {"rg_before": round(rg, 3), "bg_before": round(bg, 3), "strength": round(strength, 3)}


def remove_sky_trails(
    img01: np.ndarray,
    sky_mask: Optional[np.ndarray],
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Detect and heal straight satellite/airplane light trails strictly inside `sky_mask`
    using connected-component covariance elongation and perpendicular residual linearity
    so pinpoint stars and curvy Milky Way dust lanes are never altered.
    """
    h, w = img01.shape[:2]
    empty_m = np.zeros((h, w), dtype=np.float32)
    if sky_mask is None or min(h, w) < 96:
        return img01.astype(np.float32, copy=False), 0, empty_m

    max_work = 1280.0
    sc = min(1.0, max_work / float(max(h, w)))
    wh, ww = max(64, int(round(h * sc))), max(64, int(round(w * sc)))
    lum_full = luma(img01)
    lum_w = resample_2d_bilinear(lum_full, wh, ww) if (wh, ww) != (h, w) else lum_full
    sm_w = resample_2d_bilinear(sky_mask, wh, ww) if sky_mask.shape[:2] != (wh, ww) else sky_mask
    sky_ok = sm_w > 0.65
    if int(sky_ok.sum()) < 400:
        return img01.astype(np.float32, copy=False), 0, empty_m

    # Local high-pass isolates bright narrow streaks & pinpoint stars from smooth Milky Way clouds.
    hp = lum_w - gaussian_blur_2d(lum_w, 2.2)
    hp_sky = hp[sky_ok]
    med = float(np.median(hp_sky))
    mad = float(np.median(np.abs(hp_sky - med))) * 1.4826
    thr = max(0.065, med + 5.5 * mad)
    cand = (hp > thr) & sky_ok

    ys_all, xs_all = np.nonzero(cand)
    if ys_all.size < 25 or ys_all.size > int(wh * ww * 0.08):
        return img01.astype(np.float32, copy=False), 0, empty_m

    # BFS 8-connected components strictly on sparse candidate pixels (fast even on 1280px sky).
    visited = np.zeros((wh, ww), dtype=bool)
    trail_w = np.zeros((wh, ww), dtype=np.float32)
    diag = math.hypot(wh, ww)
    min_len = max(36.0, diag * 0.045)
    trail_count = 0

    for sy, sx in zip(ys_all.tolist(), xs_all.tolist(), strict=True):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        pts: List[Tuple[int, int]] = []
        while q:
            cy, cx = q.popleft()
            pts.append((cy, cx))
            if len(pts) > 12000:
                break
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= wh:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < ww and cand[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if len(pts) < 28 or len(pts) > 12000:
            continue
        arr_p = np.asarray(pts, dtype=np.float32)
        mean_p = arr_p.mean(axis=0)
        d = arr_p - mean_p
        cov = (d.T @ d) / float(len(pts))
        eigvals, eigvecs = np.linalg.eigh(cov)
        l_min, l_max = float(max(0.0, eigvals[0])), float(max(0.0, eigvals[1]))
        ratio = math.sqrt(l_max / max(0.25, l_min))
        v_maj = eigvecs[:, 1]
        v_min = eigvecs[:, 0]
        proj_maj = d @ v_maj
        proj_min = d @ v_min
        major_len = float(proj_maj.max() - proj_maj.min())
        perp_rms = float(np.sqrt(np.mean(proj_min * proj_min)))
        if major_len >= min_len and ratio >= 6.5 and perp_rms <= 2.4:
            trail_count += 1
            trail_w[arr_p[:, 0].astype(np.int32), arr_p[:, 1].astype(np.int32)] = 1.0

    if trail_count == 0:
        return img01.astype(np.float32, copy=False), 0, empty_m

    # Binary 5x5 dilation ensures thin 1-2px streak cores hit alpha=1.0 (full removal) with soft feathered edges.
    pad_t = np.pad(trail_w, 2, mode="constant")
    core = np.zeros_like(trail_w, dtype=np.float32)
    for dy in range(5):
        for dx in range(5):
            core = np.maximum(core, pad_t[dy : dy + wh, dx : dx + ww])
    dil_w = np.maximum(core, np.clip(gaussian_blur_2d(core, 1.4) * 1.25, 0.0, 1.0))
    mask_full = resample_2d_bilinear(dil_w, h, w) if (wh, ww) != (h, w) else dil_w
    mask_full = np.clip(mask_full * sky_mask, 0.0, 1.0).astype(np.float32)
    nz_y, nz_x = np.nonzero(mask_full > 1e-3)
    if nz_y.size == 0:
        return img01.astype(np.float32, copy=False), 0, empty_m
    sig = max(2.5, min(14.0, min(h, w) * 0.0028))
    pad = max(8, int(math.ceil(3.0 * sig)))
    y0, y1 = max(0, int(nz_y.min()) - pad), min(h, int(nz_y.max()) + pad + 1)
    x0, x1 = max(0, int(nz_x.min()) - pad), min(w, int(nz_x.max()) + pad + 1)
    out = img01.astype(np.float32, copy=True)
    sub_img = out[y0:y1, x0:x1]
    sub_m = mask_full[y0:y1, x0:x1]
    valid = np.clip(1.0 - sub_m, 0.0, 1.0)
    w_blur = np.maximum(gaussian_blur_2d(valid, sig), 1e-3)
    inpaint = np.stack([gaussian_blur_2d(sub_img[..., c] * valid, sig) / w_blur for c in range(3)], axis=-1)
    out[y0:y1, x0:x1] = np.clip(sub_img * (1.0 - sub_m[..., None]) + inpaint * sub_m[..., None], 0.0, 1.0).astype(np.float32)
    return out, trail_count, mask_full
