"""Non-destructive spatial masks, HSL selective color, filmic color grading, spot healing, crop, and style match."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .color_lab import (
    apply_bleach_bypass,
    apply_calibrate_primaries,
    apply_clarity_structure,
    apply_color_wheels,
    apply_creative_look,
    apply_cross_process,
    apply_film_chroma,
    apply_monochrome_bw,
    apply_night_sky_stretch,
    apply_tone_curve,
    apply_wb_adjust,
    load_cube_lut,
)
from .image_io import (
    build_sky_mask,
    gaussian_blur_2d,
    guided_filter_base,
    hsl_to_rgb,
    luma,
    read_image_master,
    rgb_to_hsl,
    run_stripwise,
    screen_blend,
)
from .layers import apply_layer, apply_layer_stack

HSL_BANDS = {
    "reds": (0.0, 0.08),
    "oranges": (0.08, 0.07),
    "yellows": (0.16, 0.08),
    "greens": (0.33, 0.14),
    "cyans": (0.50, 0.09),
    "blues": (0.62, 0.12),
    "purples": (0.76, 0.09),
    "magentas": (0.87, 0.10),
}

SPLIT_PALETTES = {
    "cool_shadow_warm_hi": ((-0.08, 0.00, 0.14), (0.14, 0.05, -0.09)),
    "warm_shadow_cool_hi": ((0.12, 0.04, -0.08), (-0.07, 0.01, 0.12)),
    "teal_orange": ((-0.12, 0.03, 0.12), (0.16, 0.05, -0.10)),
    "blue_hour": ((-0.10, -0.01, 0.16), (0.10, 0.04, -0.06)),
    "neutral_fade": ((0.03, 0.02, 0.04), (0.04, 0.02, -0.02)),
}


def _compute_region_mask(
    img01: np.ndarray,
    op: Dict[str, Any],
    sky_mask: Optional[np.ndarray],
    horizon_band: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Compute a smooth [0,1] spatial mask for local_adjust."""
    h, w = img01.shape[:2]
    region = str(op.get("region", "shadows")).strip().lower()

    if region in {"sky", "foreground", "horizon"}:
        if sky_mask is None or sky_mask.shape[:2] != (h, w):
            sky_mask, _, horizon_band = build_sky_mask(img01, is_linear=False, force=True)
        if sky_mask is None:
            # Fallback to soft top-half sky gradient if no clear horizon detected
            yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            sky_mask = np.broadcast_to(np.clip(1.0 - (yy - 0.35) / 0.35, 0.0, 1.0), (h, w)).copy()
            horizon_band = np.broadcast_to(np.exp(-0.5 * ((yy - 0.5) / 0.12) ** 2), (h, w)).copy()
        if region == "sky":
            return sky_mask, sky_mask, horizon_band
        if region == "foreground":
            return (1.0 - sky_mask).astype(np.float32), sky_mask, horizon_band
        hb = horizon_band if horizon_band is not None else np.zeros((h, w), dtype=np.float32)
        return hb, sky_mask, horizon_band

    if region == "shadows":
        lum = gaussian_blur_2d(luma(img01), max(2.0, min(h, w) * 0.01))
        return np.clip((0.50 - lum) / 0.45, 0.0, 1.0) ** 1.4, sky_mask, horizon_band

    if region == "highlights":
        lum = gaussian_blur_2d(luma(img01), max(2.0, min(h, w) * 0.01))
        return np.clip((lum - 0.50) / 0.45, 0.0, 1.0) ** 1.4, sky_mask, horizon_band

    if region == "radial":
        cx = float(np.clip(op.get("cx", 0.5), 0.0, 1.0))
        cy = float(np.clip(op.get("cy", 0.5), 0.0, 1.0))
        rx = max(0.05, float(np.clip(op.get("rx", 0.35), 0.05, 1.5)))
        ry = max(0.05, float(np.clip(op.get("ry", 0.35), 0.05, 1.5)))
        feather = max(0.05, float(np.clip(op.get("feather", 0.35), 0.05, 1.0)))
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        inner = max(0.0, 1.0 - feather)
        m = 1.0 - np.clip((dist - inner) / max(1e-4, 1.0 - inner), 0.0, 1.0)
        m = 0.5 - 0.5 * np.cos(m * math.pi)
        if op.get("invert"):
            m = 1.0 - m
        return m.astype(np.float32), sky_mask, horizon_band

    if region == "linear_grad":
        x0 = float(op.get("x0", 0.5))
        y0 = float(op.get("y0", 0.0))
        x1 = float(op.get("x1", 0.5))
        y1 = float(op.get("y1", 0.6))
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        dx, dy = x1 - x0, y1 - y0
        denom = max(1e-4, dx * dx + dy * dy)
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / denom, 0.0, 1.0)
        m = 0.5 + 0.5 * np.cos(t * math.pi)  # 1.0 at (x0,y0) -> 0.0 at (x1,y1)
        return m.astype(np.float32), sky_mask, horizon_band

    raise ValueError(f"Unknown local_adjust region '{region}'")


def _apply_local_adjust(
    img01: np.ndarray,
    op: Dict[str, Any],
    sky_mask: Optional[np.ndarray],
    horizon_band: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    mask, sky_mask, horizon_band = _compute_region_mask(img01, op, sky_mask, horizon_band)
    adjusted = img01.copy()

    ev = float(np.clip(op.get("ev", 0.0), -1.5, 1.5))
    if abs(ev) > 1e-4:
        gain = 2.0 ** ev
        x = adjusted * gain
        adjusted = np.where(x <= 0.82, x, 0.82 + 0.18 * np.tanh((x - 0.82) / 0.18))

    sh = float(np.clip(op.get("shadows", 0.0), -0.4, 0.6))
    hi = float(np.clip(op.get("highlights", 0.0), -0.6, 0.4))
    if abs(sh) > 1e-4 or abs(hi) > 1e-4:
        lum = np.clip(luma(adjusted), 1e-4, 1.0)
        # Anchored ratio-preserving shadow/highlight curve (keeps true blacks 0->0 so shadows never go milky)
        sh_w = np.clip((0.55 - lum) / 0.55, 0.0, 1.0) ** 1.5
        hi_w = np.clip((lum - 0.45) / 0.55, 0.0, 1.0) ** 1.5
        sh_gain = np.power(lum, -sh * 0.45 * sh_w) if sh >= 0 else (1.0 + sh * 0.5 * sh_w)
        hi_gain = np.where(hi < 0, 1.0 + hi * 0.55 * hi_w, 1.0 + hi * 0.35 * hi_w)
        total_gain = np.clip(sh_gain * hi_gain, 0.45, 2.2)[..., None]
        adjusted = np.clip(adjusted * total_gain, 0.0, 1.0)

    ct = float(np.clip(op.get("contrast", 0.0), -0.4, 0.6))
    if abs(ct) > 1e-4:
        s_curve = adjusted - np.sin(2.0 * math.pi * adjusted) / (2.0 * math.pi)
        adjusted = np.clip(adjusted + ct * (s_curve - adjusted), 0.0, 1.0)

    temp_s = float(np.clip(op.get("temp_shift", 0.0), -0.35, 0.35))
    tint_s = float(np.clip(op.get("tint_shift", 0.0), -0.35, 0.35))
    if abs(temp_s) > 1e-4 or abs(tint_s) > 1e-4:
        adjusted[..., 0] = np.clip(adjusted[..., 0] * (1.0 + temp_s), 0.0, 1.0)
        adjusted[..., 1] = np.clip(adjusted[..., 1] * (1.0 - tint_s), 0.0, 1.0)
        adjusted[..., 2] = np.clip(adjusted[..., 2] * (1.0 - temp_s), 0.0, 1.0)

    sat_s = float(np.clip(op.get("saturation", 0.0), -0.6, 0.6))
    if abs(sat_s) > 1e-4:
        lum = luma(adjusted)[..., None]
        adjusted = np.clip(lum + (adjusted - lum) * (1.0 + sat_s), 0.0, 1.0)

    dh = float(np.clip(op.get("dehaze", 0.0), 0.0, 0.45))
    if dh > 1e-4:
        dark = gaussian_blur_2d(np.min(adjusted, axis=-1), 12.0)
        air = max(0.35, float(np.percentile(luma(adjusted), 98)))
        t = np.clip(1.0 - dh * 0.65 * (dark / air), 0.50, 1.0)
        adjusted = np.clip((adjusted - air * (1.0 - t[..., None]) * 0.50) / t[..., None], 0.0, 1.0)

    cdn = float(np.clip(op.get("chroma_denoise", 0.0), 0.0, 4.0))
    if cdn > 0.2:
        r, g, b = adjusted[..., 0], adjusted[..., 1], adjusted[..., 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = gaussian_blur_2d(-0.168736 * r - 0.331264 * g + 0.5 * b, cdn)
        cr = gaussian_blur_2d(0.5 * r - 0.418688 * g - 0.081312 * b, cdn)
        adjusted = np.clip(
            np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1),
            0.0,
            1.0,
        )

    m3 = np.clip(mask, 0.0, 1.0)[..., None]
    out = np.clip(img01 * (1.0 - m3) + adjusted * m3, 0.0, 1.0).astype(np.float32)
    return out, sky_mask, horizon_band


def _apply_hsl_color(img01: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    band = str(op.get("band", "blues")).strip().lower()
    if band not in HSL_BANDS:
        band = next((k for k in HSL_BANDS if k[:3] in band), "blues")
    center, width = HSL_BANDS[band]
    hue_shift = float(np.clip(op.get("hue_shift", 0.0), -30.0, 30.0)) / 360.0
    sat_delta = float(np.clip(op.get("sat_delta", 0.0), -0.5, 0.5))
    lum_delta = float(np.clip(op.get("lum_delta", 0.0), -0.4, 0.4))

    h, s, l = rgb_to_hsl(img01)
    d = np.abs((h - center + 0.5) % 1.0 - 0.5)
    hw = np.where(d < width, np.cos((d / width) * (math.pi / 2.0)) ** 2, 0.0).astype(np.float32)
    w = hw * np.clip((s - 0.04) / 0.14, 0.0, 1.0)

    h_out = (h + hue_shift * w) % 1.0
    s_out = np.clip(s + sat_delta * w * (1.0 - 0.35 * s), 0.0, 1.0)
    l_out = np.clip(l + lum_delta * w * (0.28 * (1.0 - np.abs(2.0 * l - 1.0)) + 0.12), 0.0, 1.0)
    return hsl_to_rgb(h_out, s_out, l_out)


def _apply_color_grade(img01: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    out = np.clip(img01, 0.0, 1.0).astype(np.float32)
    palette = str(op.get("palette", "")).strip().lower()
    st = float(np.clip(op.get("split_strength", 0.0), 0.0, 0.20))
    if st > 1e-4 and palette:
        sh_rgb, hi_rgb = SPLIT_PALETTES.get(palette, SPLIT_PALETTES["cool_shadow_warm_hi"])
        bal = float(np.clip(op.get("balance", 0.0), -0.35, 0.35))
        pivot = 0.5 + bal * 0.4
        lum = luma(out)
        # Protect bright white snow/clouds/stars from flat additive cellophane tint!
        white_guard = np.clip((0.88 - lum) / 0.28, 0.08, 1.0)
        sh_w = (np.clip((pivot - lum) / max(0.15, pivot), 0.0, 1.0) ** 1.45)[..., None]
        hi_w = (np.clip((lum - pivot) / max(0.15, 1.0 - pivot), 0.0, 1.0) ** 1.4 * white_guard)[..., None]
        tint = sh_w * np.array(sh_rgb, dtype=np.float32) + hi_w * np.array(hi_rgb, dtype=np.float32)
        gain = np.clip(1.0 + tint * st * 2.2, 0.80, 1.24)
        out = np.clip(out * gain, 0.0, 1.0)

    toe = float(np.clip(op.get("filmic_toe", 0.0), -0.06, 0.08))
    if abs(toe) > 1e-4:
        if toe >= 0.0:
            out = toe + out * (1.0 - toe)
        else:
            bp = abs(toe) * 0.6
            out = np.clip((out - bp) / max(1e-5, 1.0 - bp), 0.0, 1.0)

    orton = float(np.clip(op.get("orton_glow", 0.0), 0.0, 0.28))
    if orton > 1e-4:
        rad = float(np.clip(op.get("orton_radius", 14.0), 4.0, 32.0))
        blurred = gaussian_blur_2d(out, rad)
        glow = np.clip((blurred ** 0.85) * 1.08, 0.0, 1.0)
        hl_mask = (np.clip((luma(out) - 0.36) / 0.52, 0.0, 1.0) ** 1.5)[..., None]
        scr = screen_blend(out, glow * 0.72)
        out = np.clip(out * (1.0 - orton * hl_mask) + scr * (orton * hl_mask), 0.0, 1.0)

    grain = float(np.clip(op.get("grain", 0.0), 0.0, 0.02))
    if grain > 1e-4:
        rng = np.random.default_rng(42)
        lum = luma(out)
        raw_n = rng.normal(0.0, 1.0, size=lum.shape).astype(np.float32)
        soft_n = gaussian_blur_2d(raw_n, 0.72)
        std_n = float(np.std(soft_n))
        if std_n > 1e-6:
            soft_n = soft_n * (grain / std_n)
        mid_mask = np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0) ** 1.35
        out = np.clip(out + (soft_n * mid_mask)[..., None], 0.0, 1.0)

    vig = float(np.clip(op.get("vignette", 0.0), -0.50, 0.25))
    if abs(vig) > 1e-4:
        h, w = out.shape[:2]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r = np.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)
        falloff = np.clip((r - 0.30) / 0.70, 0.0, 1.0) ** 2.0
        gain = np.clip(1.0 + vig * falloff, 0.45, 1.25)[..., None]
        out = np.clip(out * gain, 0.0, 1.0)

    return out.astype(np.float32)


def _apply_heal_spot(img01: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    """Seamless radial boundary-interpolated spot/blemish/hot-pixel heal."""
    h, w = img01.shape[:2]
    cx = float(np.clip(op.get("x", 0.5), 0.01, 0.99)) * (w - 1)
    cy = float(np.clip(op.get("y", 0.5), 0.01, 0.99)) * (h - 1)
    rad = max(3.0, float(np.clip(op.get("radius", 0.015), 0.002, 0.10)) * min(h, w))

    pad = int(math.ceil(rad * 2.2))
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    patch = img01[y0:y1, x0:x1].copy()
    py, px = np.ogrid[y0:y1, x0:x1]
    dist = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)

    ring = (dist >= rad * 1.05) & (dist <= rad * 1.65)
    if not np.any(ring):
        return img01
    ring_col = np.median(patch[ring], axis=0)
    # Match subtle grain from outer ring so healed spot isn't plastic-smooth
    ring_std = float(np.std(luma(patch[ring])))
    rng = np.random.default_rng(int(cx * 31 + cy * 17))
    fill = ring_col[None, None, :] + rng.normal(0.0, min(0.015, ring_std * 0.5), size=(patch.shape[0], patch.shape[1], 1)).astype(np.float32)

    mask = np.clip(1.0 - (dist - rad * 0.65) / max(1.0, rad * 0.55), 0.0, 1.0)[..., None]
    patch_out = np.clip(patch * (1.0 - mask) + fill * mask, 0.0, 1.0).astype(np.float32)
    out = img01.copy()
    out[y0:y1, x0:x1] = patch_out
    return out


def _apply_crop_rotate(img01: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    angle = float(np.clip(op.get("angle_deg", 0.0), -45.0, 45.0))
    left = float(np.clip(op.get("left", 0.0), 0.0, 0.9))
    top = float(np.clip(op.get("top", 0.0), 0.0, 0.9))
    right = float(np.clip(op.get("right", 1.0), left + 0.05, 1.0))
    bottom = float(np.clip(op.get("bottom", 1.0), top + 0.05, 1.0))

    h, w = img01.shape[:2]
    out = img01
    if abs(angle) > 0.05:
        # Rotate per channel in float32 ('F') to preserve full 16-bit tonal precision
        chans = [
            np.asarray(
                Image.fromarray(out[..., c].astype(np.float32), mode="F").rotate(
                    -angle, resample=Image.Resampling.BICUBIC, expand=False
                ),
                dtype=np.float32,
            )
            for c in range(3)
        ]
        out = np.clip(np.stack(chans, axis=-1), 0.0, 1.0)
        # Auto-trim rotation black triangles slightly if user didn't pass explicit crop
        if left == 0.0 and top == 0.0 and right == 1.0 and bottom == 1.0:
            rad_a = abs(math.radians(angle))
            shrink = min(0.18, 0.5 * math.sin(rad_a) * (max(h, w) / max(1, min(h, w))))
            left, top, right, bottom = shrink, shrink, 1.0 - shrink, 1.0 - shrink

    x0, x1 = int(round(left * w)), int(round(right * w))
    y0, y1 = int(round(top * h)), int(round(bottom * h))
    if x1 - x0 >= 16 and y1 - y0 >= 16:
        out = out[y0:y1, x0:x1]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _apply_match_reference(img01: np.ndarray, op: Dict[str, Any], sky_mask: Optional[np.ndarray]) -> np.ndarray:
    """Reinhard l-alpha-beta reference look transfer with highlight rollback."""
    ref_path = Path(str(op.get("ref_path", "")))
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference photo not found: {ref_path}")
    strength = float(np.clip(op.get("strength", 0.60), 0.0, 1.0))

    if ref_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        from PIL import ImageOps
        with Image.open(str(ref_path)) as im:
            rgb_im = ImageOps.exif_transpose(im).convert("RGB")
            rgb_im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            ref_img = np.asarray(rgb_im, dtype=np.float32) / 255.0
    else:
        ref_img, ref_lin, _ = read_image_master(ref_path, linear=False)
        if ref_lin:
            from .image_io import mtf_display
            ref_img = mtf_display(ref_img)

    M = np.array([[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]], dtype=np.float64)
    T = np.diag([1.0 / math.sqrt(3.0), 1.0 / math.sqrt(6.0), 1.0 / math.sqrt(2.0)]) @ np.array(
        [[1.0, 1.0, 1.0], [1.0, 1.0, -2.0], [1.0, -1.0, 0.0]], dtype=np.float64
    )
    M_inv = np.linalg.inv(M)

    def to_lab(a: np.ndarray) -> np.ndarray:
        lms = np.maximum(np.einsum("ij,...j->...i", M, np.clip(a, 1e-4, 1.0)), 1e-4)
        return np.einsum("ij,...j->...i", T, np.log10(lms)).astype(np.float32)

    stride_s = max(1, int(math.sqrt((img01.shape[0] * img01.shape[1]) / 200000.0)))
    stride_r = max(1, int(math.sqrt((ref_img.shape[0] * ref_img.shape[1]) / 200000.0)))
    s_lab_sample = to_lab(img01[::stride_s, ::stride_s])
    r_lab_sample = to_lab(ref_img[::stride_r, ::stride_r])
    ms, ss = s_lab_sample.mean((0, 1)), s_lab_sample.std((0, 1))
    mr, sr = r_lab_sample.mean((0, 1)), r_lab_sample.std((0, 1))
    s_lab = to_lab(img01)

    matched = (s_lab - ms) * np.clip(sr / np.maximum(ss, 1e-4), 0.35, 2.20) + mr
    w_arr = np.array([strength * 0.85, strength, strength], dtype=np.float32)
    out_lab = s_lab * (1.0 - w_arr) + matched * w_arr
    log_lms = np.clip(np.einsum("ij,...j->...i", T.T, out_lab.astype(np.float64)), -6.0, 2.0)
    rgb = np.clip(np.einsum("ij,...j->...i", M_inv, np.power(10.0, log_lms)), 0.0, 1.0).astype(np.float32)

    hl_fade = np.clip((luma(img01) - 0.88) / 0.12, 0.0, 1.0)[..., None] * 0.75
    return np.clip(rgb * (1.0 - hl_fade) + img01 * hl_fade, 0.0, 1.0).astype(np.float32)


def _apply_tone_eq(img01: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    """Edge-preserving Guided Filter Tone Equalizer across Blacks/Shadows/Midtones/Highlights (zero halos)."""
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    I = luma(arr)
    r_sigma = max(12.0, min(arr.shape[:2]) * 0.03)
    base_lum = guided_filter_base(I, r_sigma, eps=0.015)

    blacks = float(np.clip(op.get("blacks", 0.0), -1.5, 1.5))
    shadows = float(np.clip(op.get("shadows", 0.0), -1.5, 1.5))
    midtones = float(np.clip(op.get("midtones", 0.0), -1.2, 1.2))
    highlights = float(np.clip(op.get("highlights", 0.0), -1.5, 1.2))

    def _eq_chunk(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
        bl = base_lum[y0:y1]
        w_blk = np.exp(-0.5 * ((bl - 0.05) / 0.10) ** 2)
        w_shd = np.exp(-0.5 * ((bl - 0.22) / 0.14) ** 2)
        w_mid = np.exp(-0.5 * ((bl - 0.50) / 0.18) ** 2)
        w_hil = np.exp(-0.5 * ((bl - 0.85) / 0.16) ** 2)
        ev_map = blacks * w_blk + shadows * w_shd + midtones * w_mid + highlights * w_hil
        out = p * np.power(2.0, np.clip(ev_map, -2.0, 2.0))[..., None]
        out = np.where(out <= 0.88, out, 0.88 + 0.12 * np.tanh((out - 0.88) / 0.12))
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    return run_stripwise(arr, _eq_chunk)


def _apply_pointwise_op_chunk(
    cur: np.ndarray, op: Dict[str, Any], y0: int, y1: int, h: int, w: int
) -> np.ndarray:
    """Execute one pointwise/coordinate local op on a cache-friendly row strip."""
    kind = op.get("kind")
    if kind == "wb_adjust":
        return apply_wb_adjust(cur, float(op.get("temp", 0.0)), float(op.get("tint", 0.0)))
    if kind == "calibrate_primaries":
        return apply_calibrate_primaries(
            cur,
            red_hue=float(op.get("red_hue", 0.0)),
            red_sat=float(op.get("red_sat", 0.0)),
            green_hue=float(op.get("green_hue", 0.0)),
            green_sat=float(op.get("green_sat", 0.0)),
            blue_hue=float(op.get("blue_hue", 0.0)),
            blue_sat=float(op.get("blue_sat", 0.0)),
        )
    if kind == "tone_curve":
        return apply_tone_curve(
            cur,
            black_lift=float(op.get("black_lift", 0.0)),
            shadows=float(op.get("shadows", 0.0)),
            midtones=float(op.get("midtones", 0.0)),
            highlights=float(op.get("highlights", 0.0)),
            contrast_s=float(op.get("contrast_s", 0.0)),
            hl_rolloff=float(op.get("hl_rolloff", 0.0)),
            white_boost=float(op.get("white_boost", 0.0)),
        )
    if kind == "color_wheels":
        if abs(float(op.get("temp", 0.0) or 0.0)) > 1e-4 or abs(float(op.get("tint", 0.0) or 0.0)) > 1e-4:
            cur = apply_wb_adjust(cur, float(op.get("temp", 0.0)), float(op.get("tint", 0.0)))
        return apply_color_wheels(
            cur,
            shadow_hue=float(op.get("shadow_hue", 0.0)),
            shadow_sat=float(op.get("shadow_sat", 0.0)),
            mid_hue=float(op.get("mid_hue", 0.0)),
            mid_sat=float(op.get("mid_sat", 0.0)),
            hi_hue=float(op.get("hi_hue", 0.0)),
            hi_sat=float(op.get("hi_sat", 0.0)),
        )
    if kind == "monochrome_bw":
        return apply_monochrome_bw(cur, float(op.get("monochrome", 1.0)), str(op.get("bw_filter", "neutral")))
    if kind == "bleach_bypass":
        return apply_bleach_bypass(cur, float(op.get("bleach_bypass", 0.6)))
    if kind == "cross_process":
        return apply_cross_process(cur, float(op.get("cross_process", 0.6)))
    if kind == "hsl_color":
        return _apply_hsl_color(cur, op)
    if kind == "film_chroma":
        return apply_film_chroma(cur, float(op.get("vibrance", 0.0) or 0.0), float(op.get("color_density", 0.0) or 0.0))
    if kind == "apply_lut":
        from .color_lab import _apply_cube_lut_chunk
        lut_tup = op.get("_loaded_lut")
        if lut_tup is None:
            lp = str(op.get("lut_path", "")).strip()
            if not lp:
                raise ValueError("apply_lut requires a non-empty lut_path.")
            lut_tup = load_cube_lut(Path(lp))
        lut, n = lut_tup
        return _apply_cube_lut_chunk(cur, lut, n, float(op.get("strength", 1.0)))
    if kind == "color_grade":
        out = cur.astype(np.float32, copy=False)
        palette = str(op.get("palette", "")).strip().lower()
        st = float(np.clip(op.get("split_strength", 0.0), 0.0, 0.20))
        if st > 1e-4 and palette:
            sh_rgb, hi_rgb = SPLIT_PALETTES.get(palette, SPLIT_PALETTES["cool_shadow_warm_hi"])
            bal = float(np.clip(op.get("balance", 0.0), -0.35, 0.35))
            pivot = 0.5 + bal * 0.4
            lum = luma(out)
            white_guard = np.clip((0.88 - lum) / 0.28, 0.08, 1.0)
            sh_w = (np.clip((pivot - lum) / max(0.15, pivot), 0.0, 1.0) ** 1.45)[..., None]
            hi_w = (np.clip((lum - pivot) / max(0.15, 1.0 - pivot), 0.0, 1.0) ** 1.4 * white_guard)[..., None]
            tint = sh_w * np.array(sh_rgb, dtype=np.float32) + hi_w * np.array(hi_rgb, dtype=np.float32)
            gain = np.clip(1.0 + tint * st * 2.2, 0.80, 1.24)
            out = np.clip(out * gain, 0.0, 1.0)
        toe = float(np.clip(op.get("filmic_toe", 0.0), -0.06, 0.08))
        if abs(toe) > 1e-4:
            if toe >= 0.0:
                out = toe + out * (1.0 - toe)
            else:
                bp = abs(toe) * 0.6
                out = np.clip((out - bp) / max(1e-5, 1.0 - bp), 0.0, 1.0)
        vig = float(np.clip(op.get("vignette", 0.0), -0.50, 0.25))
        if abs(vig) > 1e-4:
            yy = np.linspace(-1.0 + 2.0 * (float(y0) / max(1, h - 1)), -1.0 + 2.0 * (float(y1 - 1) / max(1, h - 1)), y1 - y0, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            r = np.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)
            falloff = np.clip((r - 0.30) / 0.70, 0.0, 1.0) ** 2.0
            gain = np.clip(1.0 + vig * falloff, 0.45, 1.25)[..., None]
            out = np.clip(out * gain, 0.0, 1.0)
        return out.astype(np.float32)
    raise ValueError(f"Non-pointwise op in strip batch: {kind}")


def _is_strip_batchable(op: Dict[str, Any]) -> bool:
    kind = op.get("kind")
    if kind in {"wb_adjust", "calibrate_primaries", "film_chroma", "tone_curve", "color_wheels", "monochrome_bw", "bleach_bypass", "cross_process", "hsl_color", "apply_lut"}:
        return True
    if kind == "color_grade":
        return float(op.get("orton_glow", 0.0) or 0.0) <= 1e-4 and float(op.get("grain", 0.0) or 0.0) <= 1e-4
    return False


def apply_local_ops(
    img01: np.ndarray,
    ops: List[Dict[str, Any]],
    sky_mask: Optional[np.ndarray] = None,
    horizon_band: Optional[np.ndarray] = None,
    starnet_exe: str = "",
    cache_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Apply an ordered list of non-destructive local/finishing operations to img01."""
    cur = np.clip(img01, 0.0, 1.0).astype(np.float32)
    i = 0
    while i < len(ops):
        op = ops[i]
        if not isinstance(op, dict):
            raise ValueError(f"Each local op must be a dict, got {type(op).__name__}.")
        if _is_strip_batchable(op):
            batch: List[Dict[str, Any]] = []
            while i < len(ops) and _is_strip_batchable(ops[i]):
                item = dict(ops[i])
                if item.get("kind") == "apply_lut":
                    lp = str(item.get("lut_path", "")).strip()
                    if not lp:
                        raise ValueError("apply_lut requires a non-empty lut_path.")
                    item["_loaded_lut"] = load_cube_lut(Path(lp))
                batch.append(item)
                i += 1

            def _batch_chunk(p: np.ndarray, y0: int, y1: int, h: int, w: int, _batch=batch) -> np.ndarray:
                res = p
                for b_op in _batch:
                    res = _apply_pointwise_op_chunk(res, b_op, y0, y1, h, w)
                return res

            cur = run_stripwise(cur, _batch_chunk)
            continue

        kind = op.get("kind")
        if kind == "tone_eq":
            cur = _apply_tone_eq(cur, op)
        elif kind == "clarity":
            if bool(op.get("sky_only", False)) and (sky_mask is None or sky_mask.shape[:2] != cur.shape[:2]):
                sky_mask, _, horizon_band = build_sky_mask(cur, is_linear=False, force=True)
            cur = apply_clarity_structure(
                cur,
                clarity=float(op.get("clarity", 0.0)),
                dehaze=float(op.get("dehaze", 0.0)),
                sky_only=bool(op.get("sky_only", False)),
                star_protect=bool(op.get("star_protect", False)),
                sky_mask=sky_mask,
            )
        elif kind == "creative_look":
            spec = op.get("spec") or op
            if (bool(spec.get("sky_only_clarity")) or abs(float(spec.get("sky_ev", 0.0) or 0.0)) > 1e-4) and (
                sky_mask is None or sky_mask.shape[:2] != cur.shape[:2]
            ):
                sky_mask, _, horizon_band = build_sky_mask(cur, is_linear=False, force=True)
            cur = apply_creative_look(cur, spec, sky_mask=sky_mask)
        elif kind == "night_sky_stretch":
            if sky_mask is None or sky_mask.shape[:2] != cur.shape[:2]:
                sky_mask, _, horizon_band = build_sky_mask(cur, is_linear=False, force=True)
            cur = apply_night_sky_stretch(
                cur,
                sky_mask=sky_mask,
                horizon_band=horizon_band,
                bg_subtract=float(op.get("bg_subtract", 0.72)),
                asinh_strength=float(op.get("asinh_strength", 5.0)),
                sky_vibrance=float(op.get("sky_vibrance", 0.55)),
                airglow_clean=float(op.get("airglow_clean", 0.45)),
                core_warmth=float(op.get("core_warmth", 0.16)),
                sky_cool=float(op.get("sky_cool", 0.16)),
                star_scale=float(op.get("star_scale", 1.0)),
                space_floor=float(op.get("space_floor", 0.034)),
                star_sigma_thr=float(op.get("star_sigma_thr", 1.6)),
                sky_chroma_nr=float(op.get("sky_chroma_nr", 2.0)),
                dust_clarity=float(op.get("dust_clarity", 0.22)),
                dust_dehaze=float(op.get("dust_dehaze", 0.08)),
                dust_shadows=float(op.get("dust_shadows", -0.10)),
                dust_midtones=float(op.get("dust_midtones", 0.10)),
                dust_white_boost=float(op.get("dust_white_boost", 0.14)),
                dust_contrast=float(op.get("dust_contrast", 0.22)),
                starnet_exe=starnet_exe if bool(op.get("use_starnet", True)) else "",
                cache_dir=cache_dir,
            )
        elif kind == "local_adjust":
            cur, sky_mask, horizon_band = _apply_local_adjust(cur, op, sky_mask, horizon_band)
        elif kind == "layer":
            layer_arg = op.get("layer")
            cur, _, sky_mask, horizon_band = apply_layer(
                cur, layer_arg if isinstance(layer_arg, dict) else op,
                sky_mask=sky_mask, horizon_band=horizon_band,
            )
        elif kind == "layer_stack":
            cur, _, sky_mask, horizon_band = apply_layer_stack(
                cur, op.get("layers") or [], sky_mask=sky_mask, horizon_band=horizon_band,
            )
        elif kind == "color_grade":
            cur = _apply_color_grade(cur, op)
        elif kind == "heal_spot":
            cur = _apply_heal_spot(cur, op)
        elif kind == "match_reference":
            cur = _apply_match_reference(cur, op, sky_mask)
        elif kind == "crop_rotate":
            cur = _apply_crop_rotate(cur, op)
            sky_mask = None
            horizon_band = None
        else:
            raise ValueError(f"Unknown local op kind: {kind}")
        i += 1
    return cur, sky_mask, horizon_band
