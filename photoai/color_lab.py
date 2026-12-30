"""Pro Color Grading, Camera Calibration, Parametric Filmic Curves, Guided Clarity, 3D .cube LUTs, and Look Galleries."""

from __future__ import annotations

import html
import hashlib
import json
import math
import secrets
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .image_io import (
    afits,
    build_sky_mask,
    gaussian_blur_2d,
    guided_filter_base,
    hsl_to_rgb,
    luma,
    read_fits_master,
    resample_2d_bilinear,
    rgb_to_hsl,
    run_stripwise,
    screen_blend,
    write_fits_master,
)
from .telemetry import _draw_histogram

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


BW_FILTERS = {
    "neutral": (0.299, 0.587, 0.114),
    "red_dramatic": (0.65, 0.30, 0.05),
    "orange_contrast": (0.50, 0.40, 0.10),
    "yellow_classic": (0.40, 0.52, 0.08),
    "green_foliage": (0.20, 0.68, 0.12),
    "blue_haze": (0.12, 0.28, 0.60),
    "infrared_glow": (0.15, 0.95, -0.10),
}

# Pure creative art-direction seed deck (zero hardcoded slider values; AI chooses all parameters!)
CREATIVE_STYLE_DECK: List[Dict[str, str]] = [
    {"tag": "editorial_clean", "cat": "editorial", "brief": "True-to-Life Editorial (Danson/Heaton): crisp white_boost + black anchor, sky_grad_ev (-0.25..-0.10), clean neutral whites & pure green foliage using calibration/HSL/color_density (shadow_sat=0, hi_sat=0 — ZERO shadow/highlight color tint!)."},
    {"tag": "magazine_punch", "cat": "editorial", "brief": "Crisp Travel Editorial (Ramelli/Heaton): luminous white peak anchor (white_boost), rich HSL cobalt blues & lush deep greens, radial focal_pop, shadow_sat=0 & hi_sat=0 (zero color cast!)."},
    {"tag": "airy_documentary", "cat": "editorial", "brief": "Soft Documentary Daylight: clean open midtones, smooth hl_rolloff shoulder, gentle clarity & HSL separation keeping whites pure neutral (shadow_sat=0, hi_sat=0)."},
    {"tag": "bw_red_selenium", "cat": "bw", "brief": "Dramatic Red-Filter Monochrome + Cool Selenium (Tucker Chiaroscuro): dark brooding sky (`bw_filter='red'`), radiant white highlights (`white_boost`), sculpted deep ink blacks & fine silver grain."},
    {"tag": "bw_silver_gelatin", "cat": "bw", "brief": "Silver Gelatin Split-Tone B&W: neutral-warm ivory peaks over cool slate shadows, sculptural S-curve + lifted blacks + crisp grain (`monochrome=true, bw_filter='yellow'`)."},
    {"tag": "bw_sepia_archival", "cat": "bw", "brief": "Archival Warm Platinotype B&W: warm bronze midtones, chocolate-umber shadows, soft darkroom matte lift & glowing highlights (`monochrome=true, bw_filter='orange'`)."},
    {"tag": "bw_cyanotype", "cat": "bw", "brief": "Deep Prussian Cyanotype B&W: rich cobalt-indigo shadows with luminous bright pearl highlights (`monochrome=true, bw_filter='blue'`)."},
    {"tag": "bw_infrared_glow", "cat": "bw", "brief": "Infrared Botanical Monochrome: luminous foliage & glowing white peaks against inky dark skies (`monochrome=true, bw_filter='infrared'`)."},
    {"tag": "bw_chiaroscuro", "cat": "bw", "brief": "High-Contrast Chiaroscuro Noir B&W (Sean Tucker style): dramatic light-vs-shadow spotlighting (`focal_pop + deep curve`) keeping main subject bright and crisp (`monochrome=true, bw_filter='neutral'`)."},
    {"tag": "bleach_bypass_noir", "cat": "experimental", "brief": "Cinema Bleach Bypass: desaturated silver-retention grit, steely micro-contrast, glowing highlights, deep sculpted earth (`bleach_bypass=0.45..0.68`)."},
    {"tag": "cross_process_film", "cat": "experimental", "brief": "Experimental Analog Cross-Process: cool emerald/teal shadows paired with rose-amber highlights (`cross_process=0.40..0.68`) + crisp white highlights."},
    {"tag": "cinestill_halation", "cat": "film", "brief": "CineStill / Dyar Dusk Orton Film: cool cyan-slate shadows & deepened sky_grad_ev, warm highlight-only Orton glow (`halation_glow`) keeping white snow/peaks clean."},
    {"tag": "velvia_slide", "cat": "film", "brief": "Fuji Velvia High-Chroma Landscape: dense emerald greens & deep cobalt top sky (`sky_grad_ev` + `color_density` + `vibrance` + `white_boost`), keeping snow crisp neutral."},
    {"tag": "portra_warm_pastel", "cat": "film", "brief": "Kodak Portra 400 Film (Windsor/Mastin): olive foliage (`green_hue`), creamy warm amber foliage (`red_hue`), gentle `hl_rolloff` & subtle matte toe keeping whites luminous."},
    {"tag": "classic_chrome_earth", "cat": "film", "brief": "Fujifilm Classic Chrome Documentary: muted cyan-slate sky (`blue_hue=-18`, lowered blue/green luminance via HSL), dense deep foliage & crisp peak contrast (`white_boost`)."},
    {"tag": "teal_rust_cinema", "cat": "film", "brief": "Kodak 2383 Print Teal & Amber: primary calibration (`blue_hue=-16, green_hue=+14, red_hue=+8`) + `color_density` + whisper-subtle split-tone keeping peaks un-dyed."},
    {"tag": "emerald_copper_forest", "cat": "experimental", "brief": "Deep Emerald & Copper Landscape (Ted Gore mood): calibrated deep jade foliage (`green_hue, hsl greens`), luminous copper grass highlights (`white_boost`), and light-masked Orton glow."},
    {"tag": "duotone_electric_dusk", "cat": "experimental", "brief": "Bold Indigo & Coral Experimental: indigo shadows balanced with glowing coral/magenta highlights & high-contrast film shoulder."},
    {"tag": "dreamy_solar_glow", "cat": "experimental", "brief": "Dreamy Luminosity Orton Matte (Ryan Dyar mood): soft highlight-masked golden bloom (`halation_glow`), subtle lifted blacks, radial `focal_pop` onto the main sunlit ridge."},
    {"tag": "astro_indigo_starlight", "cat": "astro", "brief": "Shainblum Cosmic Indigo & Gold Core: crisp indigo outer sky vs warm amber Milky Way dust rifts, HSL oranges/magentas/blues pop, pinpoint bright stars (`white_boost`, NO uniform brown wash)."},
    {"tag": "astro_arctic_slate", "cat": "astro", "brief": "Alyn Wallace Arctic Night Space: clean neutral-cobalt outer space, crisp bright Milky Way dust lanes & jewel-colored stars against readable terrain."},
    {"tag": "astro_crimson_nebula", "cat": "astro", "brief": "H-Alpha Nebula Color Separation: enrich crimson-magenta core emission (`hsl magentas/reds`) contrasting deep cyan-indigo space & crisp stars (`vibrance + white_boost`)."},
]


def sample_random_directions(
    count: int,
    mode: str = "normal",
    exclude_tags: Optional[List[str]] = None,
    include_editorial: bool = True,
) -> List[Dict[str, str]]:
    """
    Cryptographically sample diverse, non-repeating art directions across editorial,
    B&W monochrome split-tone, classic film, and bold/experimental looks.
    """
    rng = secrets.SystemRandom()
    excluded = set(exclude_tags or [])
    pool = [item for item in CREATIVE_STYLE_DECK if item["tag"] not in excluded]

    picked: List[Dict[str, str]] = []
    if include_editorial and count >= 2:
        eds = [x for x in pool if x["cat"] == "editorial"]
        if eds:
            picked.append(rng.choice(eds))

    # Guarantee inclusion of B&W monochrome + bold/experimental in multi-look exploration
    used_tags = {x["tag"] for x in picked}
    must_cats = ["bw", "experimental"]
    if mode in {"nightscape", "deep_sky"}:
        must_cats.append("astro")
    else:
        must_cats.append("film")
    rng.shuffle(must_cats)

    for cat in must_cats:
        if len(picked) >= count:
            break
        cands = [x for x in pool if x["cat"] == cat and x["tag"] not in used_tags]
        if cands:
            choice = rng.choice(cands)
            picked.append(choice)
            used_tags.add(choice["tag"])

    rem = [x for x in pool if x["tag"] not in used_tags]
    rng.shuffle(rem)
    while len(picked) < count and rem:
        picked.append(rem.pop())
    return picked[:count]


_BW_ALIASES = {
    "red": "red_dramatic",
    "orange": "orange_contrast",
    "yellow": "yellow_classic",
    "green": "green_foliage",
    "blue": "blue_haze",
    "infrared": "infrared_glow",
}


def apply_monochrome_bw(img01: np.ndarray, mono: float = 0.0, bw_filter: str = "neutral") -> np.ndarray:
    """Convert partially or fully to monochrome B&W using classic optical contrast filters."""
    m = float(np.clip(mono, 0.0, 1.0))
    if m < 1e-4:
        return img01.astype(np.float32, copy=False)
    key = str(bw_filter or "neutral").strip().lower()
    key = _BW_ALIASES.get(key, key)
    wr, wg, wb = BW_FILTERS.get(key, BW_FILTERS["neutral"])
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    lum = np.clip(wr * arr[..., 0] + wg * arr[..., 1] + wb * arr[..., 2], 0.0, 1.0)[..., None]
    bw_rgb = np.broadcast_to(lum, arr.shape).astype(np.float32)
    return np.clip(arr * (1.0 - m) + bw_rgb * m, 0.0, 1.0).astype(np.float32)


def apply_bleach_bypass(img01: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Cinema silver-retention skip-bleach effect: metallic desaturated grit + crisp contrast."""
    st = float(np.clip(strength, 0.0, 1.0))
    if st < 1e-4:
        return img01.astype(np.float32, copy=False)
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    lum = luma(arr)[..., None]
    s_curve = lum - np.sin(2.0 * math.pi * lum) / (2.0 * math.pi)
    lum_contrast = np.clip(0.65 * s_curve + 0.35 * lum, 0.0, 1.0)
    # Soft-light/overlay blend of contrast monochrome with muted chroma
    silver = np.where(lum_contrast < 0.5, 2.0 * arr * lum_contrast, 1.0 - 2.0 * (1.0 - arr) * (1.0 - lum_contrast))
    muted = lum * 0.45 + np.clip(silver, 0.0, 1.0) * 0.55
    return np.clip(arr * (1.0 - st) + muted * st, 0.0, 1.0).astype(np.float32)


def apply_cross_process(img01: np.ndarray, strength: float = 0.0) -> np.ndarray:
    """Experimental E-6/C-41 analog cross-process curve asymmetry (cool shadows / warm amber-magenta highs)."""
    st = float(np.clip(strength, 0.0, 1.0))
    if st < 1e-4:
        return img01.astype(np.float32, copy=False)
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    r_cp = np.clip(r - 0.06 * np.sin(math.pi * r) + 0.14 * (r ** 1.6) * (1.0 - r), 0.0, 1.0)
    g_cp = np.clip(g + 0.08 * np.sin(2.0 * math.pi * g) * (1.0 - g), 0.0, 1.0)
    b_cp = np.clip(b + 0.12 * (1.0 - b) * (b ** 0.7) - 0.08 * (b ** 2.2), 0.0, 1.0)
    cp = np.stack([r_cp, g_cp, b_cp], axis=-1)
    return np.clip(arr * (1.0 - st) + cp * st, 0.0, 1.0).astype(np.float32)


def compute_look_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Fast perceptual color+tone difference between two rendered images (~0.00 = identical, >0.06 = distinct)."""
    ha, wa = a.shape[:2]
    sa = max(1, max(ha, wa) // 160)
    pa = np.clip(a[::sa, ::sa], 0.0, 1.0).astype(np.float32)
    pb = np.clip(b[::sa, ::sa], 0.0, 1.0).astype(np.float32)
    if pa.shape != pb.shape:
        pb_im = Image.fromarray(np.clip(pb * 255, 0, 255).astype(np.uint8)).resize((pa.shape[1], pa.shape[0]), Image.Resampling.BILINEAR)
        pb = np.asarray(pb_im, dtype=np.float32) / 255.0
    rgb_rmse = float(np.sqrt(np.mean((pa - pb) ** 2)))
    sat_a = float(np.mean(np.max(pa, -1) - np.min(pa, -1)))
    sat_b = float(np.mean(np.max(pb, -1) - np.min(pb, -1)))
    return round(rgb_rmse + 0.5 * abs(sat_a - sat_b), 4)


def apply_wb_adjust(img01: np.ndarray, temp: float = 0.0, tint: float = 0.0) -> np.ndarray:
    """Luminance-preserving creative WB temp (-1..+1 warm) and tint (-1..+1 magenta) shift."""
    t = float(np.clip(temp, -1.0, 1.0))
    tn = float(np.clip(tint, -1.0, 1.0))
    if abs(t) < 1e-4 and abs(tn) < 1e-4:
        return img01.astype(np.float32, copy=False)
    gr = 1.0 + t * 0.24 + tn * 0.10
    gg = 1.0 - tn * 0.22
    gb = 1.0 - t * 0.24 + tn * 0.10
    norm = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb
    gains = np.array([gr / norm, gg / norm, gb / norm], dtype=np.float32)
    return np.clip(img01 * gains, 0.0, 1.0).astype(np.float32)


def apply_calibrate_primaries(
    img01: np.ndarray,
    red_hue: float = 0.0,
    red_sat: float = 0.0,
    green_hue: float = 0.0,
    green_sat: float = 0.0,
    blue_hue: float = 0.0,
    blue_sat: float = 0.0,
) -> np.ndarray:
    """
    Grey-preserving Lightroom-style RGB Primary Calibration.
    Rotates chromatic deviations around neutral luminance so pure white/grey snow or neutral
    stars NEVER pick up a color cast while harmonizing foliage, skies, and warm tones.
    """
    vals = (red_hue, red_sat, green_hue, green_sat, blue_hue, blue_sat)
    if not any(abs(float(v)) > 1e-3 for v in vals):
        return img01.astype(np.float32, copy=False)

    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    lum = luma(arr)[..., None]
    c = arr - lum  # Chromatic offset vector (exact 0 for R=G=B neutrals!)

    # Primary hue shifts: accept relative [-45..+45] delta OR normalize absolute wheel angles (>50) cleanly
    def _norm_primary(val: float, nominal: float) -> float:
        v = float(val)
        if v > 50.0:
            v = ((v - nominal + 180.0) % 360.0) - 180.0
        return math.radians(float(np.clip(v, -45.0, 45.0)) * 0.75)

    rh = _norm_primary(red_hue, 0.0)
    gh = _norm_primary(green_hue, 120.0)
    bh = _norm_primary(blue_hue, 240.0)

    # Pure channel-weight masks (only active where that primary dominates above neutral luma)
    wr = np.clip(c[..., 0] * 2.2, 0.0, 1.0)
    wg = np.clip(c[..., 1] * 2.2, 0.0, 1.0)
    wb = np.clip(c[..., 2] * 2.2, 0.0, 1.0)

    c_out = c.copy()
    if abs(rh) > 1e-4:
        sr = math.sin(rh) * 0.55
        c_out[..., 1] += wr * sr * np.abs(c[..., 0])
        c_out[..., 2] -= wr * sr * 0.45 * np.abs(c[..., 0])
    if abs(gh) > 1e-4:
        sg = math.sin(gh) * 0.55
        c_out[..., 2] += wg * sg * np.abs(c[..., 1])
        c_out[..., 0] -= wg * sg * 0.55 * np.abs(c[..., 1])
    if abs(bh) > 1e-4:
        sb = math.sin(bh) * 0.55
        # Negative blue_hue rotates blue toward cyan/teal (+G, slightly -R); positive toward violet (+R)
        c_out[..., 1] -= wb * sb * 0.85 * np.abs(c[..., 2])
        c_out[..., 0] += wb * sb * 0.45 * np.abs(c[..., 2])

    # Primary-weighted chroma saturation (zero effect on greys)
    rs = float(np.clip(red_sat, -0.60, 0.60))
    gs = float(np.clip(green_sat, -0.60, 0.60))
    bs = float(np.clip(blue_sat, -0.60, 0.60))
    sat_gain = 1.0 + wr * rs + wg * gs + wb * bs
    out = lum + c_out * np.clip(sat_gain, 0.35, 1.65)[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_film_chroma(img01: np.ndarray, vibrance: float = 0.0, color_density: float = 0.0) -> np.ndarray:
    """
    Replicate film dye response with grey neutrality preserved 100%:
    - vibrance (-0.5..+0.8): boosts muted colors smoothly weighted by (1 - sat) at constant luma.
    - color_density (0.0..+0.6): subtractive film dye deepening (richly saturated hues deepen gently while greys/snow stay untouched).
    """
    vib = float(np.clip(vibrance, -0.5, 0.8))
    cd = float(np.clip(color_density, 0.0, 0.60))
    if abs(vib) < 1e-4 and cd < 1e-4:
        return img01.astype(np.float32, copy=False)

    out = np.clip(img01, 0.0, 1.0).astype(np.float32)
    lum = luma(out)
    mx = np.max(out, axis=-1)
    mn = np.min(out, axis=-1)
    chroma = mx - mn

    if abs(vib) > 1e-4:
        sat = np.where(mx > 1e-4, chroma / (mx + 1e-4), 0.0)
        gain = 1.0 + vib * (np.clip(1.0 - sat, 0.0, 1.0) ** 1.25)
        out = np.clip(lum[..., None] + (out - lum[..., None]) * gain[..., None], 0.0, 1.0)

    if cd > 1e-4:
        c_now = np.max(out, axis=-1) - np.min(out, axis=-1)
        dens_gain = np.clip(1.0 - cd * 0.32 * (c_now ** 1.05), 0.72, 1.0)[..., None]
        out = np.clip(out * dens_gain, 0.0, 1.0)

    return out.astype(np.float32)


_TONE_LUT_N = 4096
_TONE_LUT_GRID = np.linspace(0.0, 1.0, _TONE_LUT_N + 1, dtype=np.float32)


def _eval_lut_1d(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
    scaled = np.clip(arr, 0.0, 1.0) * float(_TONE_LUT_N)
    idx = np.minimum(scaled.astype(np.int32), _TONE_LUT_N - 1)
    v0 = lut[idx]
    return (v0 + (lut[idx + 1] - v0) * (scaled - idx)).astype(np.float32)


def apply_tone_curve(
    img01: np.ndarray,
    black_lift: float = 0.0,
    shadows: float = 0.0,
    midtones: float = 0.0,
    highlights: float = 0.0,
    contrast_s: float = 0.0,
    hl_rolloff: float = 0.0,
    white_boost: float = 0.0,
) -> np.ndarray:
    """Pro parametric filmic S-curve, tonal zone lift/recovery, white-point anchor, matte toe, and highlight shoulder."""
    x = np.clip(img01, 0.0, 1.0).astype(np.float32)

    sh = float(np.clip(shadows, -0.7, 0.7))
    md = float(np.clip(midtones, -0.6, 0.6))
    hi = float(np.clip(highlights, -0.7, 0.6))
    wb = float(np.clip(white_boost, -0.25, 0.45))
    if abs(sh) > 1e-4 or abs(md) > 1e-4 or abs(hi) > 1e-4 or abs(wb) > 1e-4:
        lg = np.clip(_TONE_LUT_GRID, 1e-4, 1.0)
        w_sh = np.exp(-0.5 * ((lg - 0.16) / 0.15) ** 2)
        w_md = np.exp(-0.5 * ((lg - 0.48) / 0.20) ** 2)
        w_hi = np.exp(-0.5 * ((lg - 0.84) / 0.16) ** 2)
        w_wh = np.clip((lg - 0.35) / 0.55, 0.0, 1.0) ** 1.15
        ev_shift = sh * w_sh + md * w_md + hi * w_hi + wb * w_wh
        gain_lut = np.power(2.0, np.clip(ev_shift, -1.5, 1.5)).astype(np.float32)
        x = x * _eval_lut_1d(luma(x), gain_lut)[..., None]

    # Compose highlight soft-clip, S-curve contrast, highlight shoulder, and black point into one 1D LUT.
    has_zone = abs(sh) > 1e-4 or abs(md) > 1e-4 or abs(hi) > 1e-4 or abs(wb) > 1e-4
    cs = float(np.clip(contrast_s, -0.35, 0.70))
    hr = float(np.clip(hl_rolloff, 0.0, 0.45))
    bl = float(np.clip(black_lift, -0.06, 0.08))
    if has_zone or abs(cs) > 1e-4 or hr > 1e-4 or abs(bl) > 1e-4:
        # Handle slight zone overshoot (>1.0) accurately via tanh shoulder before the 0..1 LUT.
        if has_zone:
            x = np.where(x <= 0.86, np.clip(x, 0.0, 1.0), 0.86 + 0.14 * np.tanh((x - 0.86) / 0.16))
        if abs(cs) > 1e-4 or hr > 1e-4 or abs(bl) > 1e-4:
            curve = _TONE_LUT_GRID.copy()
            if abs(cs) > 1e-4:
                sc = curve - np.sin(2.0 * math.pi * curve) / (2.0 * math.pi)
                curve = np.clip(curve + cs * (sc - curve), 0.0, 1.0)
            if hr > 1e-4:
                thr = 1.0 - hr * 0.65
                span = max(0.05, 1.0 - thr)
                curve = np.where(curve <= thr, curve, thr + span * np.tanh((curve - thr) / span * 0.85))
            if abs(bl) > 1e-4:
                if bl > 0.0:
                    curve = bl + curve * (1.0 - bl)
                else:
                    bp = abs(bl) * 0.6
                    curve = np.clip((curve - bp) / max(1e-4, 1.0 - bp), 0.0, 1.0)
            x = _eval_lut_1d(x, np.clip(curve, 0.0, 1.0).astype(np.float32))
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def _hue_to_vector(deg: float) -> np.ndarray:
    d = float(deg)
    # Normalize [0..1] HSV-style hue fractions automatically to [0..360] degrees
    if 0.0 < abs(d) <= 1.0:
        d *= 360.0
    h = np.array([[(d % 360.0) / 360.0]], dtype=np.float32)
    ones = np.array([[1.0]], dtype=np.float32)
    half = np.array([[0.5]], dtype=np.float32)
    rgb = hsl_to_rgb(h, ones, half)[0, 0]
    vec = (rgb - 0.5) * 2.0
    # Subtract net Rec.709 luminance weight so shadow/mid/highlight toning preserves exposure cleanly
    l_bias = float(0.2126 * vec[0] + 0.7152 * vec[1] + 0.0722 * vec[2])
    return (vec - l_bias).astype(np.float32)


def apply_color_wheels(
    img01: np.ndarray,
    shadow_hue: float = 0.0,
    shadow_sat: float = 0.0,
    mid_hue: float = 0.0,
    mid_sat: float = 0.0,
    hi_hue: float = 0.0,
    hi_sat: float = 0.0,
    mono_mode: bool = False,
) -> np.ndarray:
    """
    3-Way Lift/Gamma/Gain luminance-zone color wheels with strong highlight-white protection
    for color photos and authentic photographic paper-toning reach for monochrome B&W split-tones.
    """
    ss = float(np.clip(shadow_sat, 0.0, 0.36))
    ms = float(np.clip(mid_sat, 0.0, 0.25))
    hs = float(np.clip(hi_sat, 0.0, 0.28))
    if ss < 1e-4 and ms < 1e-4 and hs < 1e-4:
        return img01.astype(np.float32, copy=False)

    out = np.clip(img01, 0.0, 1.0).astype(np.float32)
    lum = luma(out)
    sh_mult = 1.25 if mono_mode else 0.42
    hi_mult = 0.72 if mono_mode else 0.38
    if ss > 1e-4:
        sh_ceil = 0.68 if mono_mode else 0.40
        w_sh = (np.clip((sh_ceil - lum) / sh_ceil, 0.0, 1.0) ** (1.05 if mono_mode else 1.45))[..., None]
        gain_sh = np.clip(1.0 + w_sh * _hue_to_vector(shadow_hue) * (ss * sh_mult), 0.62, 1.48)
        out = np.clip(out * gain_sh, 0.0, 1.0)
    if ms > 1e-4:
        w_mid = np.exp(-0.5 * ((lum - 0.46) / 0.22) ** 2)[..., None]
        gain_mid = np.clip(1.0 + w_mid * _hue_to_vector(mid_hue) * (ms * 0.46), 0.72, 1.35)
        out = np.clip(out * gain_mid, 0.0, 1.0)
    if hs > 1e-4:
        # Protect bright white snow/clouds/stars above lum 0.62 from dye wash
        white_guard = np.clip((0.92 - lum) / 0.28, 0.08, 1.0)
        w_hi = (np.clip((lum - 0.48) / 0.38, 0.0, 1.0) ** 1.2 * white_guard)[..., None]
        gain_hi = np.clip(1.0 + w_hi * _hue_to_vector(hi_hue) * (hs * hi_mult), 0.74, 1.32)
        out = np.clip(out * gain_hi, 0.0, 1.0)
    return out.astype(np.float32)


def apply_clarity_structure(
    img01: np.ndarray,
    clarity: float = 0.0,
    dehaze: float = 0.0,
    sky_only: bool = False,
    star_protect: bool = False,
    sky_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Edge-preserving Guided Filter local structure/clarity (zero tree halos, optional sky/star masking)."""
    x = np.clip(img01, 0.0, 1.0).astype(np.float32)
    cl = float(np.clip(clarity, -0.35, 0.70))
    dh = float(np.clip(dehaze, 0.0, 0.45))

    if dh > 1e-4:
        h, w = x.shape[:2]
        if min(h, w) > 512:
            ds = x[::4, ::4]
            dark_s = gaussian_blur_2d(np.min(ds, axis=-1), 3.0)
            dark = resample_2d_bilinear(dark_s, h, w)
        else:
            dark = gaussian_blur_2d(np.min(x, axis=-1), 12.0)
        air = max(0.35, float(np.percentile(luma(x[::4, ::4] if min(h, w) > 512 else x), 98)))
        mask_use = sky_mask if (sky_only and sky_mask is not None and sky_mask.shape[:2] == (h, w)) else None

        def _dh_chunk(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
            t = np.clip(1.0 - dh * 0.60 * (dark[y0:y1] / air), 0.52, 1.0)[..., None]
            res = np.clip((p - air * (1.0 - t) * 0.48) / t, 0.0, 1.0)
            if mask_use is not None:
                m = mask_use[y0:y1, :, None]
                return (p * (1.0 - m) + res * m).astype(np.float32)
            return res.astype(np.float32)

        x = run_stripwise(x, _dh_chunk)

    if abs(cl) > 1e-4:
        lum = luma(x)
        r_sig = max(8.0, min(x.shape[:2]) * 0.025)
        base = guided_filter_base(lum, r_sig, eps=0.02)
        mask_use = sky_mask if (sky_only and sky_mask is not None and sky_mask.shape[:2] == x.shape[:2]) else None

        def _cl_chunk(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
            ls = lum[y0:y1]
            detail = ls - base[y0:y1]
            w = np.clip(4.0 * ls * (1.0 - ls), 0.12, 1.0)
            # Suppress clarity amplification on flat smooth regions (blue/dusk skies) to prevent micro-grit
            edge_w = np.clip((np.abs(detail) - 0.006) / 0.022, 0.0, 1.0)
            w = w * edge_w
            if star_protect:
                w = w * np.clip((0.78 - ls) / 0.25, 0.10, 1.0)
            if mask_use is not None:
                w = w * mask_use[y0:y1]
            return np.clip(p + (cl * 0.90 * detail * w)[..., None], 0.0, 1.0)

        x = run_stripwise(x, _cl_chunk)
    return x.astype(np.float32)


def _apply_hsl_list(img01: np.ndarray, hsl_list: Any) -> np.ndarray:
    if not isinstance(hsl_list, list) or not hsl_list:
        return img01.astype(np.float32, copy=False)
    h, s, l = rgb_to_hsl(img01)
    for item in hsl_list:
        if not isinstance(item, dict):
            continue
        band = str(item.get("band", "blues")).strip().lower()
        if band not in HSL_BANDS:
            band = next((k for k in HSL_BANDS if k[:3] in band), "blues")
        center, width = HSL_BANDS[band]
        hue_shift = float(np.clip(item.get("hue_shift", 0.0), -35.0, 35.0)) / 360.0
        sat_delta = float(np.clip(item.get("sat_delta", 0.0), -0.60, 0.60))
        lum_delta = float(np.clip(item.get("lum_delta", 0.0), -0.45, 0.45))
        d = np.abs((h - center + 0.5) % 1.0 - 0.5)
        hw = np.where(d < width, np.cos((d / width) * (math.pi / 2.0)) ** 2, 0.0).astype(np.float32)
        w = hw * np.clip((s - 0.04) / 0.14, 0.0, 1.0)
        h = (h + hue_shift * w) % 1.0
        s = np.clip(s + sat_delta * w * (1.0 - 0.35 * s), 0.0, 1.0)
        l = np.clip(l + lum_delta * w * (0.28 * (1.0 - np.abs(2.0 * l - 1.0)) + 0.12), 0.0, 1.0)
    return hsl_to_rgb(h, s, l)


def _apply_color_only_grade_chunk(img01: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    """Pointwise color core executed per cache-friendly row strip."""
    x = np.clip(img01, 0.0, 1.0).astype(np.float32)
    x = apply_wb_adjust(x, temp=float(spec.get("temp", 0.0) or 0.0), tint=float(spec.get("tint", 0.0) or 0.0))
    x = apply_calibrate_primaries(
        x,
        red_hue=float(spec.get("red_hue", 0.0) or 0.0),
        red_sat=float(spec.get("red_sat", 0.0) or 0.0),
        green_hue=float(spec.get("green_hue", 0.0) or 0.0),
        green_sat=float(spec.get("green_sat", 0.0) or 0.0),
        blue_hue=float(spec.get("blue_hue", 0.0) or 0.0),
        blue_sat=float(spec.get("blue_sat", 0.0) or 0.0),
    )
    x = apply_film_chroma(
        x,
        vibrance=float(spec.get("vibrance", 0.0) or 0.0),
        color_density=float(spec.get("color_density", 0.0) or 0.0),
    )
    if spec.get("hsl"):
        x = _apply_hsl_list(x, spec["hsl"])
    x = apply_cross_process(x, strength=float(spec.get("cross_process", 0.0) or 0.0))
    x = apply_bleach_bypass(x, strength=float(spec.get("bleach_bypass", 0.0) or 0.0))
    x = apply_monochrome_bw(
        x,
        mono=float(spec.get("monochrome", 0.0) or 0.0),
        bw_filter=str(spec.get("bw_filter", "neutral") or "neutral"),
    )
    x = apply_tone_curve(
        x,
        black_lift=float(spec.get("black_lift", 0.0) or 0.0),
        shadows=float(spec.get("shadows", 0.0) or 0.0),
        midtones=float(spec.get("midtones", 0.0) or 0.0),
        highlights=float(spec.get("highlights", 0.0) or 0.0),
        contrast_s=float(spec.get("contrast_s", 0.0) or 0.0),
        hl_rolloff=float(spec.get("hl_rolloff", 0.0) or 0.0),
        white_boost=float(spec.get("white_boost", 0.0) or 0.0),
    )
    x = apply_color_wheels(
        x,
        shadow_hue=float(spec.get("shadow_hue", 0.0) or 0.0),
        shadow_sat=float(spec.get("shadow_sat", 0.0) or 0.0),
        mid_hue=float(spec.get("mid_hue", 0.0) or 0.0),
        mid_sat=float(spec.get("mid_sat", 0.0) or 0.0),
        hi_hue=float(spec.get("hi_hue", 0.0) or 0.0),
        hi_sat=float(spec.get("hi_sat", 0.0) or 0.0),
        mono_mode=bool(spec.get("monochrome", False)),
    )
    return x


def apply_color_only_grade(img01: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    """Apply pure pointwise color transform of a creative look (parallel strip-chunked on large images)."""
    return run_stripwise(img01, lambda p, _y0, _y1, _h, _w: _apply_color_only_grade_chunk(p, spec))


def _make_organic_grain(h: int, w: int, sigma_amp: float, seed: int = 42) -> np.ndarray:
    """Spatially correlated soft analog film grain (no harsh 1-pixel digital TV static or strip seams)."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    soft = gaussian_blur_2d(raw, 0.72)
    std = float(np.std(soft))
    if std > 1e-6:
        soft = soft * (sigma_amp / std)
    return soft


def _apply_finish_optics_chunk(
    p: np.ndarray,
    y0: int,
    y1: int,
    h: int,
    w: int,
    focal: float,
    cx: float,
    cy: float,
    grain_map: Optional[np.ndarray],
    vig: float,
) -> np.ndarray:
    out = p
    if focal > 1e-4:
        yy = np.linspace(float(y0) / max(1, h - 1), float(y1 - 1) / max(1, h - 1), y1 - y0, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = ((xx - cx) / 0.42) ** 2 + ((yy - cy) / 0.42) ** 2
        center_w = np.exp(-0.5 * r2)
        gain = np.power(2.0, min(0.60, max(0.0, focal)) * (0.28 * center_w - 0.16 * (1.0 - center_w)))[..., None]
        out = np.clip(out * gain, 0.0, 1.0)
    if grain_map is not None:
        lum = luma(out)
        # Film grain peaks softly in midtones and fades cleanly to zero in deep shadows & snow highlights
        mid_m = np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0) ** 1.35
        out = np.clip(out + (grain_map[y0:y1] * mid_m)[..., None], 0.0, 1.0)
    if abs(vig) > 1e-4:
        yy_v = np.linspace(-1.0 + 2.0 * (float(y0) / max(1, h - 1)), -1.0 + 2.0 * (float(y1 - 1) / max(1, h - 1)), y1 - y0, dtype=np.float32)[:, None]
        xx_v = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r = np.sqrt(xx_v * xx_v + yy_v * yy_v) / math.sqrt(2.0)
        falloff = np.clip((r - 0.30) / 0.70, 0.0, 1.0) ** 2.0
        out = np.clip(out * np.clip(1.0 + vig * falloff, 0.45, 1.25)[..., None], 0.0, 1.0)
    return out.astype(np.float32)


def apply_creative_look(
    img01: np.ndarray,
    spec: Dict[str, Any],
    sky_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply complete pro look: spatial clarity/dehaze -> fused strip color+focal -> halation -> grain/vignette."""
    x = np.clip(img01, 0.0, 1.0).astype(np.float32)
    clarity = float(spec.get("clarity", 0.0) or 0.0)
    dehaze = float(spec.get("dehaze", 0.0) or 0.0)
    if abs(clarity) > 1e-4 or dehaze > 1e-4:
        x = apply_clarity_structure(
            x,
            clarity=clarity,
            dehaze=dehaze,
            sky_only=bool(spec.get("sky_only_clarity", False)),
            star_protect=bool(spec.get("star_protect", False)),
            sky_mask=sky_mask,
        )

    sky_ev = float(spec.get("sky_ev", 0.0) or 0.0)
    sky_grad_ev = float(np.clip(spec.get("sky_grad_ev", 0.0) or 0.0, -0.85, 0.35))
    sky_valid = abs(sky_ev) > 1e-4 and sky_mask is not None and sky_mask.shape[:2] == x.shape[:2]
    sky_gain = 2.0 ** float(np.clip(sky_ev, -1.2, 1.2)) if sky_valid else 1.0
    grad_active = abs(sky_grad_ev) > 1e-4

    focal = float(spec.get("focal_pop", 0.0) or 0.0)
    cx = float(spec.get("focal_cx", 0.5) or 0.5)
    cy = float(spec.get("focal_cy", 0.5) or 0.5)
    glow = float(np.clip(spec.get("halation_glow", 0.0) or 0.0, 0.0, 0.28))
    grain = float(np.clip(spec.get("grain", 0.0) or 0.0, 0.0, 0.02))
    vig = float(np.clip(spec.get("vignette", 0.0) or 0.0, -0.35, 0.0))
    grain_map = _make_organic_grain(x.shape[0], x.shape[1], grain) if grain > 1e-4 else None

    def _color_and_focal(p: np.ndarray, y0: int, y1: int, h: int, w: int) -> np.ndarray:
        out = p
        if sky_valid and sky_mask is not None:
            sm_arr = sky_mask
            m3 = sm_arr[y0:y1, :, None]
            out = out * (1.0 - m3) + np.clip(out * sky_gain, 0.0, 1.0) * m3
        if grad_active:
            # Top-down smooth sky graduated ND filter (Danson/Ramelli style) y=0.0..0.52
            yy_g = np.linspace(float(y0) / max(1, h - 1), float(y1 - 1) / max(1, h - 1), y1 - y0, dtype=np.float32)[:, None]
            t_g = np.clip(yy_g / 0.52, 0.0, 1.0)
            w_g = (0.5 + 0.5 * np.cos(t_g * math.pi))[..., None]
            out = np.clip(out * np.power(2.0, sky_grad_ev * w_g), 0.0, 1.0)
        out = _apply_color_only_grade_chunk(out, spec)
        # Fuse grain+vignette into this single pass whenever there is no spatial halation glow!
        return _apply_finish_optics_chunk(
            out, y0, y1, h, w,
            focal=focal, cx=cx, cy=cy,
            grain_map=None if glow > 1e-4 else grain_map,
            vig=0.0 if glow > 1e-4 else vig,
        )

    x = run_stripwise(x, _color_and_focal)

    if glow > 1e-4:
        # Luminosity-masked Orton Glow (Ryan Dyar / Greg Benz style: affects sunlit Lights while shadows stay razor crisp!)
        blurred = gaussian_blur_2d(x, 14.0)
        x = run_stripwise(
            x,
            lambda p, y0, y1, h, w: _apply_finish_optics_chunk(
                np.clip(
                    p * (1.0 - glow * (np.clip((luma(p) - 0.36) / 0.52, 0.0, 1.0) ** 1.5)[..., None])
                    + screen_blend(p, np.clip(blurred[y0:y1] * 0.85, 0.0, 1.0))
                    * (glow * (np.clip((luma(p) - 0.36) / 0.52, 0.0, 1.0) ** 1.5)[..., None]),
                    0.0,
                    1.0,
                ).astype(np.float32),
                y0, y1, h, w, focal=0.0, cx=cx, cy=cy, grain_map=grain_map, vig=vig,
            ),
        )

    return x.astype(np.float32)


def bake_cube_lut(spec: Dict[str, Any], out_path: Path, size: int = 33, title: str = "") -> Path:
    """Bake any pure color grade specification into a standard 33x33x33 .cube 3D LUT file."""
    n = int(np.clip(size, 17, 65))
    vals = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # Standard .cube layout: R varies fastest, then G, then B slowest
    bb, gg, rr = np.meshgrid(vals, vals, vals, indexing="ij")
    lattice = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=-1).reshape(1, n * n * n, 3)
    graded = apply_color_only_grade(lattice, spec).reshape(-1, 3)

    lines = [
        f'TITLE "{(title or spec.get("name") or "PhotoAI Creative Look").replace(chr(34), "")}"',
        f"LUT_3D_SIZE {n}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in graded)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def load_cube_lut(lut_path: Path) -> Tuple[np.ndarray, int]:
    """Parse an Adobe/DaVinci 3D .cube LUT file into shape (N, N, N, 3) indexed [B, G, R]."""
    size = 0
    rows: List[List[float]] = []
    for raw_line in lut_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        up = line.upper()
        if up.startswith("LUT_3D_SIZE"):
            try:
                size = int(line.split()[-1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid LUT_3D_SIZE in {lut_path}: {line}") from exc
            if size < 2 or size > 65:
                raise ValueError(f"Unsupported 3D .cube LUT size {size} in {lut_path} (expected 2..65).")
            continue
        if up.startswith(("TITLE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE")):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError as exc:
                raise ValueError(f"Invalid numeric row in {lut_path}: {line}") from exc
    if size < 2 or len(rows) != size ** 3:
        raise ValueError(f"Invalid 3D .cube LUT {lut_path}: expected {size**3} entries, got {len(rows)}")
    arr = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite (NaN/Inf) entries in 3D .cube LUT {lut_path}")
    return np.clip(arr, 0.0, 1.0), size


def _apply_cube_lut_chunk(src: np.ndarray, lut: np.ndarray, n: int, st: float) -> np.ndarray:
    src = np.clip(src, 0.0, 1.0).astype(np.float32)
    scale = float(n - 1)
    rf = src[..., 0] * scale
    gf = src[..., 1] * scale
    bf = src[..., 2] * scale

    r0 = np.clip(np.floor(rf).astype(np.int32), 0, n - 2)
    g0 = np.clip(np.floor(gf).astype(np.int32), 0, n - 2)
    b0 = np.clip(np.floor(bf).astype(np.int32), 0, n - 2)
    dr = (rf - r0)[..., None]
    dg = (gf - g0)[..., None]
    db = (bf - b0)[..., None]

    # Lookup 8 cube corners (LUT indexed [B, G, R])
    c00 = lut[b0, g0, r0] * (1.0 - dr) + lut[b0, g0, r0 + 1] * dr
    c01 = lut[b0, g0 + 1, r0] * (1.0 - dr) + lut[b0, g0 + 1, r0 + 1] * dr
    c10 = lut[b0 + 1, g0, r0] * (1.0 - dr) + lut[b0 + 1, g0, r0 + 1] * dr
    c11 = lut[b0 + 1, g0 + 1, r0] * (1.0 - dr) + lut[b0 + 1, g0 + 1, r0 + 1] * dr
    c0 = c00 * (1.0 - dg) + c01 * dg
    c1 = c10 * (1.0 - dg) + c11 * dg
    mapped = np.clip(c0 * (1.0 - db) + c1 * db, 0.0, 1.0)
    return np.clip(src * (1.0 - st) + mapped * st, 0.0, 1.0).astype(np.float32)


def _extract_2d_sky_bg(
    arr: np.ndarray,
    sky_mask: np.ndarray,
    bg_sub: float,
    target_floor: np.ndarray,
) -> np.ndarray:
    """Compute smooth 2D skyglow gradient grid strictly from sky pixels and flatten light-pollution domes."""
    h, w = arr.shape[:2]
    ds = max(1, max(h, w) // 512)
    a_s = arr[::ds, ::ds]
    m_s = sky_mask[::ds, ::ds]
    hs, ws = a_s.shape[:2]
    gh, gw = 10, 14
    bg_grid = np.zeros((gh, gw, 3), dtype=np.float32)
    valid_grid = np.zeros((gh, gw), dtype=bool)
    for gy in range(gh):
        y0, y1 = int(gy * hs / gh), int((gy + 1) * hs / gh)
        for gx in range(gw):
            x0, x1 = int(gx * ws / gw), int((gx + 1) * ws / gw)
            m = m_s[y0:y1, x0:x1] > 0.70
            if int(np.sum(m)) >= 12:
                patch = a_s[y0:y1, x0:x1]
                bg_grid[gy, gx] = [float(np.percentile(patch[..., c][m], 14)) for c in range(3)]
                valid_grid[gy, gx] = True
    fallback = np.median(bg_grid[valid_grid], axis=0) if np.any(valid_grid) else target_floor
    for gx in range(gw):
        sky_rows = np.where(valid_grid[:, gx])[0]
        if sky_rows.size:
            last_v = bg_grid[sky_rows[-1], gx]
            for gy in range(gh):
                if not valid_grid[gy, gx]:
                    bg_grid[gy, gx] = last_v
        else:
            bg_grid[:, gx] = fallback
    bg_small = gaussian_blur_2d(resample_2d_bilinear(bg_grid, hs, ws), sigma=max(10.0, min(hs, ws) * 0.06))
    return resample_2d_bilinear(bg_small, h, w)


def _cached_starnet_starless(
    sky_flat: np.ndarray,
    sky_mask: np.ndarray,
    starnet_exe: str,
    cache_dir: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """Run StarNet2 once at up to 2560px (FITS 32-bit float, zero TIFF LZW issues) and return upsampled starless dust map."""
    if not starnet_exe or not Path(starnet_exe).exists() or afits is None:
        return None
    h, w = sky_flat.shape[:2]
    max_s = max(h, w)
    if max_s > 2560:
        nh, nw = max(512, int(round(h * 2560.0 / max_s))), max(512, int(round(w * 2560.0 / max_s)))
    else:
        nh, nw = h, w
    if min(nh, nw) < 512:
        return None

    sky_ds = (resample_2d_bilinear(sky_flat, nh, nw) * resample_2d_bilinear(sky_mask, nh, nw)[..., None]).astype(np.float32)
    sig_bytes = sky_ds[::8, ::8].tobytes()
    cache_key = hashlib.sha256(sig_bytes).hexdigest()[:16]
    cache_p = (cache_dir / f"sn_sl_{cache_key}_{nw}x{nh}.npy") if cache_dir else None
    if cache_p and cache_p.exists():
        sl_ds = np.load(str(cache_p)).astype(np.float32)
    else:
        try:
            from .config import load_config, unload_ollama
            from .llm_client import resolve_provider

            l_cfg = load_config()
            if resolve_provider(l_cfg)["provider"] == "ollama":
                unload_ollama(l_cfg.get("ollama_url", "http://127.0.0.1:11434"))
        except Exception:
            pass
        with tempfile.TemporaryDirectory(prefix="photoai_sn_mw_") as td:
            wdir = Path(td)
            inp, out_sl, out_st = wdir / "in.fits", wdir / "sl.fits", wdir / "st.fits"
            write_fits_master(np.clip(sky_ds, 0.0, 1.0), inp, None)
            proc = subprocess.run(
                [starnet_exe, "-i", str(inp), "-o", str(out_sl), "-n", str(out_st), "-q"],
                cwd=str(Path(starnet_exe).parent),
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0 or not out_sl.exists():
                return None
            sl_ds, _, _ = read_fits_master(out_sl)
        if cache_p:
            np.save(str(cache_p), sl_ds.astype(np.float32))
    return resample_2d_bilinear(sl_ds, h, w)


def apply_night_sky_stretch(
    img01: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
    horizon_band: Optional[np.ndarray] = None,
    bg_subtract: float = 0.72,
    asinh_strength: float = 5.0,
    sky_vibrance: float = 0.55,
    airglow_clean: float = 0.45,
    core_warmth: float = 0.16,
    sky_cool: float = 0.16,
    star_scale: float = 1.0,
    space_floor: float = 0.034,
    star_sigma_thr: float = 1.6,
    sky_chroma_nr: float = 2.0,
    dust_clarity: float = 0.22,
    dust_dehaze: float = 0.08,
    dust_shadows: float = -0.10,
    dust_midtones: float = 0.10,
    dust_white_boost: float = 0.14,
    dust_contrast: float = 0.22,
    starnet_exe: str = "",
    cache_dir: Optional[Path] = None,
) -> np.ndarray:
    """
    Expert Shainblum / Alyn Wallace Milky Way sky pipeline (keeps terrain/tents untouched via sky_mask):
    1) 2D skyglow gradient model & subtraction inside sky_mask down to runtime space_floor.
    2) StarNet2 starless dust/nebula separation (cached FITS 32-bit float; isolates native full-res stars cleanly!).
    3) Color-preserving arcsinh stretch + runtime dust clarity/tone polish strictly on starless clouds.
    4) Green airglow neutralization, warm galactic core vs indigo dark space split, and pinpoint star Screen re-blend.
    All numeric dials are runtime-controllable parameters (no hidden per-tag overrides).
    """
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    h, w = arr.shape[:2]
    if sky_mask is None or sky_mask.shape[:2] != (h, w):
        sky_mask, _, horizon_band = build_sky_mask(arr, is_linear=False, force=True)
    if sky_mask is None:
        return arr

    valid = sky_mask > 0.65
    if not np.any(valid):
        return arr

    # 1) 2D Skyglow gradient extraction & neutralization
    bg_sub = float(np.clip(bg_subtract, 0.0, 0.95))
    sf = float(np.clip(space_floor, 0.005, 0.12))
    target_floor = np.array([sf, sf, sf], dtype=np.float32)
    bg_surface = _extract_2d_sky_bg(arr, sky_mask, bg_sub, target_floor)
    sky_flat = run_stripwise(
        arr,
        lambda p, y0, y1, _h, _w: np.clip(
            p - bg_sub * np.maximum(bg_surface[y0:y1] - target_floor[None, None, :], -0.02),
            0.0,
            1.0,
        ),
    )

    # 2) Optional StarNet2 starless dust separation with runtime noise-gated pinpoint star isolation
    sl_base = _cached_starnet_starless(sky_flat, sky_mask, starnet_exe=starnet_exe, cache_dir=cache_dir)
    if sl_base is not None:
        dust_layer = sl_base
        stars_raw = run_stripwise(sky_flat, lambda p, y0, y1, _h, _w: np.clip(p - sl_base[y0:y1], 0.0, 1.0))
        sig_thr = float(np.clip(star_sigma_thr, 0.0, 8.0))
        if sig_thr > 1e-3:
            ds_s = max(1, max(h, w) // 512)
            sr_l_s = luma(stars_raw[::ds_s, ::ds_s])[sky_mask[::ds_s, ::ds_s] > 0.65]
            if sr_l_s.size > 0:
                s_med = float(np.median(sr_l_s))
                s_mad = max(0.004, 1.4826 * float(np.median(np.abs(sr_l_s - s_med))))
                lo_thr = s_med + sig_thr * s_mad
                hi_thr = lo_thr + max(0.012, 2.0 * s_mad)
                stars_layer = run_stripwise(
                    stars_raw,
                    lambda p, _y0, _y1, _h, _w: (
                        p * np.clip((luma(p) - lo_thr) / max(1e-4, hi_thr - lo_thr), 0.0, 1.0)[..., None]
                    ).astype(np.float32),
                )
            else:
                stars_layer = stars_raw
        else:
            stars_layer = stars_raw
    else:
        dust_layer = sky_flat
        stars_layer = None

    # 3) Stretch & sculpt dust/nebula layer cleanly without star bloat or amplified chroma noise!
    k = max(0.05, float(np.clip(asinh_strength, 0.0, 12.0)))
    k_norm = math.asinh(k)
    stretched_dust = run_stripwise(
        dust_layer,
        lambda p, y0, y1, _h, _w: np.clip(
            p * np.where(luma(p) > 1e-5, np.arcsinh(k * luma(p)) / np.maximum(luma(p) * k_norm, 1e-5), k / k_norm)[..., None],
            0.0,
            1.0,
        ),
    )
    if sl_base is not None:
        c_nr = float(np.clip(sky_chroma_nr, 0.0, 8.0))
        if c_nr > 0.05:
            # Smooth ONLY Cb/Cr chrominance, resolution-scaled so 48MP exports match 1280px preview!
            res_c = min(5.0, max(1.0, float(max(h, w)) / 1600.0))
            c_sig = c_nr * res_c
            d_l = luma(stretched_dust)
            d_r, d_g, d_b = stretched_dust[..., 0], stretched_dust[..., 1], stretched_dust[..., 2]
            cb_raw = -0.168736 * d_r - 0.331264 * d_g + 0.5 * d_b
            cr_raw = 0.5 * d_r - 0.418688 * d_g - 0.081312 * d_b
            cb_sm = gaussian_blur_2d(cb_raw, c_sig)
            cr_sm = gaussian_blur_2d(cr_raw, c_sig)
            # Suppress dark outer-sky chroma confetti strongly while keeping bright nebula hue separation
            w_c = np.clip((0.68 - d_l) / 0.45, 0.35, 1.0)
            d_cb = cb_raw * (1.0 - w_c) + cb_sm * w_c
            d_cr = cr_raw * (1.0 - w_c) + cr_sm * w_c
            y_rec = 0.299 * d_r + 0.587 * d_g + 0.114 * d_b
            stretched_dust = np.clip(
                np.stack([y_rec + 1.402 * d_cr, y_rec - 0.344136 * d_cb - 0.714136 * d_cr, y_rec + 1.772 * d_cb], axis=-1),
                0.0,
                1.0,
            ).astype(np.float32)
        d_cl = float(np.clip(dust_clarity, -0.30, 0.60))
        d_dh = float(np.clip(dust_dehaze, 0.0, 0.40))
        if abs(d_cl) > 1e-4 or d_dh > 1e-4:
            stretched_dust = apply_clarity_structure(stretched_dust, clarity=d_cl, dehaze=d_dh, sky_only=True, star_protect=False, sky_mask=sky_mask)
        d_sh = float(np.clip(dust_shadows, -0.45, 0.45))
        d_md = float(np.clip(dust_midtones, -0.45, 0.45))
        d_wb = float(np.clip(dust_white_boost, -0.25, 0.45))
        d_ct = float(np.clip(dust_contrast, -0.25, 0.60))
        if abs(d_sh) > 1e-4 or abs(d_md) > 1e-4 or abs(d_wb) > 1e-4 or abs(d_ct) > 1e-4:
            stretched_dust = apply_tone_curve(stretched_dust, shadows=d_sh, midtones=d_md, white_boost=d_wb, contrast_s=d_ct)

    ds = max(1, max(h, w) // 512)
    lum_macro_s = gaussian_blur_2d(luma(stretched_dust[::ds, ::ds]), sigma=max(10.0, min(h, w) / float(ds) * 0.045))
    lum_macro = resample_2d_bilinear(lum_macro_s, h, w)
    lum_post = lum_macro_s[sky_mask[::ds, ::ds] > 0.65]
    if lum_post.size == 0:
        lum_post = luma(stretched_dust)[valid]
    med_sky = float(np.median(lum_post))
    p92_sky = float(np.percentile(lum_post, 94))
    span_sky = max(0.035, p92_sky - med_sky)

    ag_c = float(np.clip(airglow_clean, 0.0, 0.85))
    cw = float(np.clip(core_warmth, 0.0, 0.45))
    sc = float(np.clip(sky_cool, 0.0, 0.45))
    sv = float(np.clip(sky_vibrance, -0.3, 0.8))
    s_sc = float(np.clip(star_scale, 0.4, 1.35))

    def _finish_sky_chunk(p: np.ndarray, y0: int, y1: int, _h: int, _w: int) -> np.ndarray:
        m = sky_mask[y0:y1, :, None]
        if float(np.max(m)) < 1e-3:
            return arr[y0:y1].astype(np.float32, copy=False)
        sky = p.copy()
        if ag_c > 1e-4:
            rb_avg = 0.5 * (sky[..., 0] + sky[..., 2])
            g_excess = np.maximum(sky[..., 1] - rb_avg, 0.0)
            sky[..., 1] = np.clip(sky[..., 1] - g_excess * (ag_c * 0.72), 0.0, 1.0)
        if cw > 1e-4 or sc > 1e-4:
            # Use macro-scale sky brightness so pixel noise NEVER triggers orange/blue leopard mottling!
            lum_m = lum_macro[y0:y1]
            lum_c = luma(sky)
            w_core = np.clip((lum_m - (med_sky + 0.12 * span_sky)) / span_sky, 0.0, 1.0)[..., None]
            w_space = (1.0 - w_core) * np.clip((0.75 - lum_c) / 0.55, 0.18, 1.0)[..., None]
            c_gain = np.stack([
                1.0 + w_core[..., 0] * cw * 0.28 - w_space[..., 0] * sc * 0.30,
                1.0 + w_core[..., 0] * cw * 0.05 - w_space[..., 0] * sc * 0.04,
                1.0 - w_core[..., 0] * cw * 0.24 + w_space[..., 0] * sc * 0.38,
            ], axis=-1)
            sky = np.clip(sky * np.clip(c_gain, 0.65, 1.45), 0.0, 1.0)
        sky_vib = apply_film_chroma(sky, vibrance=sv, color_density=0.18 if sv > 0.1 else 0.0)
        # Guard dark outer-space noise floor from psychedelic chroma amplification while popping bright core dust!
        lum_sv = luma(sky)
        sv_mask = np.clip((lum_sv - sf * 1.15) / 0.11, 0.22, 1.0)[..., None]
        sky = np.clip(sky * (1.0 - sv_mask) + sky_vib * sv_mask, 0.0, 1.0)
        if stars_layer is not None:
            stars_boosted = np.clip(stars_layer[y0:y1] * s_sc, 0.0, 1.0)
            sky = screen_blend(sky, stars_boosted)
        orig = arr[y0:y1]
        return np.clip(orig * (1.0 - m) + sky * m, 0.0, 1.0).astype(np.float32)

    return run_stripwise(stretched_dust, _finish_sky_chunk)


def apply_cube_lut(img01: np.ndarray, lut_path: Path, strength: float = 1.0) -> np.ndarray:
    """Apply a standard 3D .cube LUT with parallel strip-chunked trilinear interpolation."""
    lut, n = load_cube_lut(lut_path)
    st = float(np.clip(strength, 0.0, 1.0))
    if st < 1e-4:
        return img01.astype(np.float32, copy=False)
    return run_stripwise(img01, lambda p, _y0, _y1, _h, _w: _apply_cube_lut_chunk(p, lut, n, st))


def render_looks_grid(
    panels: List[Tuple[str, np.ndarray]],
    out_path: Path,
    cell_max: int = 440,
) -> Path:
    """Render a labeled contact sheet (FOUNDATION + LOOK 1..N) with per-panel RGB histograms."""
    prepared: List[Tuple[str, np.ndarray, Image.Image]] = []
    for title, arr in panels:
        disp = np.clip(arr, 0.0, 1.0).astype(np.float32)
        im = Image.fromarray(np.clip(disp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        im.thumbnail((cell_max, cell_max), Image.Resampling.LANCZOS)
        prepared.append((title, disp, im))

    n = len(prepared)
    cols = 2 if n <= 2 else (3 if n in (3, 5, 6) else 2 if n == 4 else 3)
    rows = (n + cols - 1) // cols
    cell_w = max(im.width for _, _, im in prepared)
    cell_h = max(im.height for _, _, im in prepared)
    top_bar, hist_h, pad = 26, 44, 10

    total_w = cols * cell_w + (cols + 1) * pad
    total_h = rows * (top_bar + cell_h + hist_h + 6) + (rows + 1) * pad
    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, disp, im) in enumerate(prepared):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (top_bar + cell_h + hist_h + 6 + pad)
        col = (225, 228, 235) if idx == 0 else (120, 240, 175)
        draw.text((x0 + 4, y0 + 5), title[:42], fill=col)
        canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + top_bar))
        hy = y0 + top_bar + cell_h + 3
        _draw_histogram(draw, disp, x0 + 2, hy, cell_w - 4, hist_h)

    canvas.save(str(out_path), format="JPEG", quality=92)
    return out_path


def render_per_look_audit(
    foundation_img: np.ndarray,
    candidate_img: np.ndarray,
    look_title: str,
    out_path: Path,
    panel_max: int = 760,
) -> Path:
    """
    High-detail 2-panel side-by-side contact sheet (FOUNDATION | CANDIDATE LOOK) at 760px+
    per panel with RGB histograms so Vision accurately judges subject focus, sharpness,
    shadow noise, and quality degradation one look at a time.
    """
    f_disp = np.clip(foundation_img, 0.0, 1.0).astype(np.float32)
    c_disp = np.clip(candidate_img, 0.0, 1.0).astype(np.float32)
    f_im = Image.fromarray(np.clip(f_disp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    c_im = Image.fromarray(np.clip(c_disp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    f_im.thumbnail((panel_max, panel_max), Image.Resampling.LANCZOS)
    c_im.thumbnail((panel_max, panel_max), Image.Resampling.LANCZOS)

    top_bar, hist_h, gap = 26, 54, 10
    total_w = f_im.width + c_im.width + gap
    img_h = max(f_im.height, c_im.height)
    sheet = Image.new("RGB", (total_w, top_bar + img_h + hist_h + 8), (18, 20, 24))
    sheet.paste(f_im, (0, top_bar))
    sheet.paste(c_im, (f_im.width + gap, top_bar))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "FOUNDATION (Before Grade)", fill=(225, 228, 235))
    draw.text((f_im.width + gap + 8, 6), f"AUDIT: {look_title[:46]}", fill=(120, 240, 175))
    hy = top_bar + img_h + 4
    _draw_histogram(draw, f_disp, 2, hy, f_im.width - 4, hist_h)
    _draw_histogram(draw, c_disp, f_im.width + gap + 2, hy, c_im.width - 4, hist_h)
    sheet.save(str(out_path), format="JPEG", quality=92)
    return out_path


def write_looks_gallery(
    sdir: Path,
    source_path: str,
    mode: str,
    base_rel: str,
    look_entries: List[Dict[str, Any]],
) -> Path:
    """Write an interactive darkroom HTML picker to compare and choose graded views + .cube LUTs."""
    cards = []
    for i, entry in enumerate(look_entries, 1):
        img_rel = html.escape(str(entry.get("preview_file", "")))
        jpg_rel = html.escape(str(entry.get("jpg_file", "")))
        cube_rel = html.escape(str(entry.get("cube_file", "")))
        title = html.escape(str(entry.get("name", f"Look {i}")))
        note = html.escape(str(entry.get("style_note", "")))
        stats = entry.get("stats") or {}
        pct = stats.get("lum_pct") or {}
        meta = f"p05={pct.get('p05')} | p50={pct.get('p50')} | p95={pct.get('p95')} | clip={stats.get('highlight_clip_pct')}% | crush={stats.get('shadow_crush_pct')}%"
        recipe_txt = html.escape(json.dumps(entry.get("recipe", {}), indent=2))
        cards.append(
            f'<div class="card" data-src="{jpg_rel}" data-title="{title}">'
            f'<img src="{img_rel or jpg_rel}" loading="lazy" />'
            f'<div class="info"><h3>{i}. {title}</h3><p class="note">{note}</p>'
            f'<p class="meta">{html.escape(meta)}</p>'
            f'<p class="files">Full JPG: <code>{jpg_rel}</code><br/>3D LUT: <code>{cube_rel}</code></p>'
            f'<details><summary>Recipe</summary><pre>{recipe_txt}</pre></details></div></div>'
        )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>PhotoAI Creative Looks Gallery</title>
<style>
body {{ font-family: Segoe UI, Arial, sans-serif; background: #0c0e12; color: #e8ecf4; max-width: 1380px; margin: 20px auto; padding: 0 18px; }}
h2 {{ margin: 0 0 6px; }} .sub {{ color: #9aa3b4; margin-bottom: 18px; font-size: 13px; }}
.stage {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; background: #14171f; padding: 14px; border-radius: 10px; border: 1px solid #282d3a; margin-bottom: 20px; }}
.stage img {{ width: 100%; border-radius: 6px; max-height: 560px; object-fit: contain; background: #07080b; }}
.stage h4 {{ margin: 0 0 8px; color: #b7c2d6; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }}
.card {{ background: #151821; border: 1px solid #2a303f; border-radius: 10px; overflow: hidden; cursor: pointer; transition: border-color .15s; }}
.card:hover {{ border-color: #69e29c; }}
.card img {{ width: 100%; display: block; max-height: 280px; object-fit: cover; }}
.info {{ padding: 12px; }}
.info h3 {{ margin: 0 0 6px; font-size: 15px; color: #8af0b4; }}
.note {{ margin: 0 0 8px; font-size: 13px; color: #cfd6e4; }}
.meta {{ margin: 0 0 8px; font-size: 11px; color: #8f99ad; font-family: Consolas, monospace; }}
.files {{ margin: 0 0 8px; font-size: 11px; color: #9da8bd; line-height: 1.5; }}
code {{ background: #1e2330; padding: 1px 5px; border-radius: 4px; color: #d8e1f0; }}
pre {{ background: #0d0f14; padding: 8px; border-radius: 6px; font-size: 11px; overflow-x: auto; }}
</style></head><body>
<h2>PhotoAI Pro Creative Looks Gallery</h2>
<div class="sub"><b>Source:</b> {html.escape(source_path)} &nbsp;|&nbsp; <b>Mode:</b> {html.escape(mode)} &nbsp;|&nbsp; Click any look below to compare against Foundation</div>
<div class="stage">
  <div><h4>Clean Foundation</h4><img src="{html.escape(base_rel)}" /></div>
  <div><h4 id="selTitle">Selected Look</h4><img id="selImg" src="{html.escape(str(look_entries[0].get('jpg_file', base_rel) if look_entries else base_rel))}" /></div>
</div>
<div class="grid">{"".join(cards)}</div>
<script>
document.querySelectorAll('.card').forEach(card => {{
  card.addEventListener('click', () => {{
    document.getElementById('selImg').src = card.dataset.src || '';
    document.getElementById('selTitle').textContent = card.dataset.title || '';
  }});
}});
</script></body></html>"""
    out_p = sdir / "looks_gallery.html"
    out_p.write_text(doc, encoding="utf-8")
    return out_p
