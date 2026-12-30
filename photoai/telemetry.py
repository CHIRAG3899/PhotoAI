"""Photographic telemetry (Adams 11-zone, clipping, cast), dual-histogram contact sheet, and guardrails."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .image_io import display_image, luma


def compute_native_1to1_metrics(img01: np.ndarray) -> Dict[str, Any]:
    """
    Measure true 1:1 adjacent-pixel noise, chroma confetti, edge acutance, and star peaks
    on un-downsampled 256x256 tiles (fixes the ds=7 decimation blindness on 40-48MP photos!).
    """
    h, w = img01.shape[:2]
    ts = min(256, h, w)
    if ts < 16:
        return {}
    # Sample upper-center (typically sky), center (subject/horizon), and lower-center (foreground/shadows)
    coords = [
        ("sky", int(0.18 * h), int(0.50 * w)),
        ("mid", int(0.45 * h), int(0.50 * w)),
        ("fg", int(0.78 * h), int(0.52 * w)),
    ]
    out: Dict[str, Any] = {"shape": [int(h), int(w)]}
    for name, cy, cx in coords:
        y0 = max(0, min(h - ts, cy - ts // 2))
        x0 = max(0, min(w - ts, cx - ts // 2))
        p = np.clip(img01[y0 : y0 + ts, x0 : x0 + ts], 0.0, 1.0).astype(np.float32)
        lum = luma(p)
        cb = -0.168736 * p[..., 0] - 0.331264 * p[..., 1] + 0.5 * p[..., 2]
        cr = 0.5 * p[..., 0] - 0.418688 * p[..., 1] - 0.081312 * p[..., 2]
        # Adjacent-pixel high-frequency residual (true 1-pixel grain/detail!)
        hf_l = float(np.std(lum[:-1, :-1] - 0.5 * (lum[1:, :-1] + lum[:-1, 1:])) * 255.0)
        hf_c = float(
            0.5
            * (
                np.std(cb[:-1, :-1] - 0.5 * (cb[1:, :-1] + cb[:-1, 1:]))
                + np.std(cr[:-1, :-1] - 0.5 * (cr[1:, :-1] + cr[:-1, 1:]))
            )
            * 255.0
        )
        gx = np.abs(lum[:, 1:] - lum[:, :-1])[:-1, :]
        gy = np.abs(lum[1:, :] - lum[:-1, :])[:, :-1]
        grad = np.sqrt(gx * gx + gy * gy) * 255.0
        out[name] = {
            "hf_luma": round(hf_l, 2),
            "hf_chroma": round(hf_c, 2),
            "edge_p95": round(float(np.percentile(grad, 95)), 2),
            "p999": round(float(np.percentile(lum, 99.9)), 3),
        }
    return out


def make_detail_crops_1to1(
    before01: Optional[np.ndarray],
    after01: np.ndarray,
    out_path: Path,
    crop_size: int = 400,
) -> Path:
    """
    Save true 1:1 native-pixel crops (sky, mid/core, foreground/detail) so humans and vision models
    see real 1:1 grain, chroma confetti, sharpening, and stars. When before01 is supplied, renders
    BEFORE | AFTER side-by-side; when None, renders a crisp 3-panel horizontal strip of after01.
    """
    a = np.clip(after01, 0.0, 1.0).astype(np.float32)
    h, w = a.shape[:2]
    cs = min(crop_size, h, w)
    rows = [
        ("SKY / TOP 1:1", 0.18, 0.50),
        ("MID / CORE 1:1", 0.42, 0.48),
        ("DETAIL / FG 1:1", 0.78, 0.52),
    ]
    top_bar, row_lbl, gap = 24, 20, 6
    if before01 is None:
        canvas = Image.new("RGB", (cs * len(rows) + gap * (len(rows) - 1), top_bar + cs), (16, 18, 22))
        dr = ImageDraw.Draw(canvas)
        for i, (label, ry, rx) in enumerate(rows):
            x_dst = i * (cs + gap)
            dr.text((x_dst + 6, 5), label, fill=(180, 215, 240))
            ay0 = max(0, min(h - cs, int(ry * h) - cs // 2))
            ax0 = max(0, min(w - cs, int(rx * w) - cs // 2))
            im_a = Image.fromarray(np.clip(a[ay0 : ay0 + cs, ax0 : ax0 + cs] * 255.0 + 0.5, 0, 255).astype(np.uint8))
            canvas.paste(im_a, (x_dst, top_bar))
        canvas.save(str(out_path), format="JPEG", quality=95, subsampling=0)
        return out_path

    b = np.clip(before01, 0.0, 1.0).astype(np.float32)
    cs = min(cs, b.shape[0], b.shape[1])
    bh, bw = b.shape[:2]
    canvas = Image.new("RGB", (cs * 2 + gap, top_bar + len(rows) * (row_lbl + cs + gap)), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 5), "BEFORE (1:1 NATIVE)", fill=(225, 228, 235))
    dr.text((cs + gap + 8, 5), "AFTER (1:1 NATIVE)", fill=(120, 240, 175))
    for i, (label, ry, rx) in enumerate(rows):
        y_dst = top_bar + i * (row_lbl + cs + gap)
        dr.text((8, y_dst + 2), label, fill=(180, 195, 220))
        by0 = max(0, min(bh - cs, int(ry * bh) - cs // 2))
        bx0 = max(0, min(bw - cs, int(rx * bw) - cs // 2))
        ay0 = max(0, min(h - cs, int(ry * h) - cs // 2))
        ax0 = max(0, min(w - cs, int(rx * w) - cs // 2))
        im_b = Image.fromarray(np.clip(b[by0 : by0 + cs, bx0 : bx0 + cs] * 255.0 + 0.5, 0, 255).astype(np.uint8))
        im_a = Image.fromarray(np.clip(a[ay0 : ay0 + cs, ax0 : ax0 + cs] * 255.0 + 0.5, 0, 255).astype(np.uint8))
        canvas.paste(im_b, (0, y_dst + row_lbl))
        canvas.paste(im_a, (cs + gap, y_dst + row_lbl))
    canvas.save(str(out_path), format="JPEG", quality=95, subsampling=0)
    return out_path


def compute_telemetry(
    img01: np.ndarray,
    is_linear: bool = False,
    sky_mask: Optional[np.ndarray] = None,
    horizon_conf: float = 0.0,
) -> Dict[str, Any]:
    """Compute photographic telemetry including Adams 11-zone distribution and region balance."""
    h0, w0 = img01.shape[:2]
    ds = max(1, max(h0, w0) // 1024)
    small = img01[::ds, ::ds]
    disp = display_image(small, is_linear)
    lum = luma(disp)
    pcts = np.percentile(lum, [1, 5, 25, 50, 75, 95, 99]).round(4).tolist()

    r_med, g_med, b_med = [float(np.median(disp[..., c])) for c in range(3)]
    h, w = lum.shape
    cy, cx = max(8, h // 10), max(8, w // 10)
    corners = [
        float(np.median(lum[:cy, :cx])),
        float(np.median(lum[:cy, -cx:])),
        float(np.median(lum[-cy:, :cx])),
        float(np.median(lum[-cy:, -cx:])),
    ]

    # Adams 11-zone distribution (Zone 0..10 across [0, 1])
    edges = np.linspace(0.0, 1.0, 12)
    hist, _ = np.histogram(lum, bins=edges)
    zone_pct = (hist / max(1, lum.size) * 100.0).round(1).tolist()
    adams = {f"Z{i}": zone_pct[i] for i in range(11)}

    stride = max(1, min(h, w) // 512)
    ls = lum[::stride, ::stride]
    hf = np.abs(ls[1:, :-1] - ls[:-1, :-1]) + np.abs(ls[:-1, 1:] - ls[:-1, :-1])
    sh_mask = ls[:-1, :-1] <= np.percentile(ls, 40)
    noise_proxy = float(np.median(hf[sh_mask])) if np.any(sh_mask) else 0.0

    mx, mn = np.max(disp, axis=-1), np.min(disp, axis=-1)
    sat_map = (mx - mn) / (mx + 1e-6)
    hi_bright = lum >= np.percentile(lum, 85)
    hi_sat_mean = round(float(np.mean(sat_map[hi_bright])), 3) if np.any(hi_bright) else 0.0
    p01, p99 = max(1e-4, pcts[0]), max(1e-4, pcts[6])
    dr_stops = round(math.log2(p99 / p01), 2)

    def _zone_cast(mask: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
        if int(np.sum(mask)) < 30:
            return None, None
        zr, zg, zb = [float(np.median(disp[..., c][mask])) for c in range(3)]
        return round(zr / (zg + 1e-6), 3), round(zb / (zg + 1e-6), 3)

    sh_rg, sh_bg = _zone_cast(lum < 0.20)
    mid_rg, mid_bg = _zone_cast((lum >= 0.25) & (lum <= 0.65))
    hi_rg, hi_bg = _zone_cast(lum > 0.70)

    out: Dict[str, Any] = {
        "is_linear": bool(is_linear),
        "lum_pct": dict(zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], pcts, strict=True)),
        "lum_std": round(float(np.std(lum)), 4),
        "dynamic_range_stops": dr_stops,
        "shadow_crush_pct": round(float(np.mean(lum < 0.02) * 100.0), 2),
        "highlight_clip_pct": round(float(np.mean(lum > 0.98) * 100.0), 2),
        "rg_ratio": round(r_med / (g_med + 1e-6), 3),
        "bg_ratio": round(b_med / (g_med + 1e-6), 3),
        "sh_cast": {"rg": sh_rg, "bg": sh_bg},
        "mid_cast": {"rg": mid_rg, "bg": mid_bg},
        "hi_cast": {"rg": hi_rg, "bg": hi_bg},
        "hi_sat_mean": hi_sat_mean,
        "corner_spread": round(max(corners) - min(corners), 4),
        "shadow_noise_proxy": round(noise_proxy, 4),
        "sat_mean": round(float(np.mean(sat_map)), 3),
        "adams_zones_pct": adams,
        "native_1to1": compute_native_1to1_metrics(display_image(img01, is_linear)),
    }

    if sky_mask is not None and sky_mask.shape[:2] == (h0, w0):
        sm_s = sky_mask[::ds, ::ds]
        sm = sm_s > 0.6
        fm = sm_s < 0.4
        out["sky_mask_active"] = True
        out["horizon_confidence"] = round(float(horizon_conf), 2)
        if np.any(sm):
            out["sky_p50"] = round(float(np.median(lum[sm])), 4)
            sr_arr, sg_arr, sb_arr = disp[..., 0][sm], disp[..., 1][sm], disp[..., 2][sm]
            sr, sg, sb = float(np.median(sr_arr)), float(np.median(sg_arr)), float(np.median(sb_arr))
            out["sky_rg"] = round(sr / (sg + 1e-6), 3)
            out["sky_bg"] = round(sb / (sg + 1e-6), 3)
            out["sky_rb_spread"] = round(float(np.percentile(sr_arr - sb_arr, 90) - np.percentile(sr_arr - sb_arr, 10)), 4)
            out["sky_gm_spread"] = round(
                float(np.percentile(sg_arr - 0.5 * (sr_arr + sb_arr), 90) - np.percentile(sg_arr - 0.5 * (sr_arr + sb_arr), 10)),
                4,
            )
        if np.any(fm):
            out["fg_p50"] = round(float(np.median(lum[fm])), 4)
            out["fg_crush_pct"] = round(float(np.mean(lum[fm] < 0.02) * 100.0), 2)
            fr, fg_, fb = [float(np.median(disp[..., c][fm])) for c in range(3)]
            out["fg_rg"] = round(fr / (fg_ + 1e-6), 3)
            out["fg_bg"] = round(fb / (fg_ + 1e-6), 3)
    return out


def _draw_histogram(draw: ImageDraw.ImageDraw, disp: np.ndarray, x0: int, y0: int, w: int, h: int) -> None:
    """Draw normalized R/G/B + luminance histogram inside (x0, y0, x0+w, y0+h)."""
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(16, 18, 22), outline=(45, 48, 56))
    bins = 64
    lum = luma(disp)
    l_hist, _ = np.histogram(lum, bins=bins, range=(0.0, 1.0))
    ch_hists = [np.histogram(disp[..., c], bins=bins, range=(0.0, 1.0))[0] for c in range(3)]
    peak = max(1, int(max(l_hist.max(), *(ch.max() for ch in ch_hists))))

    # Subtle filled luminance curve
    pts_l = [(x0, y0 + h - 1)]
    for i, val in enumerate(l_hist):
        px = x0 + int((i + 0.5) / bins * w)
        py = y0 + h - 2 - int((val / peak) * (h - 6))
        pts_l.append((px, py))
    pts_l.append((x0 + w, y0 + h - 1))
    draw.polygon(pts_l, fill=(58, 62, 72))

    colors = [(235, 90, 90), (95, 220, 120), (100, 155, 245)]
    for c, col in enumerate(colors):
        pts = []
        for i, val in enumerate(ch_hists[c]):
            px = x0 + int((i + 0.5) / bins * w)
            py = y0 + h - 2 - int((val / peak) * (h - 6))
            pts.append((px, py))
        if len(pts) > 1:
            draw.line(pts, fill=col, width=1)


def make_contact_sheet(
    before01: np.ndarray,
    before_lin: bool,
    after01: np.ndarray,
    after_lin: bool,
    out_path: Path,
    panel_max: int = 760,
) -> None:
    """Create a labeled BEFORE | AFTER visual comparison sheet with per-panel RGB histograms."""
    b_disp = display_image(before01, before_lin)
    a_disp = display_image(after01, after_lin)
    b_im = Image.fromarray(np.clip(b_disp * 255.0 + 0.5, 0, 255).astype(np.uint8))
    a_im = Image.fromarray(np.clip(a_disp * 255.0 + 0.5, 0, 255).astype(np.uint8))
    b_im.thumbnail((panel_max, panel_max), Image.Resampling.LANCZOS)
    a_im.thumbnail((panel_max, panel_max), Image.Resampling.LANCZOS)

    top_bar, hist_h, gap = 24, 54, 8
    total_w = b_im.width + a_im.width + gap
    img_h = max(b_im.height, a_im.height)
    sheet = Image.new("RGB", (total_w, top_bar + img_h + hist_h + 8), (20, 22, 26))
    sheet.paste(b_im, (0, top_bar))
    sheet.paste(a_im, (b_im.width + gap, top_bar))

    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "BEFORE", fill=(220, 220, 225))
    draw.text((b_im.width + gap + 8, 6), "AFTER", fill=(120, 240, 165))
    hy = top_bar + img_h + 4
    _draw_histogram(draw, b_disp, 2, hy, b_im.width - 4, hist_h)
    _draw_histogram(draw, a_disp, b_im.width + gap + 2, hy, a_im.width - 4, hist_h)
    sheet.save(str(out_path), format="JPEG", quality=92)


def make_probe_strip(
    img01: np.ndarray,
    is_linear: bool,
    out_path: Path,
    high_boost_ev: float = 2.5,
    panel_max: int = 480,
) -> Path:
    """
    Create a diagnostic exposure-probe strip (-1.5 EV | 0 EV Neutral | +Shadow/Night Probe)
    so the AI visually sees highlight reserve AND hidden shadow/foreground detail without
    any hardcoded RAW settings being baked into the recipe.
    """
    disp = display_image(img01, is_linear)
    low = np.clip(disp * (2.0 ** -1.5), 0.0, 1.0)
    hi = np.clip(disp * (2.0 ** float(np.clip(high_boost_ev, 1.2, 4.5))), 0.0, 1.0)
    panels = [
        ("-1.5 EV (Highlights)", low),
        ("0 EV (Neutral RAW)", disp),
        (f"+{high_boost_ev:.1f} EV (Shadow Probe)", hi),
    ]
    p_ims = []
    for title, arr in panels:
        im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        im.thumbnail((panel_max, panel_max), Image.Resampling.LANCZOS)
        p_ims.append((title, arr, im))
    top_bar, hist_h, gap = 24, 48, 8
    total_w = sum(im.width for _, _, im in p_ims) + gap * (len(p_ims) - 1)
    img_h = max(im.height for _, _, im in p_ims)
    sheet = Image.new("RGB", (total_w, top_bar + img_h + hist_h + 8), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    x = 0
    for idx, (title, arr, im) in enumerate(p_ims):
        col = (240, 200, 130) if idx == 0 else ((230, 234, 240) if idx == 1 else (130, 225, 255))
        draw.text((x + 6, 5), title, fill=col)
        sheet.paste(im, (x, top_bar))
        _draw_histogram(draw, arr, x + 2, top_bar + img_h + 4, im.width - 4, hist_h)
        x += im.width + gap
    sheet.save(str(out_path), format="JPEG", quality=92)
    return out_path


def check_guardrails(
    before_stats: Dict[str, Any],
    after_stats: Dict[str, Any],
    after_img: np.ndarray,
    mode: str,
    cfg: Dict[str, Any],
) -> Tuple[bool, str]:
    """Catch numerical NaNs, collapsed contrast, severe clipping, or sudden total-black crush."""
    if not np.all(np.isfinite(after_img)):
        return False, "Non-finite pixels (NaN/Inf)"
    if after_stats["lum_std"] < 0.004:
        return False, f"Collapsed contrast (lum_std={after_stats['lum_std']})"

    g = cfg.get("guardrails", {})
    max_clip = float(g.get("astro_max_clip_pct" if mode == "deep_sky" else "normal_max_clip_pct", 3.5))
    max_clip_jump = float(g.get("normal_max_clip_jump_pct", 2.0))
    max_crush_jump = float(g.get("max_crush_jump_pct", 12.0))
    max_total_crush = float(g.get("max_total_crush_pct", 92.0))

    if after_stats["highlight_clip_pct"] > max_clip and after_stats["highlight_clip_pct"] > before_stats["highlight_clip_pct"] + 0.5:
        return False, f"Highlight clipping {after_stats['highlight_clip_pct']}% > {max_clip}%"
    if mode != "deep_sky" and (after_stats["highlight_clip_pct"] - before_stats["highlight_clip_pct"]) > max_clip_jump:
        return False, f"Highlight clipping jumped +{after_stats['highlight_clip_pct'] - before_stats['highlight_clip_pct']:.2f}%"
    if after_stats["shadow_crush_pct"] > max_total_crush and before_stats["shadow_crush_pct"] < 85.0:
        return False, f"Frame crushed to near-black ({after_stats['shadow_crush_pct']}%)"
    if mode == "nightscape" and "fg_crush_pct" in after_stats and "fg_crush_pct" in before_stats:
        fg_jump = after_stats["fg_crush_pct"] - before_stats["fg_crush_pct"]
        if fg_jump > max(20.0, max_crush_jump + 8.0) and after_stats["fg_p50"] < before_stats["fg_p50"] * 0.65:
            return False, f"Nightscape foreground crush jumped +{fg_jump:.1f}% while fg_p50 dropped"
    elif (
        after_stats["shadow_crush_pct"] - before_stats["shadow_crush_pct"] > max_crush_jump
        and after_stats["lum_pct"]["p50"] < before_stats["lum_pct"]["p50"] * 0.75
    ):
        return False, f"Shadow crush jumped +{after_stats['shadow_crush_pct'] - before_stats['shadow_crush_pct']:.1f}% while median dropped"

    # Native 1:1 adjacent-pixel quality guardrails (catches chroma confetti, flat-sky grain spikes, & star obliteration!)
    bn = before_stats.get("native_1to1") or {}
    an = after_stats.get("native_1to1") or {}
    b_shape = bn.get("shape") or [0, 0]
    if bn and an and max(b_shape) >= 900:
        for zone in ("sky", "mid"):
            bz, az = bn.get(zone) or {}, an.get(zone) or {}
            if not bz or not az:
                continue
            bc, ac = float(bz.get("hf_chroma", 0.0)), float(az.get("hf_chroma", 0.0))
            if ac > max(2.2, bc * 2.5) and (ac - bc) > 1.2:
                return False, f"Native 1:1 chroma noise spiked in {zone} ({bc:.2f} -> {ac:.2f})"
        bs, as_ = bn.get("sky") or {}, an.get("sky") or {}
        if bs and as_:
            bl, al = float(bs.get("hf_luma", 0.0)), float(as_.get("hf_luma", 0.0))
            if mode == "normal" and al > max(3.5, bl * 3.0) and (al - bl) > 2.2:
                return False, f"Native 1:1 flat-sky grain spiked ({bl:.2f} -> {al:.2f})"
            if mode == "nightscape":
                bp999, ap999 = float(bs.get("p999", 0.0)), float(as_.get("p999", 0.0))
                if bp999 > 0.35 and ap999 < bp999 * 0.55 and al < bl * 0.45:
                    return False, f"Nightscape stars collapsed/smeared (p99.9 {bp999:.3f}->{ap999:.3f}, hf_luma {bl:.2f}->{al:.2f})"
    return True, "OK"
