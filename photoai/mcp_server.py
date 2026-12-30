"""Unified MCP Server (`photo_tools`) for Antigravity and MCP clients."""

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photoai.layers import analyze_spatial_zones, normalize_layer  # noqa: E402
from photoai.image_io import display_image, save_jpg  # noqa: E402
from photoai.session import PhotoSession  # noqa: E402

try:
    from mcp.server.mcpserver import Image as McpImage, MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer, Image as McpImage  # type: ignore

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--backend", default="antigravity")
_parser.add_argument("--no-images", action="store_true", help="Omit inline McpImage blocks (for clients like Continue v2.0.0 that reject MCP image items)")
_args, _ = _parser.parse_known_args()
BACKEND = "".join(c for c in _args.backend if c.isalnum() or c in "_-").lower() or "antigravity"
NO_IMAGES = bool(_args.no_images)

mcp = MCPServer("photo_tools")


def _png_bytes(path: str, max_side: int = 1120) -> bytes:
    with PILImage.open(path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), PILImage.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def _reply(res: dict, img_key: str = "compare"):
    out = [json.dumps(res, indent=2)]
    if not NO_IMAGES:
        img_p = res.get(img_key) or res.get("preview") or res.get("final_jpg")
        if img_p and Path(img_p).exists():
            out.append(McpImage(data=_png_bytes(img_p), format="png"))
    return out


@mcp.tool()
def photo_open(path: str, mode: str = "auto", is_stack: bool = False):
    """
    Open a photo (RAW .dng/.arw/.nef/.cr2, FITS, TIFF, JPG, PNG) into a non-destructive session.
    mode: 'auto' | 'normal' | 'nightscape' | 'deep_sky'.
    is_stack: set True ONLY when the user confirms the astro input is a stacked integration (default False = single frame!).
    RAW files decode cleanly via RawTherapee 5.13 (matched Adobe Standard `.dcp`, `ProPhoto`, and disposable
    `AsShotNeutral` patch) with ZERO fixed/hardcoded editing values (ev=0, black=0, contrast=0, sharpen=0, denoise=0).
    Returns raw_backend, telemetry (incl. native_1to1), dng_iso/exposure_s/noise_profile/baseline_ev,
    detail_crops_1to1, zeroed current_rt_params, and diagnostic 3-panel probe_strip.
    """
    _, res = PhotoSession.open(path, backend=BACKEND, mode=mode, is_stack=is_stack)
    return _reply(res, "probe_strip")


@mcp.tool()
def photo_inspect(session: str):
    """Inspect current recipe parameters, telemetry, and preview image for a session."""
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.inspect(), "preview")


@mcp.tool()
def photo_set_raw(
    session: str,
    ev: Optional[float] = None,
    highlights: Optional[int] = None,
    shadows: Optional[int] = None,
    highlight_compr: Optional[int] = None,
    shadow_compr: Optional[int] = None,
    contrast: Optional[int] = None,
    brightness: Optional[int] = None,
    black: Optional[int] = None,
    temp_shift: Optional[int] = None,
    tint_shift: Optional[float] = None,
    vibrance: Optional[int] = None,
    saturation: Optional[int] = None,
    local_contrast: Optional[float] = None,
    epd_strength: Optional[float] = None,
    dehaze: Optional[int] = None,
    luma_denoise: Optional[int] = None,
    chroma_denoise: Optional[int] = None,
    impulse_denoise: Optional[int] = None,
    sharpen: Optional[int] = None,
    capture_sharpen: Optional[bool] = None,
    demosaic_method: Optional[str] = None,
    green_eq: Optional[int] = None,
    vignette: Optional[int] = None,
    auto_exposure: Optional[bool] = None,
    histogram_matching: Optional[bool] = None,
    curve_mode: Optional[str] = None,
    wb_mode: Optional[str] = None,
):
    """
    Set ABSOLUTE non-destructive RAW develop parameters (normal & nightscape) and inspect BEFORE | AFTER + 1:1 crops.
    On RawTherapee 5.13: black & shadow_compr run in float32, green_eq maps to GreenEqThreshold.
    Native 1:1 guardrails reject chroma confetti & flat-sky grain spikes.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    updates = {k: v for k, v in locals().items() if k not in {"session", "sess"} and v is not None}
    return _reply(sess.set_raw(updates), "compare")


@mcp.tool()
def photo_tone_eq(
    session: str,
    blacks: float = 0.0,
    shadows: float = 0.0,
    midtones: float = 0.0,
    highlights: float = 0.0,
):
    """
    Edge-preserving Guided Tone Equalizer (zero horizon/tree halos!). Adjusts brightness in EV (-1.5..+1.5)
    across tonal zones: blacks (~0.05), shadows (~0.22), midtones (~0.50), highlights (~0.85).
    Prefer this over 'sky'/'foreground' masks when lifting dark foregrounds or recovering bright skies.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "tone_eq", "blacks": blacks, "shadows": shadows, "midtones": midtones, "highlights": highlights}
    return _reply(sess.add_local_op(op, f"tone_eq blk={blacks:+.2f} shd={shadows:+.2f} mid={midtones:+.2f} hi={highlights:+.2f}"), "compare")


@mcp.tool()
def photo_local_adjust(
    session: str,
    region: str = "foreground",
    ev: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    contrast: float = 0.0,
    temp_shift: float = 0.0,
    tint_shift: float = 0.0,
    saturation: float = 0.0,
    dehaze: float = 0.0,
    chroma_denoise: float = 0.0,
    cx: float = 0.5,
    cy: float = 0.5,
    rx: float = 0.35,
    ry: float = 0.35,
    feather: float = 0.35,
    invert: bool = False,
    x0: float = 0.5,
    y0: float = 0.0,
    x1: float = 0.5,
    y1: float = 0.6,
):
    """
    Apply a localized non-destructive adjustment to a specific visual region.
    region: 'sky' | 'foreground' | 'horizon' | 'shadows' | 'highlights' | 'radial' | 'linear_grad'.
    ev [-1.5..1.5], shadows [-0.4..0.6], highlights [-0.6..0.4], contrast [-0.4..0.6],
    temp_shift/tint_shift [-0.35..0.35], saturation [-0.6..0.6], dehaze [0..0.45], chroma_denoise [0..4].
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {
        "kind": "local_adjust",
        "region": region,
        "ev": ev,
        "shadows": shadows,
        "highlights": highlights,
        "contrast": contrast,
        "temp_shift": temp_shift,
        "tint_shift": tint_shift,
        "saturation": saturation,
        "dehaze": dehaze,
        "chroma_denoise": chroma_denoise,
        "cx": cx,
        "cy": cy,
        "rx": rx,
        "ry": ry,
        "feather": feather,
        "invert": invert,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
    }
    return _reply(sess.add_local_op(op, f"local:{region} ev={ev:+.2f} sh={shadows:+.2f} hi={highlights:+.2f}"), "compare")


@mcp.tool()
def photo_analyze_zones(session: str):
    """
    Analyze the current photo into a 4x4 luminance/clipping grid, connected-component hotspot boxes
    (blown highlights), dark shadow pockets, and astro skyglow dome metrics.
    Returns compact JSON metrics plus a labeled overlay image (`h1..h4` red, `s1..s3` cyan).
    """
    sess = PhotoSession.resolve(session, BACKEND)
    cur_img, is_lin, sky_mask, _ = sess.render_current(full_res=False)
    disp = display_image(cur_img, is_lin)
    analysis = analyze_spatial_zones(disp, mode=sess.recipe["mode"], sky_mask=sky_mask)
    ov_path = sess.sdir / "zones_overlay.jpg"
    save_jpg(analysis.pop("overlay"), ov_path, max_side=720, quality=90)
    analysis["overlay_path"] = str(ov_path)
    return _reply(analysis, "overlay_path")


@mcp.tool()
def photo_apply_layer(
    session: str,
    name: str = "local_layer",
    mask: Optional[Dict[str, Any]] = None,
    ev: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
    contrast: float = 0.0,
    clarity: float = 0.0,
    dehaze: float = 0.0,
    temp_shift: float = 0.0,
    tint_shift: float = 0.0,
    saturation: float = 0.0,
    sky_glow_clean: float = 0.0,
    chroma_nr: float = 0.0,
    blend_mode: str = "luminosity",
    opacity: float = 1.0,
):
    """
    Apply a non-destructive linear-light masked Layer onto the photo session.
    mask supports kind='all'|'sky'|'foreground'|'horizon'|'radial'|'linear_grad'|'lum_range'|'hsl_range'|'semantic'
    (semantic_class='subject'|'background' uses local u2netp.onnx 4.57 MB via onnxruntime; 'sky'|'foreground'|'horizon'|'snow' use guided masks)
    and compound `submasks` with combine='intersect'|'add'|'subtract' plus guided-filter edge refinement (`refine_guided`).
    blend_mode: 'normal' | 'soft_light' | 'multiply' | 'screen' | 'luminosity'.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    layer = normalize_layer({
        "name": name,
        "mask": mask or {"kind": "lum_range", "lum_lo": 0.72, "lum_hi": 1.0, "feather": 0.14},
        "ops": {
            "ev": ev, "highlights": highlights, "shadows": shadows,
            "contrast": contrast, "clarity": clarity, "dehaze": dehaze,
            "temp_shift": temp_shift, "tint_shift": tint_shift,
            "saturation": saturation, "sky_glow_clean": sky_glow_clean, "chroma_nr": chroma_nr,
        },
        "blend_mode": blend_mode,
        "opacity": opacity,
    })
    return _reply(sess.add_local_op({"kind": "layer", "layer": layer}, f"layer:{layer['name']} ({layer['blend_mode']} @{layer['opacity']})"), "compare")


@mcp.tool()
def photo_hsl_color(
    session: str,
    band: str = "blues",
    hue_shift: float = 0.0,
    sat_delta: float = 0.0,
    lum_delta: float = 0.0,
):
    """
    Selectively shift hue (-30..30 deg), saturation (-0.5..0.5), and luminance (-0.4..0.4) of one color band:
    reds, oranges, yellows, greens, cyans, blues, purples, magentas.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "hsl_color", "band": band, "hue_shift": hue_shift, "sat_delta": sat_delta, "lum_delta": lum_delta}
    return _reply(sess.add_local_op(op, f"hsl:{band} h={hue_shift:+.1f} s={sat_delta:+.2f} l={lum_delta:+.2f}"), "compare")


@mcp.tool()
def photo_color_grade(
    session: str,
    palette: str = "",
    split_strength: float = 0.0,
    balance: float = 0.0,
    filmic_toe: float = 0.0,
    orton_glow: float = 0.0,
    orton_radius: float = 14.0,
    grain: float = 0.0,
    vibrance: float = 0.0,
    color_density: float = 0.0,
):
    """
    Apply subtle pro film finishing: vibrance (-0.5..0.8), subtractive color_density (0..0.6), split-tone palette
    ('cool_shadow_warm_hi', 'warm_shadow_cool_hi', 'teal_orange', 'blue_hour', 'neutral_fade'), filmic_toe, orton_glow, grain.
    For bespoke monochrome/B&W split-tone, bleach_bypass, cross_process, and focal_pop grading + LUTs, use photo_audit_look / photo_create_looks.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    has_grade = any(abs(float(x)) > 1e-4 for x in (split_strength, filmic_toe, orton_glow, grain)) or bool(palette)
    if abs(float(vibrance)) > 1e-4 or abs(float(color_density)) > 1e-4:
        res = sess.add_local_op({"kind": "film_chroma", "vibrance": vibrance, "color_density": color_density}, f"film_chroma vib={vibrance:+.2f} cd={color_density:.2f}")
        if not has_grade:
            return _reply(res, "compare")
    op = {
        "kind": "color_grade",
        "palette": palette,
        "split_strength": split_strength,
        "balance": balance,
        "filmic_toe": filmic_toe,
        "orton_glow": orton_glow,
        "orton_radius": orton_radius,
        "grain": grain,
    }
    return _reply(sess.add_local_op(op, f"grade:{palette or 'custom'} orton={orton_glow:.2f} toe={filmic_toe:+.3f}"), "compare")


@mcp.tool()
def photo_night_sky_stretch(
    session: str,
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
    use_starnet: bool = True,
):
    """
    Expert sky-masked Milky Way pipeline (keeps foreground terrain/tents untouched via sky_mask):
    runs 2D skyglow gradient subtraction down to space_floor, StarNet2 starless separation (use_starnet=True),
    MAD star noise gate (star_sigma_thr), sky-only Cb/Cr chroma denoise (sky_chroma_nr), color-preserving
    arcsinh stretch + runtime dust polish (dust_clarity/dehaze/shadows/midtones/white_boost/contrast),
    green airglow cleanup, core-vs-space split, and crisp star Screen re-blend.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {
        "kind": "night_sky_stretch",
        "bg_subtract": bg_subtract,
        "asinh_strength": asinh_strength,
        "sky_vibrance": sky_vibrance,
        "airglow_clean": airglow_clean,
        "core_warmth": core_warmth,
        "sky_cool": sky_cool,
        "star_scale": star_scale,
        "space_floor": space_floor,
        "star_sigma_thr": star_sigma_thr,
        "sky_chroma_nr": sky_chroma_nr,
        "dust_clarity": dust_clarity,
        "dust_dehaze": dust_dehaze,
        "dust_shadows": dust_shadows,
        "dust_midtones": dust_midtones,
        "dust_white_boost": dust_white_boost,
        "dust_contrast": dust_contrast,
        "use_starnet": use_starnet,
    }
    return _reply(sess.add_local_op(op, f"night_sky_stretch(sub={bg_subtract:.2f}, asinh={asinh_strength:.1f}, starnet={use_starnet})"), "compare")


@mcp.tool()
def photo_heal_spot(session: str, x: float, y: float, radius: float = 0.015):
    """Heal a dust spot, hot pixel, or small blemish at normalized coordinates x,y in [0..1], radius [0.002..0.10]."""
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "heal_spot", "x": x, "y": y, "radius": radius}
    return _reply(sess.add_local_op(op, f"heal ({x:.3f},{y:.3f}) r={radius:.3f}"), "compare")


@mcp.tool()
def photo_crop_rotate(
    session: str,
    angle_deg: float = 0.0,
    left: float = 0.0,
    top: float = 0.0,
    right: float = 1.0,
    bottom: float = 1.0,
):
    """Straighten horizon (angle_deg -45..+45) and/or crop normalized [left, top, right, bottom] in 0..1."""
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "crop_rotate", "angle_deg": angle_deg, "left": left, "top": top, "right": right, "bottom": bottom}
    return _reply(sess.add_local_op(op, f"crop_rotate angle={angle_deg:+.1f} box=({left:.2f},{top:.2f},{right:.2f},{bottom:.2f})"), "compare")


@mcp.tool()
def photo_match_reference(session: str, ref_path: str, strength: float = 0.6):
    """Transfer color & tone mood from a reference photo using Reinhard l-alpha-beta (highlight-protected)."""
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "match_reference", "ref_path": ref_path, "strength": strength}
    return _reply(sess.add_local_op(op, f"match:{Path(ref_path).name} s={strength:.2f}"), "compare")


@mcp.tool()
def photo_calibrate_primaries(
    session: str,
    red_hue: float = 0.0,
    red_sat: float = 0.0,
    green_hue: float = 0.0,
    green_sat: float = 0.0,
    blue_hue: float = 0.0,
    blue_sat: float = 0.0,
):
    """
    Grey-preserving Camera Calibration RGB Primaries (like Lightroom Calibration panel).
    hue in [-45..+45] deg, sat in [-0.6..+0.6]. Keeps pure neutrals/snow white while sculpting teal/orange, pine greens, or golden hues.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {
        "kind": "calibrate_primaries",
        "red_hue": red_hue,
        "red_sat": red_sat,
        "green_hue": green_hue,
        "green_sat": green_sat,
        "blue_hue": blue_hue,
        "blue_sat": blue_sat,
    }
    return _reply(sess.add_local_op(op, f"calibrate rh={red_hue:+.0f} gh={green_hue:+.0f} bh={blue_hue:+.0f}"), "compare")


@mcp.tool()
def photo_tone_curve(
    session: str,
    black_lift: float = 0.0,
    shadows: float = 0.0,
    midtones: float = 0.0,
    highlights: float = 0.0,
    contrast_s: float = 0.0,
    hl_rolloff: float = 0.0,
    white_boost: float = 0.0,
):
    """
    Pro parametric filmic S-curve, tonal exposure sculpting, white-point highlight anchor (`white_boost` 0..0.45 so sunlit peaks & clouds pop crisply),
    matte black lift (+0.01..+0.06) or deep black anchor (-0.01..-0.05), and analog highlight roll-off (0..0.45).
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {
        "kind": "tone_curve",
        "black_lift": black_lift,
        "shadows": shadows,
        "midtones": midtones,
        "highlights": highlights,
        "contrast_s": contrast_s,
        "hl_rolloff": hl_rolloff,
        "white_boost": white_boost,
    }
    return _reply(sess.add_local_op(op, f"tone_curve S={contrast_s:.2f} blk={black_lift:+.3f} wh={white_boost:+.2f} roll={hl_rolloff:.2f}"), "compare")


@mcp.tool()
def photo_color_wheels(
    session: str,
    shadow_hue: float = 0.0,
    shadow_sat: float = 0.0,
    mid_hue: float = 0.0,
    mid_sat: float = 0.0,
    hi_hue: float = 0.0,
    hi_sat: float = 0.0,
    temp: float = 0.0,
    tint: float = 0.0,
):
    """
    3-Way Luminance Color Wheels (0..360 deg hue + sat 0..0.35 for shadows, midtones, highlights) plus creative WB temp/tint [-1..+1].
    Ideal for inventing custom pro LUT color harmonies (e.g. shadow_hue=205 teal + hi_hue=38 amber, or 265 indigo Milky Way).
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {
        "kind": "color_wheels",
        "temp": temp,
        "tint": tint,
        "shadow_hue": shadow_hue,
        "shadow_sat": shadow_sat,
        "mid_hue": mid_hue,
        "mid_sat": mid_sat,
        "hi_hue": hi_hue,
        "hi_sat": hi_sat,
    }
    return _reply(sess.add_local_op(op, f"wheels sh={shadow_hue:.0f}({shadow_sat:.2f}) hi={hi_hue:.0f}({hi_sat:.2f})"), "compare")


@mcp.tool()
def photo_clarity(
    session: str,
    clarity: float = 0.0,
    dehaze: float = 0.0,
    sky_only: bool = False,
    star_protect: bool = False,
):
    """
    Guided-filter local structure/clarity (-0.35..+0.65) and atmospheric dehaze (0..0.45) with zero ridge halos.
    Use sky_only=True, star_protect=True to pop Milky Way dust bands cleanly without bloating pinpoint stars.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "clarity", "clarity": clarity, "dehaze": dehaze, "sky_only": sky_only, "star_protect": star_protect}
    return _reply(sess.add_local_op(op, f"clarity={clarity:+.2f} dehaze={dehaze:.2f}"), "compare")


@mcp.tool()
def photo_apply_lut(session: str, lut_path: str, strength: float = 0.85):
    """Apply an Adobe/DaVinci 3D .cube LUT file onto the current session with adjustable blend strength (0..1)."""
    sess = PhotoSession.resolve(session, BACKEND)
    op = {"kind": "apply_lut", "lut_path": lut_path, "strength": strength}
    return _reply(sess.add_local_op(op, f"lut:{Path(lut_path).name} s={strength:.2f}"), "compare")


@mcp.tool()
def photo_export_lut(session: str, out_path: str = "", title: str = ""):
    """Bake the current session's color grading transforms into a reusable 33x33x33 .cube 3D LUT file."""
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.export_lut(out_path=out_path, title=title), "preview")


@mcp.tool()
def photo_sample_directions(
    session: str,
    count: int = 4,
    exclude_tags: Optional[List[str]] = None,
    include_editorial: bool = True,
):
    """
    Randomly sample N unrepeated creative look directions from the randomized deck (covering refined color editorial,
    B&W/monochrome split-tones with optical filters, classic film stocks, bold experimental bleach-bypass/cross-process, and astro moods).
    Pass exclude_tags with already-tried or rejected look direction tags when rolling fresh replacements.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    res = sess.sample_directions(count=count, exclude_tags=exclude_tags, include_editorial=include_editorial)
    return [json.dumps(res, indent=2)]


@mcp.tool()
def photo_audit_look(
    session: str,
    look: Dict[str, Any],
    index: int = 1,
    kept_looks: Optional[List[Dict[str, Any]]] = None,
):
    """
    Render a high-resolution (760px+) side-by-side audit comparison (`FOUNDATION | AUDIT: <Look Name>`) plus guardrail checks
    and color-distance uniqueness (`min_distance_to_others`, `too_similar`) against kept_looks.
    Use this per look to inspect whether the grade destroys subject focus (vignette distraction, halo/blur, muddy tint)
    or degrades quality (crushed foreground, shadow chroma noise, blown highlights, muddy B&W). If degraded, reject it,
    draw a fresh direction via photo_sample_directions(exclude_tags=...), and create a replacement look.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.audit_look_candidate(look, index=index, kept_specs=kept_looks), "audit_sheet")


@mcp.tool()
def photo_create_looks(session: str, looks: List[Dict[str, Any]], finalize: bool = False):
    """
    Render N bespoke creative color-graded & monochrome LUT look variants onto the current foundation.
    Each look dict may contain: name, style_note, temp, tint, red_hue, red_sat, green_hue, green_sat,
    blue_hue, blue_sat, black_lift, shadows, midtones, highlights, contrast_s, hl_rolloff,
    shadow_hue, shadow_sat, mid_hue, mid_sat, hi_hue, hi_sat, clarity, sky_only_clarity,
    star_protect, sky_ev, dehaze, halation_glow, grain, vignette, monochrome (bool), bw_filter
    ('neutral'|'yellow'|'orange'|'red'|'green'|'blue'|'infrared'), bleach_bypass (0..0.75),
    cross_process (0..0.75), focal_pop (-0.4..+0.4), focal_cx, focal_cy, hsl (list of {band, hue_shift, sat_delta, lum_delta}).
    Workflow: audit individual candidates via photo_audit_look (removing & redoing weak/noisy/unfocused ones),
    then call finalize=True to export full native-resolution quality=98 JPG, 16-bit TIFF, 33x33x33 .cube LUT per look, and looks_gallery.html.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.create_looks(looks, finalize=finalize), "looks_sheet")


@mcp.tool()
def photo_astro_process(
    session: str,
    tool: str = "siril_ght",
    arg1: float = 4.0,
    arg2: float = 3.5,
    mode: str = "human",
):
    """
    Deep-sky astro linear tools via Siril 1.4.6 & StarNet2 (auto-unloads Ollama VRAM before StarNet2):
    tool: 'siril_fixbanding' | 'siril_rmgreen' | 'siril_autoghs' | 'siril_ght' | 'siril_asinh' | 'starnet_stretch' | 'siril_clahe'.
    """
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.astro_process(tool, arg1, arg2, mode), "compare")


@mcp.tool()
def photo_undo(session: str):
    """Undo the last edit step non-destructively."""
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.undo(), "preview")


@mcp.tool()
def photo_redo(session: str):
    """Redo the most recently undone edit step."""
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.redo(), "preview")


@mcp.tool()
def photo_save(session: str, output_dir: str = ""):
    """Render full native-resolution quality=98 final.jpg, 16-bit final_16bit.tif, recipe.pp3, final.fits (if deep-sky), and report.html."""
    sess = PhotoSession.resolve(session, BACKEND)
    return _reply(sess.save(output_dir), "final_jpg")


if __name__ == "__main__":
    mcp.run()
