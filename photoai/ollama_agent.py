"""Standalone closed-loop Ollama Vision + Pro Colorist & Multi-Look LUT Agent."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .config import default_tool_paths, load_config, unload_ollama
from .image_io import FITS_EXTS, RASTER_EXTS, RAW_EXTS, is_fits_file
from .llm_client import apply_provider_overrides, chat_json, resolve_provider
from .session import PhotoSession

SUPPORTED_EXTS = RAW_EXTS | FITS_EXTS | RASTER_EXTS

OLLAMA_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "photo_tone_eq",
            "description": (
                "Edge-preserving Guided Filter Tone Equalizer (ZERO horizon/tree halos!). "
                "Adjusts brightness in EV (-1.5 to +1.5) across blacks, shadows, midtones, and highlights. "
                "Use FIRST to open dark foreground tents/mountains cleanly without haloing ridges."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "blacks": {"type": "number", "description": "Deepest blacks EV (-1.5 to +1.5)"},
                    "shadows": {"type": "number", "description": "Shadows EV (-1.5 to +1.5)"},
                    "midtones": {"type": "number", "description": "Midtones EV (-1.2 to +1.2)"},
                    "highlights": {"type": "number", "description": "Highlights/bright sky EV (-1.5 to +1.2)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_local_adjust",
            "description": (
                "Adjust one visual region selectively without altering the rest of the frame. "
                "Use region='linear_grad' (y0=0.0, y1=0.55) to deepen bright upper skies while preserving sunset horizon, "
                "or region='foreground'/'sky'/'horizon'/'radial'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {
                        "type": "string",
                        "enum": ["sky", "foreground", "horizon", "shadows", "highlights", "radial", "linear_grad"],
                    },
                    "ev": {"type": "number"},
                    "shadows": {"type": "number"},
                    "highlights": {"type": "number"},
                    "contrast": {"type": "number"},
                    "temp_shift": {"type": "number"},
                    "tint_shift": {"type": "number"},
                    "saturation": {"type": "number"},
                    "dehaze": {"type": "number"},
                    "cx": {"type": "number"},
                    "cy": {"type": "number"},
                    "rx": {"type": "number"},
                    "ry": {"type": "number"},
                    "x0": {"type": "number"},
                    "y0": {"type": "number"},
                    "x1": {"type": "number"},
                    "y1": {"type": "number"},
                },
                "required": ["region"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_calibrate_primaries",
            "description": (
                "Grey-preserving Camera Calibration RGB Primaries (Lightroom Calibration panel). "
                "Transforms hue (-45..+45 deg) and sat (-0.6..+0.6) of Red/Green/Blue primaries while keeping pure white snow and grey rocks strictly neutral! "
                "Key for authentic Teal-Orange, Moody Alpine Pine (green_hue=+15, blue_hue=-15), Kodak Gold, or Cosmic Astro harmony."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "red_hue": {"type": "number"},
                    "red_sat": {"type": "number"},
                    "green_hue": {"type": "number"},
                    "green_sat": {"type": "number"},
                    "blue_hue": {"type": "number"},
                    "blue_sat": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_tone_curve",
            "description": (
                "Pro parametric filmic S-curve, tonal sculpting, matte cinema black lift (+0.01..+0.05) or deep black anchor (-0.01..-0.05), "
                "and analog highlight roll-off (0..0.40) so bright snow and sunsets keep rich texture without digital clipping."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "black_lift": {"type": "number", "description": "Matte lift (+) or deep black point (-), -0.06 to +0.07"},
                    "shadows": {"type": "number"},
                    "midtones": {"type": "number"},
                    "highlights": {"type": "number"},
                    "contrast_s": {"type": "number", "description": "Filmic S-curve punch 0.0 to 0.60"},
                    "hl_rolloff": {"type": "number", "description": "Analog highlight shoulder 0.0 to 0.40"},
                    "white_boost": {"type": "number", "description": "White-point highlight anchor -0.25..0.45 lifting sunlit peaks smoothly without clipping"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_color_wheels",
            "description": (
                "3-Way Luminance Color Wheels (0..360 deg hue + sat 0..0.35 separately for shadows, midtones, highlights) plus WB temp/tint (-1..+1). "
                "Hue wheel (deg): 0=Red, 35=Amber, 90=Yellow-Green, 150=Emerald, 195=Cyan-Teal, 230=Cobalt, 275=Violet, 325=Rose."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "temp": {"type": "number", "description": "Creative WB temp shift (-1.0 cool to +1.0 warm)"},
                    "tint": {"type": "number", "description": "Creative WB tint (-1.0 green to +1.0 magenta)"},
                    "shadow_hue": {"type": "number"},
                    "shadow_sat": {"type": "number"},
                    "mid_hue": {"type": "number"},
                    "mid_sat": {"type": "number"},
                    "hi_hue": {"type": "number"},
                    "hi_sat": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_clarity",
            "description": (
                "Guided-filter local structure/clarity (-0.35..+0.60) and atmospheric dehaze (0..0.45) with zero halos. "
                "Useful for rock/snow/cloud texture, or sky_only=True, star_protect=True on night sky detail."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "clarity": {"type": "number"},
                    "dehaze": {"type": "number"},
                    "sky_only": {"type": "boolean"},
                    "star_protect": {"type": "boolean"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_hsl_color",
            "description": "Selectively adjust hue (-30..+30 deg), saturation (-0.5..+0.5), or luminance (-0.4..+0.4) of one color band.",
            "parameters": {
                "type": "object",
                "properties": {
                    "band": {
                        "type": "string",
                        "enum": ["reds", "oranges", "yellows", "greens", "cyans", "blues", "purples", "magentas"],
                    },
                    "hue_shift": {"type": "number"},
                    "sat_delta": {"type": "number"},
                    "lum_delta": {"type": "number"},
                },
                "required": ["band"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_color_grade",
            "description": "Apply subtle highlight glow/halation, organic film grain, or edge vignette.",
            "parameters": {
                "type": "object",
                "properties": {
                    "palette": {
                        "type": "string",
                        "enum": ["", "cool_shadow_warm_hi", "warm_shadow_cool_hi", "teal_orange", "blue_hour", "neutral_fade"],
                    },
                    "split_strength": {"type": "number"},
                    "filmic_toe": {"type": "number"},
                    "orton_glow": {"type": "number", "description": "Highlight bloom / halation (0.0 to 0.22)"},
                    "grain": {"type": "number", "description": "Organic micro film grain (0.0 to 0.02)"},
                    "vignette": {"type": "number", "description": "Soft edge vignette (-0.35 to +0.15; negative darkens corners)"},
                    "vibrance": {"type": "number", "description": "Grey-neutral vibrance (-0.5 to +0.8) boosting muted color richness without clipping"},
                    "color_density": {"type": "number", "description": "Subtractive film dye density (0.0 to 0.6) giving saturated colors rich analog depth while keeping whites crisp"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_night_sky_stretch",
            "description": (
                "Sky-only Milky Way processing via sky_mask (foreground terrain/tents remain untouched!): fits smooth 2D skyglow "
                "gradient + StarNet2 starless nebula separation, runs color-preserving arcsinh dust stretch, cleans green airglow, "
                "boosts multi-hue galactic dust vs deep indigo space, and screens back crisp pinpoint full-res stars."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bg_subtract": {"type": "number", "description": "2D skyglow subtraction fraction (0.35..0.90)"},
                    "asinh_strength": {"type": "number", "description": "Color-preserving arcsinh stretch on starless clouds (2.0..8.5)"},
                    "sky_vibrance": {"type": "number", "description": "Sky/nebula vibrance boost (0.20..0.75)"},
                    "airglow_clean": {"type": "number", "description": "Green horizon airglow suppression (0.0..0.70)"},
                    "core_warmth": {"type": "number", "description": "Warm golden/magenta galactic core dust pop (0.0..0.35)"},
                    "sky_cool": {"type": "number", "description": "Deep midnight indigo/slate outer space contrast (0.0..0.35)"},
                    "star_scale": {"type": "number", "description": "Pinpoint star Screen blend weight (0.55..1.25; ~1.0 keeps full sparkling stars)"},
                    "space_floor": {"type": "number", "description": "Neutral dark sky pedestal target after 2D skyglow subtraction (0.01..0.08)"},
                    "star_sigma_thr": {"type": "number", "description": "MAD noise gate isolating real stars from background noise (0..6; ~1.6 preserves faint Milky Way stars)"},
                    "sky_chroma_nr": {"type": "number", "description": "Sky-only starless Cb/Cr chroma denoise sigma (0..6; ~2.0 removes rainbow noise without watercolor smearing)"},
                    "dust_clarity": {"type": "number", "description": "Starless dust lane clarity (-0.2..0.5)"},
                    "dust_dehaze": {"type": "number", "description": "Starless dust dehaze (0..0.35)"},
                    "dust_shadows": {"type": "number", "description": "Starless shadow anchor (-0.35..0.35)"},
                    "dust_midtones": {"type": "number", "description": "Starless midtone lift (-0.3..0.35)"},
                    "dust_white_boost": {"type": "number", "description": "Starless core white-point lift (-0.2..0.4)"},
                    "dust_contrast": {"type": "number", "description": "Starless dust S-curve contrast (-0.2..0.5)"},
                    "use_starnet": {"type": "boolean", "description": "Use StarNet2 starless separation before stretching Milky Way clouds (default true)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_set_raw",
            "description": (
                "Set ABSOLUTE RAW develop sliders (normal & nightscape RAW; RawTherapee 5.13 with Adobe DCP preferred "
                "for DNGs). ALL initial RAW values start strictly neutral at 0 (no hardcoded exposure, contrast, "
                "black, denoise, or sharpen)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ev": {"type": "number", "description": "Exposure compensation in EV (-3.0 to +5.0)"},
                    "highlights": {"type": "integer", "description": "Highlight recovery [0..100]"},
                    "shadows": {"type": "integer", "description": "Shadow lift [0..100]"},
                    "contrast": {"type": "integer", "description": "Global contrast [-50..80]"},
                    "black": {"type": "integer", "description": "Black point [-500..800]: POSITIVE (+150..+550) darkens/anchors blacks to cut milky haze; NEGATIVE LIFTS blacks into a washed matte fade!"},
                    "highlight_compr": {"type": "integer", "description": "Highlight compression [0..100]"},
                    "temp_shift": {"type": "integer", "description": "Color temperature shift [-2500..+2500 K]"},
                    "tint_shift": {"type": "number", "description": "Green-magenta tint shift [-0.3..+0.3]"},
                    "vibrance": {"type": "integer", "description": "Vibrance [-50..80]"},
                    "saturation": {"type": "integer", "description": "Saturation [-100..60]"},
                    "local_contrast": {"type": "number", "description": "Local contrast [0.0..0.8]"},
                    "epd_strength": {"type": "number", "description": "Edge-preserving tone mapping [0.0..0.6]"},
                    "dehaze": {"type": "integer", "description": "Dehaze [0..60]"},
                    "luma_denoise": {"type": "integer", "description": "Luminance NR [0..60] (keep 0..10 to avoid waxy smearing!)"},
                    "chroma_denoise": {"type": "integer", "description": "Chroma NR [0..60] to kill color blotches cleanly"},
                    "impulse_denoise": {"type": "integer", "description": "Hot/dead salt-and-pepper pixel NR [0..100]"},
                    "sharpen": {"type": "integer", "description": "Output USM sharpening [0..350] (thresholded; Capture Sharpening handles optical deconvolution)"},
                    "capture_sharpen": {"type": "boolean", "description": "Optical deconvolution (RT PostDemosaicSharpening)"},
                    "demosaic_method": {"type": "string", "description": "Bayer demosaicer: 'amazevng4' (dual AMaZE edges + VNG4 flat sky), 'rcdvng4', 'dcbvng4', 'lmmse' (high-ISO/nightscape), 'amaze', 'rcd'"},
                    "green_eq": {"type": "integer", "description": "Verified RT 5.13 GreenEqThreshold [0..5000]"},
                    "vignette": {"type": "integer", "description": "Edge vignette [-80..50]"},
                    "auto_exposure": {"type": "boolean", "description": "Optional auto-levels toggle (RT backend)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_crop_rotate",
            "description": "Straighten tilted horizon (angle_deg) or crop frame edges cleanly (0..1 normalized).",
            "parameters": {
                "type": "object",
                "properties": {
                    "angle_deg": {"type": "number"},
                    "left": {"type": "number"},
                    "top": {"type": "number"},
                    "right": {"type": "number"},
                    "bottom": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_heal_spot",
            "description": "Heal a sensor dust spot, hot pixel, or small edge blemish at normalized coordinates x,y in [0..1], radius [0.002..0.08].",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "radius": {"type": "number"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_match_reference",
            "description": "Transfer color & tone mood from a reference photo path using highlight-protected Reinhard l-alpha-beta.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_path": {"type": "string"},
                    "strength": {"type": "number", "description": "Match blend strength 0.2..0.85"},
                },
                "required": ["ref_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_astro_process",
            "description": (
                "Deep-sky linear astro processing via Siril 1.4.6 & StarNet2. Parameter guide: "
                "siril_rmgreen(); siril_fixbanding(arg1=1.0, arg2=1.0); "
                "starnet_stretch(arg1=4.0, arg2=0.85); siril_ght(arg1=4.0, arg2=3.5); "
                "siril_asinh(arg1=40); siril_autoghs(arg1=0.5, arg2=2.0); siril_clahe(arg1=1.6, arg2=8)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "enum": [
                            "siril_rmgreen", "siril_fixbanding", "siril_autoghs", "siril_ght", "siril_asinh", "starnet_stretch", "siril_clahe",
                        ],
                    },
                    "arg1": {"type": "number"},
                    "arg2": {"type": "number"},
                    "mode": {"type": "string"},
                },
                "required": ["tool"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_undo",
            "description": "Undo the last edit step immediately if AFTER looks worse, artificial, crushed, or clipped.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "photo_finish",
            "description": "Finish editing and export full-resolution image once editorial balance, color harmony, and detail look pro-grade.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"}
                },
                "required": ["summary"],
            },
        },
    },
]

LOOK_SCHEMA_PROP = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Unique creative LUT name invented specifically for this photo"},
        "style_note": {"type": "string", "description": "Concise visual description of palette, contrast, and tonal mood"},
        "monochrome": {"type": "boolean", "description": "Set true for B&W / monochrome split-tone / silver-gelatin / cyanotype looks"},
        "bw_filter": {
            "type": "string",
            "enum": ["neutral", "yellow", "orange", "red", "green", "blue", "infrared"],
            "description": "Optical channel filter weight when monochrome=true (red/orange dramatic skies, yellow natural, green foliage, infrared ethereal)",
        },
        "bleach_bypass": {"type": "number", "description": "Silver-retention desaturated high-acutance film look (0.0 to 0.75)"},
        "cross_process": {"type": "number", "description": "Bold analog film cross-processing shift (0.0 to 0.75)"},
        "focal_pop": {"type": "number", "minimum": -0.35, "maximum": 0.40, "description": "Subtle subject illumination focus boost (-0.35 to +0.40) around focal_cx/focal_cy; 0 if unused"},
        "focal_cx": {"type": "number", "minimum": 0.1, "maximum": 0.9, "description": "Normalized subject center X (0.15..0.85)"},
        "focal_cy": {"type": "number", "minimum": 0.1, "maximum": 0.9, "description": "Normalized subject center Y (0.15..0.85)"},
        "temp": {"type": "number", "minimum": -0.25, "maximum": 0.25, "description": "RESTRAINED WB shift in [-0.25..+0.25] ONLY (NEVER use Lightroom Kelvin/100 scale!). Keep near 0 for clean snow/whites; sculpt color via primaries & hsl instead."},
        "tint": {"type": "number", "minimum": -0.20, "maximum": 0.20, "description": "RESTRAINED WB tint shift in [-0.20..+0.20]"},
        "red_hue": {"type": "number", "minimum": -40.0, "maximum": 40.0, "description": "Red primary hue shift (-35..+35 deg, 0=neutral; preserves snow/grey neutrality!)"},
        "red_sat": {"type": "number", "minimum": -0.45, "maximum": 0.50, "description": "Red primary saturation (-0.45..+0.50)"},
        "green_hue": {"type": "number", "minimum": -40.0, "maximum": 40.0, "description": "Green primary hue shift (-35..+35 deg; +12..+22 olive/Portra, -12..-22 deep emerald)"},
        "green_sat": {"type": "number", "minimum": -0.45, "maximum": 0.50, "description": "Green primary saturation (-0.45..+0.50)"},
        "blue_hue": {"type": "number", "minimum": -40.0, "maximum": 40.0, "description": "Blue primary hue shift (-35..+35 deg; -12..-25 teal/cyan Classic Chrome sky, 0=natural)"},
        "blue_sat": {"type": "number", "minimum": -0.45, "maximum": 0.50, "description": "Blue primary saturation (-0.45..+0.50)"},
        "vibrance": {"type": "number", "minimum": -0.45, "maximum": 0.65, "description": "Grey-neutral vibrance (-0.4..+0.65) enhancing rich organic & astro colors cleanly"},
        "color_density": {"type": "number", "minimum": 0.0, "maximum": 0.55, "description": "Subtractive film dye density (0.0..0.55) giving rich jewel-like foliage/sky depth while keeping snow & clouds clean white"},
        "hsl": {
            "type": "array",
            "description": "Selective HSL hue/sat/lum tweaks per color band (key to real Portra/Classic Chrome/Velvia/astro separation without tinting whites)",
            "items": {
                "type": "object",
                "properties": {
                    "band": {"type": "string", "enum": ["reds", "oranges", "yellows", "greens", "cyans", "blues", "purples", "magentas"]},
                    "hue_shift": {"type": "number", "minimum": -30.0, "maximum": 30.0},
                    "sat_delta": {"type": "number", "minimum": -0.5, "maximum": 0.5},
                    "lum_delta": {"type": "number", "minimum": -0.4, "maximum": 0.4},
                },
                "required": ["band", "hue_shift", "sat_delta", "lum_delta"],
            },
        },
        "black_lift": {"type": "number", "minimum": -0.04, "maximum": 0.05, "description": "Matte film lift (+0.008..+0.03) or deep crisp black (-0.01..-0.03)"},
        "shadows": {"type": "number", "minimum": -0.35, "maximum": 0.45, "description": "Shadows lift (-0.35..+0.45)"},
        "midtones": {"type": "number", "minimum": -0.30, "maximum": 0.35, "description": "Midtones punch (-0.3..+0.35)"},
        "highlights": {"type": "number", "minimum": -0.45, "maximum": 0.30, "description": "Highlights recovery (-0.45..+0.3)"},
        "contrast_s": {"type": "number", "minimum": 0.0, "maximum": 0.55, "description": "Filmic S-curve contrast (0.12..0.48)"},
        "hl_rolloff": {"type": "number", "minimum": 0.0, "maximum": 0.40, "description": "Soft analog highlight shoulder (0.10..0.35 preserves snow & stars cleanly)"},
        "white_boost": {"type": "number", "minimum": -0.15, "maximum": 0.42, "description": "White-point highlight anchor lifting sunlit snow/peaks/sunset clouds cleanly toward 0.85..0.94; 0 if unused"},
        "shadow_hue": {"type": "number", "minimum": 0.0, "maximum": 360.0, "description": "Shadow wheel hue in DEGREES 0..360 (0=Red, 35=Amber, 150=Emerald, 195=Cyan-Teal, 225=Cobalt, 275=Violet, 325=Rose). Never omit."},
        "shadow_sat": {"type": "number", "minimum": 0.0, "maximum": 0.28, "description": "Whisper-subtle shadow split-tone (0.03..0.11 for natural/film, 0.14..0.24 ONLY for sepia/cyanotype/duotone; 0 if unused)"},
        "mid_hue": {"type": "number", "minimum": 0.0, "maximum": 360.0, "description": "Midtone wheel hue in DEGREES 0..360 (0 if mid_sat=0)"},
        "mid_sat": {"type": "number", "minimum": 0.0, "maximum": 0.20, "description": "Midtone wheel intensity 0.0..0.20 (keep 0 for clean neutrals!)"},
        "hi_hue": {"type": "number", "minimum": 0.0, "maximum": 360.0, "description": "Highlight wheel hue in DEGREES 0..360 (0=Red, 35=Amber/Gold, 150=Emerald, 195=Teal, 225=Cobalt, 275=Violet, 325=Rose)"},
        "hi_sat": {"type": "number", "minimum": 0.0, "maximum": 0.22, "description": "Whisper-subtle highlight split-tone (0.00..0.08 so snow/stars stay clean, up to 0.18 ONLY on cross-process/sepia/duotone; 0 if unused)"},
        "clarity": {"type": "number", "minimum": -0.25, "maximum": 0.45, "description": "Edge-safe local clarity in [-0.25..+0.45] (NEVER Lightroom 0..100 scale!)"},
        "dehaze": {"type": "number", "minimum": 0.0, "maximum": 0.35, "description": "Guided haze removal (0.0..0.35)"},
        "sky_only_clarity": {"type": "boolean", "description": "True on nightscapes when emphasizing Milky Way dust bands without muddying foreground"},
        "star_protect": {"type": "boolean", "description": "True on nightscapes to prevent star halos"},
        "sky_ev": {"type": "number", "minimum": -0.4, "maximum": 0.4, "description": "Optional sky brightness trim (-0.4..+0.4)"},
        "sky_grad_ev": {"type": "number", "minimum": -0.60, "maximum": 0.20, "description": "Top-down graduated ND sky trim (-0.35..-0.10 deepens bright upper daylight/sunset sky cleanly; 0 on nightscapes)"},
        "halation_glow": {"type": "number", "minimum": 0.0, "maximum": 0.18, "description": "Subtle film halation bloom (0.0..0.18)"},
        "grain": {"type": "number", "minimum": 0.0, "maximum": 0.012, "description": "Optional fine organic film grain (0.0 on daylight editorial & color nightscapes! 0.003..0.008 ONLY on B&W/analog film)"},
        "vignette": {"type": "number", "minimum": -0.25, "maximum": 0.0, "description": "Gentle dark corner vignette (-0.22..0.0; NEVER positive!)"},
    },
    "required": [
        "name",
        "style_note",
        "monochrome",
        "bw_filter",
        "bleach_bypass",
        "cross_process",
        "temp",
        "red_hue",
        "green_hue",
        "blue_hue",
        "vibrance",
        "color_density",
        "hsl",
        "black_lift",
        "shadows",
        "midtones",
        "highlights",
        "contrast_s",
        "hl_rolloff",
        "white_boost",
        "shadow_hue",
        "shadow_sat",
        "hi_hue",
        "hi_sat",
        "clarity",
        "sky_grad_ev",
        "halation_glow",
        "grain",
        "vignette",
    ],
}

LOOKS_FOUNDATION_TOOLS = [
    t for t in OLLAMA_TOOLS
    if t["function"]["name"] in {
        "photo_set_raw", "photo_tone_eq", "photo_local_adjust", "photo_clarity",
        "photo_night_sky_stretch", "photo_crop_rotate", "photo_heal_spot", "photo_astro_process", "photo_undo",
    }
] + [
    {
        "type": "function",
        "function": {
            "name": "photo_foundation_ready",
            "description": (
                "Signal that the RAW technical develop & clean foundation is complete (exposure, shadows/foreground, "
                "highlights, noise reduction, sharpening, and horizon look balanced) so creative look generation can begin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Summary of the decisions made for RAW develop and foundation."},
                },
                "required": ["summary"],
            },
        },
    }
]

LOOKS_PROPOSE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "photo_propose_looks",
            "description": (
                "Create N distinct, creative, photo-specific LUT looks matching the randomized creative briefs provided "
                "(combining refined natural color grades, B&W split-tone monochrome looks with bw_filter, and bold experimental "
                "bleach_bypass / cross_process film grades)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "looks": {
                        "type": "array",
                        "items": LOOK_SCHEMA_PROP,
                    }
                },
                "required": ["looks"],
            },
        },
    }
]

LOOKS_AUDIT_VERDICT_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "photo_verdict_look",
            "description": (
                "Record your strict Vision critique of this single rendered look against the clean Foundation on the left. "
                "Reject and redo any look that damages subject focus (vignette distraction, halo/blur, washed subject, muddy tint) "
                "or degrades image quality (crushed foreground mud, noisy blotches, clipped highlights, flat muddy B&W, duplicate feel)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": ["keep", "reject_and_redo"]},
                    "focus_preserved": {"type": "boolean", "description": "True only if main subject stands out cleanly with zero distracting vignette/halo/mud"},
                    "quality_clean": {"type": "boolean", "description": "True only if shadows/highlights/color/B&W tonal quality is clean and natural to its style"},
                    "critique": {"type": "string", "description": "Specific visual comparison of RIGHT look vs LEFT foundation"},
                },
                "required": ["verdict", "focus_preserved", "quality_clean", "critique"],
            },
        },
    }
]

def _looks_propose_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "looks": {
                "type": "array",
                "items": LOOK_SCHEMA_PROP,
            }
        },
        "required": ["looks"],
    }


RAW_DEVELOP_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "exposure_need": {"type": "string", "enum": ["very_dark_needs_ev_boost", "slightly_dark", "well_exposed", "overexposed_reduce_ev"]},
        "foreground_intent": {"type": "string", "enum": ["lift_tent_or_terrain_detail", "balanced", "pure_silhouette"]},
        "shadow_noise": {"type": "string", "enum": ["clean_low_iso", "mild_noise", "heavy_color_blotches"]},
        "highlight_risk": {"type": "string", "enum": ["ample_headroom", "moderate_brights", "clipping_recovery_needed"]},
        "ev": {"type": "number", "description": "RAW Exposure EV (-3.0 to +5.0)"},
        "shadows": {"type": "integer", "description": "Shadow lift slider [0..100]"},
        "highlights": {"type": "integer", "description": "Highlight recovery slider [0..100]"},
        "contrast": {"type": "integer", "description": "Global contrast [-50..80]"},
        "black": {"type": "integer", "description": "Black point [-500..800]: POSITIVE (+150..+550) darkens/anchors blacks to clear milky haze (NEVER use negative unless intentionally faded matte!)"},
        "temp_shift": {"type": "integer", "description": "Kelvin shift [-2500..+2500]"},
        "tint_shift": {"type": "number", "description": "RAW Green-Magenta tint shift [-0.25..+0.30] (+ adds Green to neutralize pink/magenta Pixel DNG snow/forest casts, - adds Magenta to neutralize green cast)"},
        "luma_denoise": {"type": "integer", "description": "Luminance NR [0..60]"},
        "chroma_denoise": {"type": "integer", "description": "Chroma NR [0..60]"},
        "sharpen": {"type": "integer", "description": "Capture sharpen [0..350]"},
        "note": {"type": "string", "description": "Concise 1-sentence reason for these RAW values"},
    },
    "required": [
        "exposure_need", "foreground_intent", "shadow_noise", "highlight_risk",
        "ev", "shadows", "highlights", "contrast", "black", "temp_shift", "tint_shift", "luma_denoise", "chroma_denoise", "sharpen", "note",
    ],
}


def _edit_step_schema(mode: str) -> Dict[str, Any]:
    tools = [t["function"]["name"] for t in tools_for_mode(mode)]
    return {
        "type": "object",
        "properties": {
            "compare_verdict": {"type": "string", "enum": ["initial_step", "improved_keep", "tint_wash_or_oversat_undo", "muddied_or_halos_undo", "ready_to_finish"]},
            "tone_assessment": {"type": "string", "enum": ["very_dark", "crushed_shadows", "blown_highlights", "flat_dull", "balanced"]},
            "color_assessment": {"type": "string", "enum": ["color_cast", "washed_desaturated", "needs_creative_harmony", "clean_natural"]},
            "detail_assessment": {"type": "string", "enum": ["noisy_shadows", "soft_needs_structure", "crisp_clean"]},
            "tool": {"type": "string", "enum": tools},
            "args": {"type": "object", "description": "Exact parameter key-value dictionary for the chosen tool (or {summary: ...} for photo_finish)"},
            "note": {"type": "string", "description": "Brief 1-sentence observation comparing AFTER vs BEFORE (explicitly check foreground tent/terrain clarity & white neutrality)"},
        },
        "required": ["compare_verdict", "tone_assessment", "color_assessment", "detail_assessment", "tool", "args", "note"],
    }


def _foundation_step_schema(mode: str) -> Dict[str, Any]:
    tools = [t["function"]["name"] for t in tools_for_mode(mode, pool=LOOKS_FOUNDATION_TOOLS)]
    return {
        "type": "object",
        "properties": {
            "exposure_focus_state": {"type": "string", "enum": ["too_dark", "blown_brights", "balanced_and_clear"]},
            "foreground_state": {"type": "string", "enum": ["crushed_needs_lift", "noisy_needs_nr", "clean_readable"]},
            "highlight_state": {"type": "string", "enum": ["clipped_needs_recovery", "safe_headroom"]},
            "tool": {"type": "string", "enum": tools},
            "args": {"type": "object", "description": "Exact parameter key-value dictionary for the chosen foundation tool (or {summary: ...} for photo_foundation_ready)"},
            "note": {"type": "string", "description": "Brief 1-sentence visual check"},
        },
        "required": ["exposure_focus_state", "foreground_state", "highlight_state", "tool", "args", "note"],
    }


LOOKS_AUDIT_VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "subject_focus": {
            "type": "string",
            "enum": ["sharp_clear_focal_hierarchy", "heavy_vignette_eats_subject", "halos_or_soft_blur", "unnatural_spot_mask"],
        },
        "tonal_and_color_craft": {
            "type": "string",
            "enum": [
                "crisp_intentional_look",
                "flat_dull_low_contrast",
                "crushed_pitch_black_mud",
                "clipped_white_highlights",
                "blotchy_noise_or_sickly_cast",
            ],
        },
        "color_craft": {
            "type": "string",
            "enum": [
                "calibrated_natural_separation",
                "intentional_monochrome_or_duotone",
                "cheap_uniform_tint_wash",
                "dyed_highlights_or_flat_mono_sky",
            ],
        },
        "focus_preserved": {"type": "boolean"},
        "quality_clean": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["keep", "reject_and_redo"]},
        "critique": {"type": "string", "description": "Concise visual comparison of RIGHT look vs LEFT Foundation (explicitly inspect whether white snow/stars look naturally crisp vs cellophane-dyed)"},
    },
    "required": ["subject_focus", "tonal_and_color_craft", "color_craft", "focus_preserved", "quality_clean", "verdict", "critique"],
}


def _looks_replacement_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {"look": LOOK_SCHEMA_PROP},
        "required": ["look"],
    }


SYSTEM_PROMPT = """You are a master editorial photographer and colorist (modeled on Nigel Danson, Thomas Heaton, Serge Ramelli, Ryan Dyar, Michael Shainblum, Alyn Wallace, and Sean Tucker) in a non-destructive 16-bit darkroom.
CRITICAL RULE: ZERO settings are hardcoded or pre-decided (`ev=0`, `black=0`, `contrast=0`, `sharpen=0`, `denoise=0`). YOU decide every develop and grading value from scratch for THIS specific photo!
Tool argument contracts (`args` object keys):
- `photo_set_raw`: {ev (-3..+5), shadows (0..100), highlights (0..100), contrast (-50..80), black (-500..800; POSITIVE darkens blacks/clears haze, NEGATIVE lifts milky fade!), temp_shift (-2500..2500), tint_shift (-0.3..0.3), vibrance (-50..80), saturation (-100..60), luma_denoise (0..60), chroma_denoise (0..60), sharpen (0..350), vignette (-80..50)}
- `photo_tone_eq`: {blacks, shadows, midtones, highlights} in EV [-1.5..+1.5] (zero-halo guided filter)
- `photo_local_adjust`: {region ('sky'|'foreground'|'horizon'|'shadows'|'highlights'|'radial'|'linear_grad'), ev, shadows, highlights, contrast, temp_shift, tint_shift, saturation, dehaze, chroma_denoise, x0, y0, x1, y1, cx, cy, rx, ry}
- `photo_calibrate_primaries`: {red_hue, red_sat, green_hue, green_sat, blue_hue, blue_sat} (keeps pure neutrals 100% neutral!)
- `photo_tone_curve`: {black_lift (-0.06..+0.07), shadows, midtones, highlights, contrast_s (0..0.60), hl_rolloff (0..0.40), white_boost (-0.25..0.45)}
- `photo_color_wheels`: {temp (-1..+1), tint (-1..+1), shadow_hue (0..360), shadow_sat (0..0.32), mid_hue (0..360), mid_sat (0..0.25), hi_hue (0..360), hi_sat (0..0.28)}
- `photo_clarity`: {clarity (-0.35..0.60), dehaze (0..0.45), sky_only (bool), star_protect (bool)}
- `photo_hsl_color`: {band ('reds'|'oranges'|'yellows'|'greens'|'cyans'|'blues'|'purples'|'magentas'), hue_shift (-30..30), sat_delta (-0.5..0.5), lum_delta (-0.4..0.4)}
- `photo_color_grade`: {vibrance (-0.5..0.8), color_density (0..0.6), palette ('cool_shadow_warm_hi'|'warm_shadow_cool_hi'|'teal_orange'|'blue_hour'|'neutral_fade'|''), split_strength (0.04..0.14), filmic_toe (-0.06..0.08), orton_glow (0..0.25), grain (0..0.02), vignette (-0.30..0.0)}
- `photo_night_sky_stretch`: {bg_subtract (0.35..0.90), asinh_strength (2.0..8.5), sky_vibrance (0.20..0.75), airglow_clean (0.0..0.70), core_warmth (0.0..0.35), sky_cool (0.0..0.35), star_scale (0.55..1.0), space_floor (0.01..0.08), star_sigma_thr (0..6), sky_chroma_nr (0..6), dust_clarity (-0.2..0.5), dust_dehaze (0..0.35), dust_shadows (-0.35..0.35), dust_midtones (-0.3..0.35), dust_white_boost (-0.2..0.4), dust_contrast (-0.2..0.5), use_starnet (bool)} (StarNet2 starless Milky Way dust + pinpoint stars + 2D skyglow removal!)
- `photo_crop_rotate`: {angle_deg, left, top, right, bottom}
- `photo_match_reference`: {ref_path, strength}
- `photo_astro_process`: {tool ('siril_rmgreen'|'siril_fixbanding'|'siril_autoghs'|'siril_ght'|'siril_asinh'|'starnet_stretch'|'siril_clahe'), arg1, arg2}
- `photo_undo`: {} | `photo_finish`: {summary}

Expert Photography & Colorist Craft Principles:
1. **Revisit RAW Anytime & Anchor True Blacks**: `photo_set_raw` is NOT one-shot — if Step 2+ reveals pink snow/forest (`hi_cast.rg > 1.05`), blown highlights, or milky haze (`p01 > 0.04`), call `photo_set_raw` again! REMEMBER: **POSITIVE `black` (+150..+550) darkens/anchors blacks cleanly; NEGATIVE `black` lifts blacks into a washed milky fade — avoid negative `black` on hazy RAWs or nightscapes!**
2. **True White Point & Tonal Span (Danson / Heaton / Greg Benz)**: Inspect `p95`/`p99` & `highlight_clip_pct`! Flat RAW images (`p95 < 0.72` with `clip == 0%`) need `photo_tone_curve(white_boost=0.15..0.32, hl_rolloff=0.18)` + crisp S-curve contrast so snow/clouds/sunlit peaks sparkle around `0.85..0.94`, paired with top-down graduated sky ND `photo_local_adjust(region='linear_grad', y0=0.0, y1=0.52, ev=-0.20..-0.38)` when upper sky looks pale.
3. **Dusk & Sunset Foreground Craft (Serge Ramelli / Ryan Dyar)**: When foreground tents or meadows sit dark (`p25 < 0.08` or `Z0 > 25%`), lift shadow zones (`photo_tone_eq(blacks=+0.20..+0.45, shadows=+0.50..+0.85, midtones=+0.15)`) AND boost horizon golden glow (`photo_hsl_color` yellows/oranges + light-masked `orton_glow` `0.10..0.20`) so both meadow tents and glowing horizon come alive!
4. **Never Paint Flat Tint Washes or Artificial Digital Grain**: Shape pro color separation via `photo_calibrate_primaries`, `photo_hsl_color`, and `photo_color_grade(vibrance=..., color_density=...)`—keep `split_strength` / `hi_sat` tiny (`<= 0.04`) and **`grain=0.0`** on digital daylight/sunset/color nightscape photos (only use subtle `0.003..0.007` on B&W/analog film!). Also check `hi_cast.rg` / snow neutrality in Step 1: if snow or clouds look pinkish/magenta (`hi_cast.rg > 1.04` or `G` below `R` & `B`), apply positive RAW `tint_shift` (`+0.08..+0.24`) to restore pure white snow & green pine forests!
5. **Nightscape Milky Way Workflow (Shainblum / Wallace / ClarkVision)**: Keep RAW `chroma_denoise` around `12..22` (on `RawTherapee 5.13` use `Lab` auto-chroma + `Median=true, MethodMed=ab`) and `luma_denoise` **low** (`0..10`! Heavy `luma_denoise > 18` smears faint pinpoint stars into watercolor mush!). Check the 0 EV probe first -> run **`photo_night_sky_stretch(use_starnet=True, star_sigma_thr=1.4..2.0, sky_chroma_nr=1.6..2.4, star_scale=0.95..1.15)` FIRST** (BEFORE `photo_color_grade`, with `grain=0.0`!) -> lift foreground ridges/tents cleanly via `photo_tone_eq` + finish cleanly. Always inspect 1:1 star/sky crops when verifying!
6. **Honest Inspection**: Compare `BEFORE | AFTER` AND the 1:1 native crops; if AFTER looks washed, tinted, muddy, noisy, or soft (`compare_verdict = *_undo`), call `photo_undo` immediately! Call `photo_finish` when full tonal span, clean whites, lifted foreground, and sharp multi-hue depth look museum-ready."""

LOOKS_FOUNDATION_PROMPT = """You are a master photographic colorist preparing a clean technical foundation before creating randomized creative LUTs.
CRITICAL: RAW images start strictly at ZERO (`ev=0`, `black=0`, `contrast=0`, `sharpen=0`, `denoise=0` — nothing is pre-applied!).
Phase 1 Instructions:
1. On RAW photos you see a 3-panel `probe_strip`: LEFT (-1.5 EV highlight headroom) | MID (0 EV neutral RAW, pitch dark on nightscapes) | RIGHT (+Shadow Probe showing hidden terrain/tents/sky/noise).
   - Inspect MID & RIGHT carefully: decide `ev`, `shadows` [0..100], `highlights` [0..100], `contrast` [-50..80], `black`, `luma_denoise` [0..60], `chroma_denoise` [0..60], `sharpen` [0..350], `temp_shift`, AND **`tint_shift` [-0.25..+0.30]**.
   - **RAW Green/Magenta Neutrality Check (CRITICAL for Pixel DNGs!)**: Inspect `hi_cast.rg` & snow/clouds/sky! If snow/highlights look pinkish-magenta or forest trees look brown-red (`hi_cast.rg > 1.05` or `mid_cast.rg > 1.10`), apply positive **`tint_shift` (`+0.10..+0.24`)** so snow becomes crisp neutral white (`R≈G≈B`) and pine forests read true green!
   - **Crisp Demosaiced Detail**: Even clean low-ISO daylight RAWs benefit from light optical capture sharpening (`sharpen ~ 60..140`) and minimal chroma cleanup (`chroma_denoise ~ 8..14`). Never leave `sharpen=0` on daylight RAW photos unless intentionally soft.
   - Daylight/snow headroom check (Danson/Heaton): ONLY use `ev < 0` if `highlight_clip_pct > 0.5%` or bright areas look blown; when `highlight_clip_pct == 0%` and foreground/trees sit dark or peaks look muted (`p95 < 0.72`), keep `ev >= 0.0` (e.g. `+0.10..+0.40`) with `shadows` (+20..+45) and `highlights` (+10..+30) so Foundation already has open dynamic range!
   - Nightscape (`mode=nightscape`) rule (Shainblum/Wallace): set `chroma_denoise` (`14..22`, chroma-only NR on `RawTherapee 5.13`), keep `luma_denoise` **low** (`0..10` to avoid smearing faint stars!), and check `0 EV` telemetry first before adding `ev`.
2. When refining the developed Foundation, `args` contracts:
   - `photo_night_sky_stretch` (`mode=nightscape` ONLY): {bg_subtract (0.45..0.85), asinh_strength (3.0..6.5), sky_vibrance (0.35..0.68), airglow_clean (0.25..0.60), core_warmth (0.12..0.28), sky_cool (0.12..0.28), star_scale (0.80..0.96), use_starnet (true)} — strips 2D brown skyglow + runs StarNet2 starless nebula separation so multi-hue Milky Way core/dust/stars shine cleanly while terrain stays untouched!
   - `photo_tone_eq`: {blacks, shadows, midtones, highlights} in EV (-1.5..+1.5) — lift dark foregrounds (`blacks=+0.15..+0.35`, `shadows=+0.35..+0.75`) or expand bright peaks cleanly.
   - `photo_local_adjust`: {region ('sky'|'foreground'|'linear_grad'|'radial'), ev, shadows, highlights, contrast, saturation, dehaze, y0, y1}
   - `photo_clarity`: {clarity, dehaze, sky_only, star_protect}
   - `photo_crop_rotate`: {angle_deg, left, top, right, bottom}
   - `photo_astro_process` (deep_sky linear FITS only): siril_rmgreen -> starnet_stretch(arg1=4.0, arg2=0.85) or siril_ght(arg1=4.0, arg2=3.5)
   - `photo_foundation_ready`: {summary} once tonal span, white-point brightness, foreground detail, noise control, and (on nightscapes) clean deep midnight-indigo + colorful Milky Way dust look crisp."""

LOOKS_PROPOSE_PROMPT = """You are a renowned master colorist (in the tradition of RNI Films, Jamie Windsor, Thomas Heaton, Serge Ramelli, Fujifilm, Kodak 2383, and Michael Shainblum) crafting bespoke, gallery-grade LUTs—NOT cheap colored cellophane tint overlays!
You will receive a clean Foundation photo AND N randomly drawn creative direction briefs spanning editorial landscape color, B&W monochrome split-tones, classic film stocks, and bold experimental looks.

CRITICAL ANTI-TINT & ANTI-GRAIN CRAFT RULES (How Pro Editors Avoid "Tint Addition" & Artificial Speckle):
1. **Clean Whites, Pure Forest Greens, Zero Shadow Tint Washes**:
   - On ALL non-monochrome `editorial` & `film` looks (`editorial_clean`, `magazine_punch`, `airy_documentary`, `velvia_slide`, `portra_warm_pastel`, `classic_chrome_earth`, `teal_rust_cinema`): keep **`shadow_sat = 0.0`, `hi_sat = 0.0`, `mid_sat = 0.0`** (or at most `0.02..0.03` whisper)! NEVER put `shadow_sat >= 0.05` with red/orange/yellow hues on green forests or alpine snow!
   - Never use big `temp` shifts (`temp` MUST stay in `[-0.14..+0.14]`).
   - Anchor flat highlights upward with **`white_boost`** (`+0.08..0.28` on snow/peaks without clipping) and **`sky_grad_ev`** (`-0.30..-0.10` on bright daylight upper sky; `0.0` on nightscapes!).
2. **Real Film Color Science via Calibration + Selective HSL + Dye Density**:
   - **ALWAYS populate `hsl`** (at least 2–3 targeted bands: e.g., `greens` deepened/shifted toward lush jade or olive, `blues` toward crisp cobalt/teal-slate with lower luminance, `yellows`/`oranges` warm golden earth, `magentas`/`reds` for galactic nebulae!).
   - Use meaningful **`red_hue`, `green_hue`, `blue_hue`** (`-28..+28` deg, which keep white snow 100% neutral!) + **`color_density` (`0.14..0.42`)** + **`vibrance` (`0.12..0.48`)**.
   - Use **`halation_glow`** (`0.08..0.16` for dreamy/CineStill/Orton looks, `0.0` for crisp editorial) — NEVER substitute `bleach_bypass` for an Orton glow!
   - **NO digital static grain**: set **`grain = 0.0`** on daylight editorial & color nightscapes! Only use tiny `grain` (`0.003..0.007`) on B&W / analog film looks.
   - `vignette` MUST be `<= 0.0` (`-0.18..0.0`; never positive!).
3. **Honor Every Direction Faithfully**:
   - Monochrome/B&W briefs: `monochrome=true`, optical `bw_filter`, crisp `white_boost` + `contrast_s`, intentional paper toning (`shadow_sat` `0.14..0.24` for Prussian Cyanotype `shadow_hue=222` or archival Sepia `shadow_hue=34` so the paper tone actually reads visibly!), subtle `grain` (`0.004..0.007`).
   - Nightscape Milky Way color briefs (`monochrome=false`): preserve crisp deep indigo space + multi-hue dust contrast (`hsl` + `vibrance`, `sky_grad_ev=0.0`, **`grain=0.0`**).
   - Wheel hue degrees (`shadow_hue`, `mid_hue`, `hi_hue`) MUST be explicit **0..360 DEGREES**. Never prefix look names with 'Look 1 /' or numbers."""

LOOKS_AUDIT_PROMPT = """You are a strict commercial Print & Colorist Director inspecting ONE creative look (RIGHT) side-by-side against its clean Foundation (LEFT).
Reject and replace (`verdict="reject_and_redo"`) ONLY when genuine flaws occur:
1. **CHEAP TINT ADDITION OR ARTIFICIAL GRAIN (`color_craft="cheap_uniform_tint_wash"` or `"dyed_highlights_or_flat_mono_sky"`)**:
   - On non-monochrome `editorial` / `film` looks: REJECT if white snow, bright clouds, or neutral highlights look pinkish/orange/blue (`hi_sat_mean` inflated, `hi_cast.rg > 1.08`), if dark green forests turn reddish-brown from shadow tinting, OR if artificial digital speckle/grain degrades smooth skies!
   - On non-monochrome `nightscape` Milky Way looks: REJECT if the Milky Way lost multi-hue variation (`sky_rb_spread < 0.045` OR washed both golden core dust and dark outer space into one flat monochrome brown/orange/blue tint)!
2. **FOCUS, TONAL COLLAPSE, OR HALO DEGRADATION**:
   - REJECT if heavy edge vignette darkens the subject (`heavy_vignette_eats_subject`), clarity/sharpening creates white ridge/tree halos (`halos_or_soft_blur`), daylight foreground terrain or nightscape foreground `fg_crush_pct` collapses into unreadable mud far below Foundation, highlights clip dead white, or `too_similar=true`.
3. **WHEN TO KEEP (`verdict="keep"`)**:
   - Keep `editorial` / `film` / `astro` looks with `calibrated_natural_separation` (crisp white points, neutral whites/snow, rich saturated landscapes/skies, multi-color Milky Way dust & stars `sky_rb_spread >= 0.045`, sculpted shadows, zero halos).
   - Keep `monochrome=true` B&W split-tones, infrared B&W, Bleach Bypass, and bold `experimental` duotone / cross-process looks (`intentional_monochrome_or_duotone`) when dramatic panchromatic or stylistic contrast and crisp details hold up cleanly! NOTE: Genuine dark outer space (`low p50` around `0.06..0.22`) is NORMAL on crisp `nightscape` astro and B&W astro looks—do NOT reject crisp dark space or panchromatic high-contrast B&W as `flat_dull_low_contrast` or `cheap_uniform_tint_wash`!"""


def _img_b64(path: Path, max_side: int = 896) -> str:
    with Image.open(str(path)) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def tools_for_mode(mode: str, pool: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Expose only tools valid for the current editing domain."""
    src = pool if pool is not None else OLLAMA_TOOLS
    if mode == "deep_sky":
        excluded = {"photo_set_raw", "photo_night_sky_stretch"}
    elif mode == "nightscape":
        excluded = {"photo_astro_process"}
    else:
        excluded = {"photo_astro_process", "photo_night_sky_stretch"}
    return [t for t in src if t["function"]["name"] not in excluded]


def _chat_structured_ollama(
    ollama_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    schema: Dict[str, Any],
    temperature: float = 0.20,
    num_predict: int = 1024,
) -> Dict[str, Any]:
    """Structured JSON call routed through the unified local/cloud provider client."""
    eff_cfg = dict(cfg) if cfg else {}
    if eff_cfg.get("provider", "ollama") == "ollama" and ollama_url and not eff_cfg.get("base_url"):
        eff_cfg["ollama_url"] = ollama_url
    return chat_json(
        eff_cfg,
        messages,
        model=model,
        schema=schema,
        temperature=temperature,
        num_predict=num_predict,
        timeout=180,
        retries=2,
    )


def _sanitize_look_spec(spec: Dict[str, Any], mode: str = "normal") -> Dict[str, Any]:
    """Pure schema/unit normalization ONLY (zero silent overrides of AI style choices — Vision Audit rejects flawed looks instead!)."""
    out = dict(spec)
    if out.get("name"):
        out["name"] = re.sub(r"^\s*look\s*\d+\s*[:/\-–—]\s*", "", str(out["name"]), flags=re.IGNORECASE).strip() or "Custom Look"
    # Normalize accidental Lightroom -100..+100 WB / clarity values into natural pipeline scales
    for k, div, lo, hi in (
        ("temp", 150.0, -0.32, 0.32),
        ("tint", 150.0, -0.22, 0.22),
        ("clarity", 100.0, -0.25, 0.48),
    ):
        if k in out and out[k] is not None:
            try:
                v = float(out[k])
                if abs(v) > 1.0:
                    v = v / div
                out[k] = round(max(lo, min(hi, v)), 4)
            except Exception:
                out[k] = 0.0

    for hue_k, sat_k, max_sat in (
        ("shadow_hue", "shadow_sat", 0.34),
        ("mid_hue", "mid_sat", 0.22),
        ("hi_hue", "hi_sat", 0.25),
    ):
        if hue_k in out and out[hue_k] is not None:
            try:
                hv = float(out[hue_k])
                if 0.0 < abs(hv) <= 1.0:
                    hv *= 360.0
                out[hue_k] = round(hv % 360.0, 1)
            except Exception:
                pass
            if out.get(sat_k) is not None:
                try:
                    out[sat_k] = round(max(0.0, min(max_sat, float(out[sat_k]))), 4)
                except Exception:
                    out[sat_k] = 0.0
        elif float(out.get(sat_k) or 0.0) > 1e-4:
            # Avoid unintended 0 deg (Red) if the model omitted the hue key entirely
            out[sat_k] = 0.0

    if not bool(out.get("monochrome")):
        out["bw_filter"] = "neutral"
    if "grain" in out and out["grain"] is not None:
        try:
            out["grain"] = round(max(0.0, min(0.02, float(out["grain"]))), 4)
        except Exception:
            out["grain"] = 0.0
    if "vignette" in out and out["vignette"] is not None:
        try:
            v = float(out["vignette"])
            out["vignette"] = max(-0.35, min(0.0, -v if v > 0.0 else v))
        except Exception:
            out["vignette"] = 0.0
    return out


def _dispatch_tool(sess: PhotoSession, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    args = {k: v for k, v in (args or {}).items() if k != "reason"}
    if name == "photo_set_raw":
        rt = sess.recipe.get("rt_params") or {}
        cleaned = {k: v for k, v in args.items() if v is not None and (v != 0 or rt.get(k, 0) != 0)}
        if not cleaned:
            cleaned = {k: v for k, v in args.items() if v is not None}
        return sess.set_raw(cleaned)
    if name == "photo_tone_eq":
        eq_keys = ("blacks", "shadows", "midtones", "highlights")
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in eq_keys):
            raise ValueError("Specify at least one non-zero tone_eq value (blacks, shadows, midtones, highlights).")
        op: Dict[str, Any] = {"kind": "tone_eq", **{k: float(args.get(k, 0.0) or 0.0) for k in eq_keys}}
        return sess.add_local_op(op, f"tone_eq({', '.join(f'{k}={float(op[k]):+.2f}' for k in eq_keys if abs(float(op[k])) > 1e-4)})")
    if name == "photo_night_sky_stretch":
        def _f(key: str, default: float) -> float:
            return float(args[key]) if args.get(key) is not None else default
        op = {
            "kind": "night_sky_stretch",
            "bg_subtract": _f("bg_subtract", 0.72),
            "asinh_strength": _f("asinh_strength", 5.0),
            "sky_vibrance": _f("sky_vibrance", 0.55),
            "airglow_clean": _f("airglow_clean", 0.45),
            "core_warmth": _f("core_warmth", 0.16),
            "sky_cool": _f("sky_cool", 0.16),
            "star_scale": _f("star_scale", 1.0),
            "space_floor": _f("space_floor", 0.034),
            "star_sigma_thr": _f("star_sigma_thr", 1.6),
            "sky_chroma_nr": _f("sky_chroma_nr", 2.0),
            "dust_clarity": _f("dust_clarity", 0.22),
            "dust_dehaze": _f("dust_dehaze", 0.08),
            "dust_shadows": _f("dust_shadows", -0.10),
            "dust_midtones": _f("dust_midtones", 0.10),
            "dust_white_boost": _f("dust_white_boost", 0.14),
            "dust_contrast": _f("dust_contrast", 0.22),
            "use_starnet": bool(args.get("use_starnet", True) if args.get("use_starnet") is not None else True),
        }
        return sess.add_local_op(op, f"night_sky_stretch(sub={op['bg_subtract']:.2f}, asinh={op['asinh_strength']:.1f}, starnet={op['use_starnet']})")
    if name == "photo_local_adjust":
        reg = args.get("region", "foreground")
        adj_keys = ("ev", "shadows", "highlights", "contrast", "temp_shift", "tint_shift", "saturation", "dehaze", "chroma_denoise")
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in adj_keys):
            raise ValueError("Specify at least one non-zero adjustment (e.g. ev, shadows, highlights, contrast, temp_shift, saturation, dehaze).")
        op = {"kind": "local_adjust", **args}
        return sess.add_local_op(op, f"local:{reg}")
    if name == "photo_calibrate_primaries":
        cal_keys = ("red_hue", "red_sat", "green_hue", "green_sat", "blue_hue", "blue_sat")
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-3 for k in cal_keys):
            raise ValueError("Specify at least one primary calibration shift (e.g. blue_hue=-15, green_hue=15).")
        op = {"kind": "calibrate_primaries", **{k: float(args.get(k, 0.0) or 0.0) for k in cal_keys}}
        return sess.add_local_op(op, "calibrate_primaries")
    if name == "photo_tone_curve":
        tc_keys = ("black_lift", "shadows", "midtones", "highlights", "contrast_s", "hl_rolloff", "white_boost")
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in tc_keys):
            raise ValueError("Specify at least one tone curve parameter (e.g. contrast_s=0.28, hl_rolloff=0.20, white_boost=0.18).")
        op = {"kind": "tone_curve", **{k: float(args.get(k, 0.0) or 0.0) for k in tc_keys}}
        return sess.add_local_op(op, f"tone_curve(S={op['contrast_s']:.2f}, wb={op['white_boost']:+.2f}, blk={op['black_lift']:+.3f})")
    if name == "photo_color_wheels":
        cw_keys = ("temp", "tint", "shadow_sat", "mid_sat", "hi_sat")
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in cw_keys):
            raise ValueError("Specify non-zero color wheel saturation/hue or temp/tint shifts.")
        op = {
            "kind": "color_wheels",
            **{k: float(args.get(k, 0.0) or 0.0) for k in ("temp", "tint", "shadow_hue", "shadow_sat", "mid_hue", "mid_sat", "hi_hue", "hi_sat")},
        }
        return sess.add_local_op(op, f"color_wheels(sh={op['shadow_hue']:.0f}, hi={op['hi_hue']:.0f})")
    if name == "photo_clarity":
        c_val = float(args.get("clarity", 0.0) or 0.0)
        d_val = float(args.get("dehaze", 0.0) or 0.0)
        if abs(c_val) < 1e-4 and d_val < 1e-4:
            raise ValueError("Specify non-zero clarity or dehaze.")
        op = {
            "kind": "clarity",
            "clarity": c_val,
            "dehaze": d_val,
            "sky_only": bool(args.get("sky_only", False)),
            "star_protect": bool(args.get("star_protect", False)),
        }
        return sess.add_local_op(op, f"clarity={c_val:+.2f}")
    if name == "photo_hsl_color":
        if not any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-3 for k in ("hue_shift", "sat_delta", "lum_delta")):
            raise ValueError("Specify non-zero hue_shift, sat_delta, or lum_delta for photo_hsl_color.")
        op = {"kind": "hsl_color", **args}
        return sess.add_local_op(op, f"hsl:{args.get('band', 'blues')}")
    if name == "photo_color_grade":
        valid_palettes = {"", "cool_shadow_warm_hi", "warm_shadow_cool_hi", "teal_orange", "blue_hour", "neutral_fade"}
        pal = str(args.get("palette", "") or "").strip()
        if pal not in valid_palettes:
            raise ValueError(
                f"Unknown palette '{pal}'. Allowed: cool_shadow_warm_hi, warm_shadow_cool_hi, teal_orange, blue_hour, neutral_fade — or use photo_color_wheels / photo_tone_eq."
            )
        has_chroma = any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in ("vibrance", "color_density"))
        has_num = has_chroma or any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in ("split_strength", "filmic_toe", "orton_glow", "grain", "vignette"))
        if not has_num:
            raise ValueError(
                "All numeric args are 0 on photo_color_grade. Specify non-zero vibrance/color_density/split_strength/filmic_toe/orton_glow/grain/vignette, or choose another tool / photo_finish."
            )
        if has_chroma:
            res_c = sess.add_local_op(
                {"kind": "film_chroma", "vibrance": float(args.get("vibrance", 0.0) or 0.0), "color_density": float(args.get("color_density", 0.0) or 0.0)},
                f"film_chroma(vib={float(args.get('vibrance', 0.0) or 0.0):+.2f})",
            )
            has_grade = bool(pal) or any(abs(float(args.get(k, 0.0) or 0.0)) > 1e-4 for k in ("split_strength", "filmic_toe", "orton_glow", "grain", "vignette"))
            if not has_grade:
                return res_c
        op = {"kind": "color_grade", **{k: v for k, v in args.items() if k not in {"vibrance", "color_density"}}}
        return sess.add_local_op(op, f"grade:{pal or 'finish'}")
    if name == "photo_crop_rotate":
        op = {"kind": "crop_rotate", **args}
        return sess.add_local_op(op, "crop_rotate")
    if name == "photo_heal_spot":
        op = {"kind": "heal_spot", **args}
        return sess.add_local_op(op, f"heal({args.get('x', 0.5)},{args.get('y', 0.5)})")
    if name == "photo_match_reference":
        op = {"kind": "match_reference", **args}
        return sess.add_local_op(op, f"match:{Path(str(args.get('ref_path', ''))).name}")
    if name == "photo_astro_process":
        return sess.astro_process(
            args.get("tool", "siril_ght"),
            float(args.get("arg1", 0.0) or 0.0),
            float(args.get("arg2", 0.0) or 0.0),
            str(args.get("mode", "") or ""),
        )
    if name == "photo_undo":
        return sess.undo()
    raise ValueError(f"Unknown tool: {name}")


def _trim_images(messages: List[Dict[str, Any]], keep_last: int = 2) -> None:
    img_turns = [i for i, m in enumerate(messages) if m.get("role") == "user" and m.get("images")]
    for old_idx in img_turns[:-keep_last]:
        messages[old_idx].pop("images", None)


def run_ollama_edit(
    input_path: str,
    prompt: str = "",
    mode: str = "auto",
    model: Optional[str] = None,
    max_steps: Optional[int] = None,
    output_dir: str = "",
    ref_path: str = "",
    unload_model: Optional[bool] = None,
    looks_count: int = 0,
    is_stack: bool = False,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    """Run closed-loop vision-guided editing (and optionally generate curated creative LUT looks)."""
    if looks_count and looks_count > 1:
        return run_ollama_looks(
            input_path=input_path,
            count=looks_count,
            prompt=prompt,
            mode=mode,
            model=model,
            output_dir=output_dir,
            ref_path=ref_path,
            unload_model=unload_model,
            is_stack=is_stack,
            provider=provider,
            base_url=base_url,
            api_key_env=api_key_env,
        )

    cfg = apply_provider_overrides(load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    chosen_model = prov_spec["model"]
    ollama_url = prov_spec["base_url"]
    steps_limit = int(max_steps or cfg.get("max_steps", 7))

    t0 = time.time()
    sess, open_info = PhotoSession.open(input_path, backend="ollama", mode=mode, is_stack=is_stack)
    print(f"[PhotoAI] Opened {Path(input_path).name} | mode={open_info['mode']} | model={chosen_model}")
    print(f"[PhotoAI] Start p50={open_info['stats']['lum_pct']['p50']} clip={open_info['stats']['highlight_clip_pct']}% crush={open_info['stats']['shadow_crush_pct']}%")

    is_raw_input = Path(input_path).suffix.lower() in RAW_EXTS and open_info["mode"] != "deep_sky"
    is_stack = bool(open_info.get("is_stack", False))
    stack_note = (
        f"\nAstro capture type: {'USER-CONFIRMED STACKED INTEGRATION' if is_stack else 'SINGLE-FRAME CAPTURE (NOT stacked — avoid pushing asinh/saturation beyond single-frame shot-noise limits!)'}."
        if open_info["mode"] in {"nightscape", "deep_sky"}
        else ""
    )
    goal = prompt.strip() or "Develop and grade this photo from scratch to full pro editorial quality with clean shadows, intentional foreground balance, natural color harmony, and zero halos or clipping."
    ref_ok = bool(ref_path and Path(ref_path).exists())
    ref_hint = f"\nVisual reference image attached from `{ref_path}` — study its white neutrality, shadow richness, and color palette cleanly without slapping flat tints." if ref_ok else ""
    rt_note = (
        f"\nRAW backend: `{open_info.get('raw_backend', 'rawtherapee')}` | DNG metadata: baseline_ev={open_info.get('dng_baseline_ev', 0.0)} EV, ISO={open_info.get('dng_iso')}, exp_s={open_info.get('dng_exposure_s')}, noise_profile={open_info.get('dng_noise_profile')}."
        f"\nCurrent neutral zeroed RAW params (`current_rt_params`): {json.dumps(open_info['current_rt_params'])}"
        if open_info.get("current_rt_params")
        else ""
    )
    probe_p = Path(open_info.get("probe_strip") or open_info["preview"])
    probe_exists = probe_p.name == "probe_strip.jpg" and probe_p.exists()
    vis_desc = (
        "Attached is a 3-panel diagnostic RAW probe strip: LEFT (-1.5 EV highlight headroom) | CENTER (0 EV strictly neutral RAW, zero hardcoded sliders) | RIGHT (+Shadow Probe revealing hidden foreground/stars/noise).\n"
        if probe_exists
        else ""
    )
    init_imgs = [_img_b64(probe_p if probe_exists else Path(open_info["preview"]), max_side=1152)]
    if ref_ok:
        init_imgs.append(_img_b64(Path(ref_path), max_side=896))
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Photo: {Path(input_path).name} (mode={open_info['mode']}, is_raw={is_raw_input}).\n"
                f"Goal: {goal}{ref_hint}{stack_note}{rt_note}\n"
                f"Telemetry: {json.dumps(open_info['stats'])}\n"
                f"{vis_desc}"
                + (
                    "Step 1: Analyze all 3 probe panels + telemetry and choose ALL RAW develop settings (`ev`, `shadows`, `highlights`, `contrast`, `black`, `temp_shift`, `tint_shift`, `luma_denoise`, `chroma_denoise`, `sharpen`) via JSON. Check `p01` (if `p01 > 0.04`, use POSITIVE `black` +150..+550 to cut haze — negative `black` lifts/washes!). On RawTherapee nightscapes, keep luma_denoise <= 10!"
                    if is_raw_input
                    else "Step 1: Analyze the frame and telemetry and choose your first editing tool (`photo_astro_process` if deep_sky) via JSON."
                )
            ),
            "images": init_imgs,
        },
    ]

    edit_schema = _edit_step_schema(open_info["mode"])
    finished_summary = ""
    step = 0
    empty_retries = 0
    finish_nudged = False
    last_call_sig = ""
    last_error_sig = ""
    last_stats = dict(open_info.get("stats") or {})
    while step < steps_limit:
        step += 1
        use_raw_schema = (step == 1 and is_raw_input)
        parsed = _chat_structured_ollama(
            ollama_url,
            chosen_model,
            messages,
            cfg,
            schema=RAW_DEVELOP_SCHEMA if use_raw_schema else edit_schema,
            temperature=0.20,
            num_predict=700,
        )
        if use_raw_schema:
            name = "photo_set_raw"
            args = {
                k: parsed[k]
                for k in ("ev", "shadows", "highlights", "contrast", "black", "temp_shift", "tint_shift", "luma_denoise", "chroma_denoise", "sharpen")
                if parsed.get(k) is not None
            }
            note = str(parsed.get("note", ""))
            print(f"[Step {step}] Vision ({parsed.get('exposure_need')}, {parsed.get('foreground_intent')}, {parsed.get('shadow_noise')}): {note[:140]}")
        else:
            name = str(parsed.get("tool", ""))
            args = parsed.get("args") or {}
            note = str(parsed.get("note", ""))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            print(f"[Step {step}] Vision ({parsed.get('tone_assessment')}, {parsed.get('color_assessment')}): {note[:140]}")

        messages.append({"role": "assistant", "content": json.dumps(parsed)})

        if name == "photo_finish":
            if not finish_nudged:
                used_ops = [op for op in sess.recipe.get("local_ops", []) if isinstance(op, dict)]
                used_kinds = {str(op.get("kind", "")) for op in used_ops}
                z0_pct = float((last_stats.get("adams_zones_pct") or {}).get("Z0", 0.0))
                p95_val = float((last_stats.get("lum_pct") or {}).get("p95", 1.0))
                clip_val = float(last_stats.get("highlight_clip_pct", 0.0))
                fg_p50_val = float(last_stats.get("fg_p50", 1.0))
                sky_hfc = float(((last_stats.get("native_1to1") or {}).get("sky") or {}).get("hf_chroma", 0.0))
                has_white_lift = any(
                    (op.get("kind") == "tone_curve" and float(op.get("white_boost", 0.0) or 0.0) > 0.05)
                    or (op.get("kind") == "tone_eq" and float(op.get("highlights", 0.0) or 0.0) > 0.15)
                    for op in used_ops
                )
                nudge_reasons: List[str] = []
                if open_info["mode"] == "nightscape":
                    if sky_hfc > 2.2:
                        nudge_reasons.append(f"1:1 native sky still shows heavy chroma confetti (`sky.hf_chroma={sky_hfc:.2f}`) — call `photo_set_raw(chroma_denoise=18, luma_denoise=4)` to activate chroma-only NR")
                    if "night_sky_stretch" not in used_kinds:
                        nudge_reasons.append("Sky has not run `photo_night_sky_stretch` (StarNet2 starless nebula stretch + 2D skyglow removal)")
                    if fg_p50_val < 0.055 and "tone_eq" not in used_kinds:
                        nudge_reasons.append(f"Night foreground sits dark (`fg_p50={fg_p50_val:.3f}`) without `photo_tone_eq` shadow sculpting")
                elif open_info["mode"] == "normal":
                    if z0_pct > 32.0 and "tone_eq" not in used_kinds and "local_adjust" not in used_kinds:
                        nudge_reasons.append(f"Foreground/shadow zone mass is still heavy (`Z0={z0_pct:.1f}%`) with no `photo_tone_eq` or `photo_local_adjust` recovery")
                    if p95_val < 0.74 and clip_val < 0.15 and not has_white_lift:
                        nudge_reasons.append(f"Highlights have clean headroom (`p95={p95_val:.3f}`, `clip={clip_val}%`) and haven't anchored white point (`white_boost` / `tone_eq` highlights)")
                if nudge_reasons:
                    finish_nudged = True
                    step -= 1
                    messages.append({
                        "role": "user",
                        "content": (
                            "Wait — quick pro quality check before finalizing: " + "; ".join(nudge_reasons) + ". "
                            "Apply the appropriate sculptural tool (`photo_tone_eq`, `photo_tone_curve(white_boost=...)`, `photo_local_adjust(region='linear_grad', y0=0.0, y1=0.52, ev=...)`, or `photo_night_sky_stretch`), OR re-call `photo_finish` if this dark mood is intentional."
                        ),
                    })
                    continue
            finished_summary = str(args.get("summary") or note or "Complete")
            print(f"[Step {step}] FINISH -> {finished_summary}")
            break

        cur_sig = f"{name}:{json.dumps(args, sort_keys=True)}"
        if cur_sig == last_call_sig and name != "photo_undo" and empty_retries < 2:
            empty_retries += 1
            step -= 1
            messages.append({
                "role": "user",
                "content": f"You already ran that exact `{name}` call! Either choose a DIFFERENT adjustment tool (e.g. `photo_tone_eq`, `photo_color_wheels`, `photo_tone_curve`, `photo_clarity`) or call `photo_finish` if ready.",
            })
            continue

        try:
            res = _dispatch_tool(sess, name, args)
            if res.get("status") == "APPLIED":
                last_call_sig = cur_sig
                last_error_sig = ""
            if res.get("after_stats") or res.get("stats"):
                last_stats = res.get("after_stats") or res.get("stats") or last_stats
        except Exception as exc:
            err_txt = str(exc)
            print(f"[Step {step}] {name} ERROR: {exc}")
            if cur_sig == last_error_sig:
                messages.append({
                    "role": "user",
                    "content": f"`{name}` FAILED AGAIN with the same invalid args ({err_txt}). DO NOT call `{name}` again; pick a DIFFERENT valid tool (`photo_tone_curve`, `photo_clarity`, `photo_hsl_color`, `photo_night_sky_stretch`) or call `photo_finish`.",
                })
                last_error_sig = cur_sig
                continue
            last_error_sig = cur_sig
            if empty_retries < 2:
                empty_retries += 1
                step -= 1
                messages.append({
                    "role": "user",
                    "content": f"Error running `{name}`: {err_txt}. Choose valid non-zero numeric args matching the tool contract, or pick another tool / `photo_finish`.",
                })
            continue

        status = res.get("status", "OK")
        print(f"[Step {step}] {name}({json.dumps(args)}) -> {status}")
        tool_payload = {k: v for k, v in res.items() if k not in {"compare", "detail_crops_1to1", "preview", "probe_strip"}}
        last_vis_path = Path(res.get("compare") or res.get("preview") or open_info["preview"])
        crops_vis_p = Path(res["detail_crops_1to1"]) if res.get("detail_crops_1to1") and Path(res["detail_crops_1to1"]).exists() else None
        step_imgs = [_img_b64(last_vis_path, max_side=960)]
        if crops_vis_p is not None:
            step_imgs.append(_img_b64(crops_vis_p, max_side=960))
        critique = (
            f"Tool `{name}` was REJECTED BY SAFETY GUARDRAIL ({res.get('guardrail_reason', '')}). Photo reverted. Try gentler numeric settings."
            if status == "REJECTED_BY_GUARDRAIL"
            else (
                f"Applied `{name}` -> result: {json.dumps(tool_payload)}.\n"
                "Inspect Image 1 (BEFORE | AFTER + RGB histograms)"
                + (" AND Image 2 (true 1:1 native crops: sky, mid/core, foreground — check grain, chroma confetti, color cast, softness, stars!)" if crops_vis_p else "")
                + ". If degraded, pick `photo_undo`; else refine or call `photo_finish`."
            )
        )
        messages.append({"role": "user", "content": critique, "images": step_imgs})
        _trim_images(messages, keep_last=1)

    saved = sess.save(output_dir=output_dir)
    if sess.recipe.get("local_ops"):
        saved["cube_lut"] = sess.export_lut()["cube_lut"]
    if not finished_summary:
        kept = [h.get("action", "") for h in sess.recipe.get("history", []) if h.get("accepted")]
        finished_summary = "; ".join(kept) if kept else "Completed AI-calibrated RAW edit"
    saved["summary"] = finished_summary
    saved["elapsed_s"] = round(time.time() - t0, 1)
    if prov_spec["provider"] == "ollama" and (unload_model is True or (unload_model is None and open_info["mode"] == "deep_sky")):
        unload_ollama(ollama_url, chosen_model)
    print(f"[PhotoAI] Done in {saved['elapsed_s']}s -> {saved['final_jpg']} (report: {saved['report_html']})")
    return saved


def run_ollama_looks(
    input_path: str,
    count: int = 4,
    prompt: str = "",
    mode: str = "auto",
    model: Optional[str] = None,
    output_dir: str = "",
    ref_path: str = "",
    unload_model: Optional[bool] = None,
    is_stack: bool = False,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    """
    4-Phase AI-Driven Randomized Multi-Look Colorist Workflow with Per-Look Audit + Remove & Redo:
    1) Phase 1 (Neutral RAW -> AI Foundation): AI inspects `-1.5 EV | 0 EV | +Shadow Probe` & decides ALL RAW develop settings (`photo_set_raw`) + clean foundation (`photo_tone_eq`/`photo_local_adjust`/`photo_astro_process`).
    2) Phase 2 (Randomized Proposal): Sample N non-repeating creative directions (editorial color, B&W split-tones, classic film, bold experimental) and generate unique looks at temperature=0.78.
    3) Phase 3 (Per-Look Vision Audit + Remove & Redo): Inspect EVERY look individually at 760px+ side-by-side vs Foundation (`audit_look_XX.jpg`) for focus preservation & pixel quality. Any degraded/repetitive look is rejected, discarded, and replaced with a fresh random direction (up to 2 retries/slot).
    4) Phase 4 (Full-Res Export): Render only verified looks at full native resolution (quality=98 JPG, 16-bit TIFF, 33x33x33 .cube LUT, looks_sheet.jpg, looks_gallery.html).
    """
    cfg = apply_provider_overrides(load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    chosen_model = prov_spec["model"]
    ollama_url = prov_spec["base_url"]
    n_looks = int(max(2, min(6, count)))

    t0 = time.time()
    sess, open_info = PhotoSession.open(input_path, backend="ollama", mode=mode, is_stack=is_stack)
    print(f"[PhotoAI Looks] Opened {Path(input_path).name} | mode={open_info['mode']} | is_stack={is_stack} | model={chosen_model} | target_looks={n_looks}")

    # ---------------- Phase 1: AI-Decided RAW Develop & Foundation ----------------
    is_raw_input = Path(input_path).suffix.lower() in RAW_EXTS and open_info["mode"] != "deep_sky"
    probe_p = Path(open_info.get("probe_strip") or open_info["preview"])
    probe_exists = probe_p.name == "probe_strip.jpg" and probe_p.exists()
    rt_note = (
        f"DNG camera baseline metadata: {open_info.get('dng_baseline_ev', 0.0)} EV.\n"
        f"RAW backend: `{open_info.get('raw_backend', 'rawtherapee')}` | Current neutral zeroed RAW params: {json.dumps(open_info['current_rt_params'])}\n"
        if open_info.get("current_rt_params")
        else ""
    )
    user_goal = prompt.strip() or f"Create {n_looks} genuinely distinct, gallery-grade creative LUTs & B&W looks for this image."
    if ref_path:
        user_goal += f" (Optional style reference at `{ref_path}`)."

    found_preview_path = Path(open_info["preview"])
    found_stats = dict(open_info["stats"])
    raw_developed = False
    found_step_schema = _foundation_step_schema(open_info["mode"])
    found_msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": LOOKS_FOUNDATION_PROMPT},
        {
            "role": "user",
            "content": (
                f"Photo: {Path(input_path).name} (mode={open_info['mode']}, is_raw={is_raw_input}).\n"
                f"Goal: {user_goal}\n"
                f"{rt_note}"
                f"Telemetry: {json.dumps(open_info['stats'])}\n"
                + (
                    "Attached 3-panel `probe_strip`: LEFT (-1.5 EV highlight latitude) | CENTER (0 EV neutral RAW, zero hardcoded values) | RIGHT (+Shadow Probe).\n"
                    if probe_exists
                    else ""
                )
                + (
                    "Step 1: Inspect MID & RIGHT panels carefully (check foreground tents/terrain detail, white balance tint, & noise in Shadow Probe) and output JSON choosing RAW develop settings (`ev`, `shadows`, `highlights`, `contrast`, `black`, `temp_shift`, `luma_denoise`, `chroma_denoise`, `sharpen`)."
                    if is_raw_input
                    else "Step 1: Inspect frame & telemetry and apply your first technical foundation tool (`photo_astro_process` if deep_sky) or select `photo_foundation_ready`."
                )
            ),
            "images": [_img_b64(probe_p if probe_exists else found_preview_path, max_side=1200)],
        },
    ]

    found_nudged = False
    for step in range(1, 5):
        use_raw = (step == 1 and is_raw_input)
        parsed = _chat_structured_ollama(
            ollama_url,
            chosen_model,
            found_msgs,
            cfg,
            schema=RAW_DEVELOP_SCHEMA if use_raw else found_step_schema,
            temperature=0.20,
            num_predict=650,
        )
        found_msgs.append({"role": "assistant", "content": json.dumps(parsed)})

        if use_raw:
            tname = "photo_set_raw"
            targs = {
                k: parsed[k]
                for k in ("ev", "shadows", "highlights", "contrast", "black", "temp_shift", "tint_shift", "luma_denoise", "chroma_denoise", "sharpen")
                if parsed.get(k) is not None
            }
            print(f"[Looks Phase1 Step {step}] RAW Vision ({parsed.get('exposure_need')}, {parsed.get('foreground_intent')}, {parsed.get('shadow_noise')}): {str(parsed.get('note', ''))[:130]}")
        else:
            tname = str(parsed.get("tool", ""))
            targs = parsed.get("args") or {}
            if isinstance(targs, str):
                try:
                    targs = json.loads(targs)
                except Exception:
                    targs = {}
            print(f"[Looks Phase1 Step {step}] Vision ({parsed.get('exposure_focus_state')}, {parsed.get('foreground_state')}): {str(parsed.get('note', ''))[:120]}")

        if tname == "photo_foundation_ready":
            if is_raw_input and not raw_developed and found_stats["lum_pct"]["p50"] < 0.09:
                found_msgs.append({
                    "role": "user",
                    "content": f"Foundation is still undeveloped 0 EV RAW (p50={found_stats['lum_pct']['p50']}). Call `photo_set_raw` first!",
                })
                continue
            if not found_nudged:
                f_kinds = {str(op.get("kind", "")) for op in sess.recipe.get("local_ops", []) if isinstance(op, dict)}
                fg_v = float(found_stats.get("fg_p50", 1.0))
                if open_info["mode"] == "nightscape" and "night_sky_stretch" not in f_kinds:
                    found_nudged = True
                    found_msgs.append({"role": "user", "content": "Before finalizing nightscape Foundation, run `photo_night_sky_stretch(use_starnet=True)` so Milky Way dust & stars separate from brown skyglow!"})
                    continue
                if open_info["mode"] == "nightscape" and fg_v < 0.055 and "tone_eq" not in f_kinds:
                    found_nudged = True
                    found_msgs.append({"role": "user", "content": f"Nightscape foreground sits dim (fg_p50={fg_v:.3f}). Consider a clean `photo_tone_eq` shadow lift so tents/ridge texture stay readable, OR re-confirm `photo_foundation_ready`."})
                    continue
            print(f"[Looks Phase1 Step {step}] FOUNDATION READY -> {targs.get('summary') or parsed.get('note', '')}")
            break

        try:
            res = _dispatch_tool(sess, tname, targs)
            if tname == "photo_set_raw":
                raw_developed = True
            new_stats = res.get("after_stats") or res.get("stats")
            if new_stats:
                found_stats = new_stats
            vis_attach = Path(res.get("compare") or res.get("preview") or found_preview_path)
            found_preview_path = Path(res.get("preview") or found_preview_path)
            print(f"[Looks Phase1 Step {step}] {tname}({json.dumps(targs)}) -> {res.get('status', 'OK')}")
            fg_desc = (
                f"fg_p50={found_stats['fg_p50']}, fg_crush={found_stats['fg_crush_pct']}%, sky_rb_spread={found_stats.get('sky_rb_spread')}"
                if "fg_p50" in found_stats
                else f"p25={found_stats['lum_pct']['p25']}, crush={found_stats['shadow_crush_pct']}%"
            )
            night_hint = (
                " Nightscape note: if brown skyglow masks Milky Way star/nebula colors (or sky_rb_spread < 0.07), call `photo_night_sky_stretch` BEFORE signaling `photo_foundation_ready` so sky colors shine cleanly!"
                if open_info["mode"] == "nightscape" and tname != "photo_night_sky_stretch"
                else ""
            )
            found_msgs.append({
                "role": "user",
                "content": (
                    f"Updated Foundation BEFORE (left) vs AFTER (right): p50={found_stats['lum_pct']['p50']}, "
                    f"{fg_desc}, clip={found_stats['highlight_clip_pct']}%.{night_hint} "
                    "If exposure, foreground detail, white balance, noise, sky colors, and highlights look balanced, choose `photo_foundation_ready`; otherwise refine cleanly."
                ),
                "images": [_img_b64(vis_attach, max_side=960)],
            })
            _trim_images(found_msgs, keep_last=1)
        except Exception as exc:
            print(f"[Looks Phase1 Step {step}] {tname} ERROR: {exc}")
            found_msgs.append({
                "role": "user",
                "content": f"Error applying `{tname}`: {exc}. Supply valid numeric parameters or choose `photo_foundation_ready` if clean.",
            })

    # Latest clean foundation snapshot for Phase 2 & Phase 3
    found_info = sess.inspect()
    found_preview_path = Path(found_info["preview"])
    found_stats = found_info["stats"]

    # ---------------- Phase 2: Randomized Multi-Look Proposal ----------------
    sampled = sess.sample_directions(count=n_looks, include_editorial=True)
    directions = sampled["directions"]
    used_tags: set[str] = {str(d["tag"]) for d in directions if d.get("tag")}
    dirs_text = "\n".join(
        f"  Look {i+1} [{d['cat']} | tag={d['tag']}]: {d['brief']}"
        for i, d in enumerate(directions)
    )
    print(f"[Looks Phase2] Sampled randomized deck: {[d['tag'] for d in directions]}")

    prop_schema = _looks_propose_schema()
    prop_imgs = [_img_b64(found_preview_path, max_side=1024)]
    ref_ok_looks = bool(ref_path and Path(ref_path).is_file())
    if ref_ok_looks:
        prop_imgs.append(_img_b64(Path(ref_path), max_side=896))
    prop_msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": LOOKS_PROPOSE_PROMPT},
        {
            "role": "user",
            "content": (
                f"Foundation Photo (`mode={open_info['mode']}`), Telemetry: {json.dumps(found_stats)}\n"
                f"Goal: {user_goal}"
                + ("\nReference style photo attached (second image) — borrow its tonal richness and clean color separation, NOT a flat tint!" if ref_ok_looks else "")
                + f"\n\nReturn JSON with EXACTLY {n_looks} custom looks matching these randomly sampled creative directions:\n"
                f"{dirs_text}\n\n"
                "Make sure every look uses pro film color science (`red_hue`/`green_hue`/`blue_hue` calibration, selective `hsl` band tweaks, `color_density`, `vibrance`, `hl_rolloff`, subtle `shadow_sat`/`hi_sat` so snow/stars stay clean, `monochrome+bw_filter` for B&W, `bleach_bypass`/`cross_process` for experimental, `sky_only_clarity`/`star_protect` for night sky)."
            ),
            "images": prop_imgs,
        },
    ]

    proposed_looks: List[Dict[str, Any]] = []
    for _attempt in range(3):
        remaining = n_looks - len(proposed_looks)
        if remaining <= 0:
            break
        pparsed = _chat_structured_ollama(
            ollama_url,
            chosen_model,
            prop_msgs,
            cfg,
            schema=prop_schema,
            temperature=0.78,
            num_predict=2400,
        )
        prop_msgs.append({"role": "assistant", "content": json.dumps(pparsed)})
        raw_list = pparsed.get("looks") or []
        if isinstance(raw_list, list):
            for lk in raw_list[:remaining]:
                if isinstance(lk, dict) and lk.get("name"):
                    idx_d = len(proposed_looks)
                    if idx_d < len(directions) and not lk.get("direction_tag"):
                        lk["direction_tag"] = directions[idx_d]["tag"]
                    proposed_looks.append(_sanitize_look_spec(lk, mode=open_info["mode"]))
        if len(proposed_looks) < n_looks:
            need_dirs = directions[len(proposed_looks):n_looks]
            need_txt = "\n".join(f"  Look {len(proposed_looks)+i+1} [{d['cat']} | tag={d['tag']}]: {d['brief']}" for i, d in enumerate(need_dirs))
            prop_msgs.append({
                "role": "user",
                "content": f"Need {n_looks - len(proposed_looks)} more AI-designed look(s) matching:\n{need_txt}",
            })

    if not proposed_looks:
        raise RuntimeError(f"Model {chosen_model} failed to propose AI-generated looks.")

    # ---------------- Phase 3: Per-Look Vision Audit + Remove & Redo ----------------
    kept_looks: List[Dict[str, Any]] = []
    critiques_summary: List[str] = []
    redo_schema = _looks_replacement_schema()

    for slot_idx in range(len(proposed_looks)):
        slot = slot_idx + 1
        candidate = dict(proposed_looks[slot_idx])
        best_safe_fallback: Optional[Dict[str, Any]] = None
        dropped = False

        for attempt in range(2):
            audit = sess.audit_look_candidate(candidate, index=slot, kept_specs=kept_looks)
            hard_fail_reasons: List[str] = []
            if not audit["guardrail_ok"]:
                hard_fail_reasons.append(f"Guardrail failed: {audit['guardrail_reason']}")
            if audit["too_similar"]:
                hard_fail_reasons.append(
                    f"Too similar to already-kept look (distance={audit['min_distance_to_others']})"
                )

            fg_audit_txt = (
                f"fg_p50={found_stats['fg_p50']}, fg_crush={found_stats['fg_crush_pct']}%, sky_rb_spread={found_stats.get('sky_rb_spread')}, sky_gm_spread={found_stats.get('sky_gm_spread')}"
                if "fg_p50" in found_stats
                else f"p25={found_stats['lum_pct']['p25']}, crush={found_stats['shadow_crush_pct']}%, hi_sat_mean={found_stats.get('hi_sat_mean')}"
            )
            audit_msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": LOOKS_AUDIT_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"AUDIT Slot {slot}/{len(proposed_looks)} (mode={open_info['mode']}, tag={candidate.get('direction_tag', '')}, attempt {attempt+1}/2): `{candidate.get('name', f'Look {slot}')}`\n"
                        f"Style intent: {candidate.get('style_note', '')} | monochrome={bool(candidate.get('monochrome'))} "
                        f"| bleach_bypass={candidate.get('bleach_bypass', 0)} | cross_process={candidate.get('cross_process', 0)}\n"
                        f"Foundation stats: p50={found_stats['lum_pct']['p50']}, {fg_audit_txt}, clip={found_stats['highlight_clip_pct']}%, hi_sat_mean={found_stats.get('hi_sat_mean')}\n"
                        f"Audit Look stats: {json.dumps(audit['stats'])}\n"
                        f"Guardrail OK={audit['guardrail_ok']} | MinDistanceToKept={audit['min_distance_to_others']} | TooSimilar={audit['too_similar']}\n"
                        + (f"AUTOMATIC HARD FLAGS: {'; '.join(hard_fail_reasons)}\n" if hard_fail_reasons else "")
                        + "Compare LEFT (Foundation) vs RIGHT (Audit Look) + RGB histograms honestly. Return JSON verdict (`keep` or `reject_and_redo`)."
                    ),
                    "images": [_img_b64(Path(audit["audit_sheet"]), max_side=960)],
                },
            ]

            verdict_data = _chat_structured_ollama(
                ollama_url,
                chosen_model,
                audit_msgs,
                cfg,
                schema=LOOKS_AUDIT_VERDICT_SCHEMA,
                temperature=0.15,
                num_predict=420,
            )
            tint_bad = verdict_data.get("color_craft") in {"cheap_uniform_tint_wash", "dyed_highlights_or_flat_mono_sky"}
            accepted_by_vision = (
                verdict_data.get("verdict") == "keep"
                and bool(verdict_data.get("focus_preserved", False))
                and bool(verdict_data.get("quality_clean", False))
                and not tint_bad
                and not hard_fail_reasons
            )
            critique_txt = str(verdict_data.get("critique", ""))

            if audit["guardrail_ok"] and not audit["too_similar"]:
                best_safe_fallback = dict(candidate)

            if accepted_by_vision:
                candidate["verdict_critique"] = critique_txt
                kept_looks.append(candidate)
                critiques_summary.append(f"{candidate.get('name')}: {critique_txt}")
                print(f"[Looks Audit {slot}] KEEP '{candidate.get('name')}' (dist={audit['min_distance_to_others']}) -> {critique_txt[:110]}")
                break

            reject_reason = "; ".join(hard_fail_reasons) if hard_fail_reasons else f"[{verdict_data.get('subject_focus')}/{verdict_data.get('color_craft')}/{verdict_data.get('tonal_and_color_craft')}] {critique_txt}"
            print(f"[Looks Audit {slot}] REJECT & REDO '{candidate.get('name')}' (try {attempt+1}/2): {reject_reason[:140]}")

            if attempt >= 1:
                if best_safe_fallback is not None:
                    best_safe_fallback["verdict_critique"] = f"Retained best safe attempt after retry ({critique_txt[:80]})"
                    kept_looks.append(best_safe_fallback)
                    critiques_summary.append(f"{best_safe_fallback.get('name')}: retained safe attempt")
                else:
                    dropped = True
                    print(f"[Looks Redo {slot}] Dropped unsafe slot after retry")
                break

            # Draw an unused randomized direction and ask AI to replace completely
            fresh_pool = sess.sample_directions(count=1, exclude_tags=list(used_tags), include_editorial=False)
            fresh_dir = fresh_pool["directions"][0]
            used_tags.add(str(fresh_dir["tag"]))
            print(f"[Looks Redo {slot}] Fresh randomized brief -> [{fresh_dir['cat']} | {fresh_dir['tag']}]")

            redo_msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": LOOKS_PROPOSE_PROMPT},
                {
                    "role": "user",
                    "content": "\n".join([
                        f"Your previous candidate `{candidate.get('name')}` for Slot {slot} was REMOVED because:",
                        f"  {reject_reason}",
                        "",
                        "Invent ONE brand-new look guided by this fresh randomized direction:",
                        f"  [{fresh_dir['cat']} | tag={fresh_dir['tag']}]: {fresh_dir['brief']}",
                        (
                            "IMPORTANT: Because this is a B&W/Monochrome direction, you MUST set monochrome=true, choose an optical bw_filter, and give strong contrast_s (0.22..0.42) + optional split-tone shadow_hue/hi_hue so the B&W transformation is unmistakable!"
                            if fresh_dir["cat"] == "bw"
                            else "Commit clearly via `red_hue`/`green_hue`/`blue_hue` calibration, selective `hsl` band tweaks, `vibrance`, `color_density`, `hl_rolloff`, `bleach_bypass`/`cross_process`, and ONLY subtle split-toning so white snow/stars stay crisp without a cellophane tint wash!"
                        ),
                        f"Ensure sharp subject focus, clean uncrushed shadows/highlights, and distinct look from kept looks: {[k.get('name') for k in kept_looks]}.",
                        "Return JSON `{\"look\": {...}}` now.",
                    ]),
                    "images": [_img_b64(found_preview_path, max_side=960)],
                },
            ]
            replaced = False
            for _ra in range(2):
                rparsed = _chat_structured_ollama(
                    ollama_url,
                    chosen_model,
                    redo_msgs,
                    cfg,
                    schema=redo_schema,
                    temperature=0.80,
                    num_predict=1100,
                )
                new_lk = rparsed.get("look")
                if isinstance(new_lk, dict) and new_lk.get("name"):
                    new_lk["direction_tag"] = fresh_dir["tag"]
                    candidate = _sanitize_look_spec(new_lk, mode=open_info["mode"])
                    replaced = True
                    break
                redo_msgs.append({"role": "assistant", "content": json.dumps(rparsed)})
                redo_msgs.append({"role": "user", "content": "Return JSON with valid `look` object naming and styling the replacement."})
            if not replaced:
                if best_safe_fallback is not None:
                    best_safe_fallback["verdict_critique"] = "Retained prior safe look after redo parse failure"
                    kept_looks.append(best_safe_fallback)
                    critiques_summary.append(f"{best_safe_fallback.get('name')}: retained prior safe look")
                else:
                    dropped = True
                    print(f"[Looks Redo {slot}] Dropped rejected slot (no hardcoded fallback generated)")
                break
        if dropped:
            continue

    # ---------------- Phase 4: Final Full-Resolution Quality Export ----------------
    finalized_res = sess.create_looks(kept_looks, finalize=True)
    finished_summary = "; ".join(critiques_summary) or f"Exported {len(kept_looks)} vision-verified creative looks"

    if finalized_res.get("looks"):
        first_look = finalized_res["looks"][0]
        final_copy = sess.sdir / "final.jpg"
        if not final_copy.exists() and Path(first_look["jpg_abs"]).exists():
            shutil.copy2(first_look["jpg_abs"], final_copy)

    if prov_spec["provider"] == "ollama" and (unload_model is True or (unload_model is None and open_info["mode"] == "deep_sky")):
        unload_ollama(ollama_url, chosen_model)

    out_summary = {
        "session_id": sess.recipe["session_id"],
        "looks_sheet": finalized_res["looks_sheet"],
        "looks_gallery": finalized_res["looks_gallery"],
        "looks": [
            {
                "name": l["name"],
                "style_note": l["style_note"],
                "jpg": l["jpg_abs"],
                "tif_16bit": l.get("tif_abs", ""),
                "cube_lut": l["cube_abs"],
            }
            for l in finalized_res["looks"]
        ],
        "elapsed_s": round(time.time() - t0, 1),
        "summary": finished_summary,
    }
    print(f"[PhotoAI Looks] Done in {out_summary['elapsed_s']}s -> {out_summary['looks_gallery']}")
    return out_summary


def run_ollama_batch(
    input_dir: str,
    out_dir: str,
    prompt: str = "",
    mode: str = "auto",
    model: Optional[str] = None,
    max_steps: Optional[int] = None,
    limit: Optional[int] = None,
    resume: bool = True,
    ref_path: str = "",
    looks_count: int = 0,
    is_stack: bool = False,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> Dict[str, Any]:
    """Resume-safe batch folder runner using run_ollama_edit (supports --looks too)."""
    cfg = apply_provider_overrides(load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    eff_model = prov_spec["model"]
    in_p = Path(input_dir).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    state_p = out_p / "batch_state.json"
    if resume and state_p.exists():
        try:
            loaded_state = json.loads(state_p.read_text("utf-8"))
            state: Dict[str, Any] = loaded_state if isinstance(loaded_state, dict) and isinstance(loaded_state.get("items"), dict) else {"items": {}}
        except json.JSONDecodeError:
            state = {"items": {}}
    else:
        state = {"items": {}}

    files = [
        p for p in sorted(in_p.iterdir())
        if p.is_file() and (p.suffix.lower() in SUPPORTED_EXTS or is_fits_file(p))
    ]
    if limit and limit > 0:
        files = files[:limit]

    ok_n, skip_n, err_n = 0, 0, 0
    for idx, src in enumerate(files, 1):
        st = src.stat()
        sig = hashlib.sha256(f"{src.name}:{st.st_size}:{st.st_mtime:.1f}:{prompt}:{mode}:{prov_spec['provider']}:{eff_model}:{ref_path}:{looks_count}:{is_stack}".encode()).hexdigest()[:16]
        prev = state["items"].get(src.name)
        if resume and prev and prev.get("sig") == sig and prev.get("status") == "ok" and Path(prev.get("output", "")).exists():
            print(f"[{idx}/{len(files)}] SKIP: {src.name}")
            skip_n += 1
            continue
        print(f"\n[{idx}/{len(files)}] EDIT: {src.name}")
        try:
            res = run_ollama_edit(
                str(src), prompt=prompt, mode=mode, model=eff_model, max_steps=max_steps,
                output_dir=str(out_p), ref_path=ref_path, unload_model=False, looks_count=looks_count,
                is_stack=is_stack, provider=prov_spec["provider"], base_url=prov_spec["base_url"], api_key_env=prov_spec["api_key_env"] or None,
            )
            out_marker = res.get("looks_gallery") or res.get("final_jpg", "")
            state["items"][src.name] = {"sig": sig, "status": "ok", "output": out_marker, "report": res.get("report_html", "")}
            ok_n += 1
        except Exception as exc:
            print(f"  ERROR: {exc}")
            state["items"][src.name] = {"sig": sig, "status": "error", "error": str(exc)}
            err_n += 1
        state_tmp = state_p.with_name(f".{state_p.name}.tmp")
        state_tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(str(state_tmp), str(state_p))
    if prov_spec["provider"] == "ollama":
        unload_ollama(prov_spec["base_url"], eff_model)
    return {"processed": ok_n, "skipped": skip_n, "failed": err_n, "out_dir": str(out_p)}


def run_selftest(
    *,
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> int:
    """Verify neutral RawTherapee defaults, ColorLab (B&W/film .cube LUT roundtrip, audit, gallery), Siril, and configured LLM provider."""
    import tempfile
    import numpy as np
    from .astro_engine import run_siril
    from .color_lab import apply_calibrate_primaries, apply_color_only_grade, apply_cube_lut, bake_cube_lut
    from .config import find_exe
    from .image_io import save_jpg
    from .rawtherapee import default_rt_params

    cfg = apply_provider_overrides(load_config(), provider=provider, base_url=base_url, model=model, api_key_env=api_key_env)
    prov_spec = resolve_provider(cfg)
    rt_cli = find_exe(cfg, "rawtherapee_cli", "RAWTHERAPEE_CLI", [r"C:\Program Files\RawTherapee\5.13\rawtherapee-cli.exe"])
    if not rt_cli:
        raise RuntimeError("rawtherapee-cli.exe missing!")

    selftest_dir: Optional[Path] = None
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        rt_zero = default_rt_params(tp / "dummy.dng")
        assert all(rt_zero[k] == 0 for k in ("ev", "black", "contrast", "sharpen", "luma_denoise", "chroma_denoise", "vibrance")), (
            f"Expected strictly zero RAW defaults, got: {rt_zero}"
        )
        print(f"[Selftest] RawTherapee Neutral Zero Defaults OK: {rt_cli}")
        # 1) Verify grey neutrality + .cube 3D LUT roundtrip math across both color & B&W+bleach_bypass
        grey_patch = np.full((8, 8, 3), 0.50, dtype=np.float32)
        cal_grey = apply_calibrate_primaries(grey_patch, red_hue=20, green_hue=-25, blue_hue=-25, blue_sat=0.35)
        assert float(np.max(np.abs(cal_grey - 0.50))) < 1e-5, "Primary calibration tinted neutral grey!"

        grad_arr = np.linspace(0.05, 0.95, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
        for label, spec in [
            ("color", {"name": "Color Test", "temp": 0.12, "blue_hue": -18, "vibrance": 0.35, "color_density": 0.25, "contrast_s": 0.25, "white_boost": 0.14, "shadow_hue": 205, "shadow_sat": 0.14, "hi_hue": 38, "hi_sat": 0.12, "hsl": [{"band": "blues", "hue_shift": -8, "sat_delta": 0.15, "lum_delta": -0.10}]}),
            ("bw_bleach", {"name": "BW Bleach Test", "monochrome": True, "bw_filter": "red", "bleach_bypass": 0.35, "cross_process": 0.20, "contrast_s": 0.30, "shadow_hue": 215, "shadow_sat": 0.16, "hi_hue": 42, "hi_sat": 0.14}),
        ]:
            cube_p = tp / f"{label}.cube"
            bake_cube_lut(spec, cube_p, size=33)
            direct = apply_color_only_grade(grad_arr, spec)
            via_lut = apply_cube_lut(grad_arr, cube_p, strength=1.0)
            lut_err = float(np.max(np.abs(direct - via_lut)))
            assert lut_err < 0.025, f"LUT mismatch too high for {label}: {lut_err}"
        print("[Selftest] ColorLab Grey Neutrality + Color/HSL/Density & B&W/Film 3D .cube LUT Roundtrip OK")

        h, w = 512, 512
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        synth = np.zeros((h, w, 3), dtype=np.float32)
        is_sky = yy < 0.60
        synth[..., 0] = np.where(is_sky, 0.14, 0.06)
        synth[..., 1] = np.where(is_sky, 0.18, 0.07)
        synth[..., 2] = np.where(is_sky, 0.28, 0.05)
        rng = np.random.default_rng(7)
        stars = (rng.random((h, w)) > 0.992) & is_sky
        synth[stars] = 0.95
        img_p = tp / "synth.jpg"
        save_jpg(synth, img_p, max_side=512, quality=98)

        try:
            sess, info = PhotoSession.open(str(img_p), backend="selftest", mode="nightscape")
            selftest_dir = Path(info["session_dir"])
            assert "current_rt_params" in info and "sh_cast" in info["stats"]
            assert Path(info["probe_strip"]).exists(), "probe_strip missing!"
            dirs = sess.sample_directions(count=4)
            assert len(dirs["directions"]) == 4 and len({d["tag"] for d in dirs["directions"]}) == 4
            r1 = sess.add_local_op({"kind": "tone_eq", "shadows": 0.25, "blacks": -0.05}, "tone_eq")
            r_sky = sess.add_local_op({"kind": "night_sky_stretch", "bg_subtract": 0.55, "asinh_strength": 3.5, "sky_vibrance": 0.40}, "night_sky_stretch")
            assert r_sky["status"] == "APPLIED" and "sky_rb_spread" in r_sky["after_stats"]
            r2 = sess.add_local_op({"kind": "crop_rotate", "angle_deg": 2.0}, "crop_rotate")
            r3 = sess.undo()
            r4 = sess.redo()
            cand_a = {"name": "Silver Split BW", "style_note": "Selenium B&W", "monochrome": True, "bw_filter": "red", "contrast_s": 0.30, "white_boost": 0.15, "shadow_hue": 220, "shadow_sat": 0.18, "hi_hue": 42, "hi_sat": 0.14}
            cand_b = {"name": "Cobalt Cross", "style_note": "Bold film cross", "cross_process": 0.45, "contrast_s": 0.28, "bleach_bypass": 0.25, "sky_grad_ev": -0.22, "white_boost": 0.10}
            aud = sess.audit_look_candidate(cand_a, index=1, kept_specs=[cand_b])
            assert Path(aud["audit_sheet"]).exists() and aud["min_distance_to_others"] > 0.05
            lk = sess.create_looks([cand_a, cand_b], finalize=True)
            assert Path(lk["looks_sheet"]).exists() and Path(lk["looks_gallery"]).exists()
            assert Path(lk["looks"][0]["cube_abs"]).exists() and Path(lk["looks"][0]["jpg_abs"]).exists()
            with Image.open(lk["looks"][0]["jpg_abs"]) as out_im:
                assert max(out_im.size) >= 480, f"Expected full-res look output, got {out_im.size}"
            saved = sess.save()
            assert r1["status"] == "APPLIED" and r2["status"] == "APPLIED"
            assert r3["status"] == "UNDONE" and r4["status"] == "REDONE"
            assert Path(saved["final_jpg"]).exists()
            print("[Selftest] Probe Strip + Random Deck + Audit Sheet + Full-Res Looks Gallery + .cube Export OK")

            siril = find_exe(cfg, "siril_cli", "SIRIL_CLI", default_tool_paths("siril_cli"))
            if siril:
                out_s, out_lin, _ = run_siril(cfg, synth * 0.05, None, True, op="rmgreen")
                out_g, out_lin2, _ = run_siril(cfg, out_s, None, out_lin, op="ght", arg1=4.0, arg2=3.5)
                assert out_s.shape == synth.shape and out_g.shape == synth.shape and out_lin2 is False
                print(f"[Selftest] Siril CLI (rmgreen + ght) OK: {siril}")

            model_eff = prov_spec["model"]
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Inspect this nightscape and choose tool photo_tone_curve with contrast_s=0.3 and shadows=0.25.", "images": [_img_b64(img_p, 384)]},
            ]
            parsed = _chat_structured_ollama(
                prov_spec["base_url"], model_eff, msgs, cfg, schema=_edit_step_schema("nightscape"), temperature=0.15, num_predict=400
            )
            assert parsed.get("tool") and isinstance(parsed.get("args"), dict) and len(parsed["args"]) > 0, f"Bad structured LLM call: {parsed}"
            print(f"[Selftest] Vision+structured JSON OK ({prov_spec['provider']}/{model_eff}): {parsed['tool']} -> {parsed['args']}")
            if prov_spec["provider"] == "ollama":
                unload_ollama(prov_spec["base_url"], model_eff)
        finally:
            if selftest_dir is not None:
                shutil.rmtree(selftest_dir, ignore_errors=True)
    return 0
