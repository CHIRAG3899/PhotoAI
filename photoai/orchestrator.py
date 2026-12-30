"""Best-of-N candidate exploration, deterministic eval scoring, and fresh-context verifier.

Designed for single-GPU local rigs (e.g., 8 GB RTX 3060 Ti running `gemma4:e4b`):
- Branches fast float32 proxy variants from one RawTherapee render (zero extra RAW decodes).
- Scores every candidate deterministically across clipping, crush, hotspots, skyglow dome,
  shadow magenta/purple cast, chroma confetti, tonal span, and star retention.
- Hands a blind-labeled contact sheet (`A | B | C`) plus the user's exact verbatim prompt to
  a stateless verifier call (no builder history, no scores leaked) and arbitrates safely.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .color_lab import apply_tone_curve
from .image_io import luma
from .layers import analyze_spatial_zones, apply_layer_stack, normalize_layer


_LABELS = ("A", "B", "C", "D", "E")


def build_candidate_specs(
    base_layers: List[Dict[str, Any]],
    mode: str,
    n_candidates: int,
    *,
    is_noisy: bool = False,
) -> List[Dict[str, Any]]:
    """Build N distinct, non-destructive candidate specs branching from the builder's layers."""
    n = max(1, min(len(_LABELS), int(n_candidates)))
    is_astro = mode in {"nightscape", "deep_sky"}
    base = [normalize_layer(l) for l in (base_layers or []) if isinstance(l, dict)]

    specs: List[Dict[str, Any]] = [
        {"id": "A", "strategy": "builder_base", "layers": copy.deepcopy(base), "tone": {}, "post_ev": 0.0}
    ]
    if n == 1:
        return specs

    # B: Clean & protected (stronger highlight control / stronger skyglow dome subtraction)
    b_layers = copy.deepcopy(base)
    if is_astro:
        found_dome = False
        for lyr in b_layers:
            if "skyglow" in lyr["name"]:
                lyr["ops"]["sky_glow_clean"] = round(min(0.95, max(0.84, float(lyr["ops"].get("sky_glow_clean", 0.65)) + 0.22)), 3)
                lyr["opacity"] = round(min(1.0, max(0.90, float(lyr.get("opacity", 0.88)) + 0.08)), 3)
                found_dome = True
        if not found_dome:
            b_layers.append(normalize_layer({
                "name": "cand_b_skyglow",
                "mask": {"kind": "sky", "refine_guided": True},
                "ops": {"sky_glow_clean": 0.78},
                "blend_mode": "normal",
                "opacity": 0.88,
            }))
        specs.append({
            "id": "B",
            "strategy": "clean_sky_protected",
            "layers": b_layers,
            "tone": {"contrast_s": 0.05},
            "post_ev": -0.04,
        })
    else:
        matched_hl = False
        for lyr in b_layers:
            if "hl" in lyr["name"] or "hotspot" in lyr["name"] or "sky_grad" in lyr["name"]:
                lyr["ops"]["highlights"] = round(max(-1.0, float(lyr["ops"].get("highlights", 0.0)) - 0.18), 3)
                lyr["opacity"] = round(min(1.0, float(lyr.get("opacity", 0.85)) + 0.10), 3)
                matched_hl = True
        if not matched_hl:
            b_layers.append(normalize_layer({
                "name": "cand_b_hl_protect",
                "mask": {"kind": "lum_range", "lum_lo": 0.80, "lum_hi": 1.0, "feather": 0.14, "refine_guided": True},
                "ops": {"highlights": -0.28},
                "blend_mode": "luminosity",
                "opacity": 0.82,
            }))
        specs.append({
            "id": "B",
            "strategy": "highlight_protected",
            "layers": b_layers,
            "tone": {"hl_rolloff": 0.16, "contrast_s": 0.05},
            "post_ev": -0.08,
        })

    if n >= 3:
        # C: Open shadows & foreground detail (careful not to blow sky/highlights or lift grain)
        c_layers = copy.deepcopy(base)
        if is_astro:
            c_layers.append(normalize_layer({
                "name": "cand_c_fg_lift",
                "mask": {
                    "combine": "intersect",
                    "submasks": [
                        {"kind": "foreground", "refine_guided": True},
                        {"kind": "lum_range", "lum_lo": 0.015, "lum_hi": 0.28, "feather": 0.12, "refine_guided": True},
                    ],
                },
                "ops": {"shadows": 0.24 if is_noisy else 0.34, "chroma_nr": 1.6 if is_noisy else 0.0},
                "blend_mode": "normal",
                "opacity": 0.72,
            }))
            specs.append({
                "id": "C",
                "strategy": "open_foreground_detail",
                "layers": c_layers,
                "tone": {"contrast_s": 0.04},
                "post_ev": 0.04,
            })
        else:
            c_layers.append(normalize_layer({
                "name": "cand_c_shadow_open",
                "mask": {"kind": "lum_range", "lum_lo": 0.0, "lum_hi": 0.36, "feather": 0.16, "refine_guided": True},
                "ops": {"shadows": 0.24, "clarity": 0.0 if is_noisy else 0.06},
                "blend_mode": "normal",
                "opacity": 0.72,
            }))
            specs.append({
                "id": "C",
                "strategy": "open_shadow_detail",
                "layers": c_layers,
                "tone": {"contrast_s": 0.06, "white_boost": 0.04},
                "post_ev": 0.0,
            })

    if n >= 4:
        specs.append({
            "id": "D",
            "strategy": "crisp_contrast",
            "layers": copy.deepcopy(base),
            # Never apply negative black_lift on astro (crushes dark greens -> shadow_magenta cast).
            "tone": {"contrast_s": 0.10 if is_astro else 0.12, "black_lift": 0.0 if is_astro else -0.008, "hl_rolloff": 0.14},
            "post_ev": 0.0,
        })
    if n >= 5:
        specs.append({
            "id": "E",
            "strategy": "soft_neutral",
            "layers": copy.deepcopy(base),
            "tone": {"hl_rolloff": 0.22, "shadows": 0.08, "highlights": -0.06},
            "post_ev": -0.04,
        })
    return specs[:n]


def apply_candidate(
    rt_img: np.ndarray,
    spec: Dict[str, Any],
    sky_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Apply one candidate spec (layer stack + optional float32 EV & tone curve) identically at proxy or full res."""
    out, union_mask, sky_mask, _ = apply_layer_stack(rt_img, spec.get("layers") or [], sky_mask=sky_mask)
    post_ev = float(spec.get("post_ev") or 0.0)
    if abs(post_ev) > 1e-4:
        gain = float(2.0 ** np.clip(post_ev, -0.45, 0.30))
        out = np.clip(out * gain, 0.0, 1.0).astype(np.float32)
    tone = spec.get("tone") or {}
    if tone:
        out = apply_tone_curve(
            out,
            black_lift=float(tone.get("black_lift", 0.0)),
            shadows=float(tone.get("shadows", 0.0)),
            midtones=float(tone.get("midtones", 0.0)),
            highlights=float(tone.get("highlights", 0.0)),
            contrast_s=float(tone.get("contrast_s", 0.0)),
            hl_rolloff=float(tone.get("hl_rolloff", 0.0)),
            white_boost=float(tone.get("white_boost", 0.0)),
        )
    return np.ascontiguousarray(out, dtype=np.float32), union_mask, sky_mask


def score_candidate(
    img01: np.ndarray,
    metrics: Dict[str, Any],
    mode: str,
    zones: Dict[str, Any],
    *,
    base_p99: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministic objective quality score (higher = cleaner, max 100) with itemized penalties."""
    is_astro = mode in {"nightscape", "deep_sky"}
    # Start at 94.0 so the max +6.0 dynamic-span bonus reaches 100.0 without clamping away real penalties.
    score = 94.0
    penalties: Dict[str, float] = {}

    clip_pct = float(metrics.get("clip_pct", 0.0))
    if clip_pct > 0.05:
        pen = min(40.0, clip_pct * (22.0 if not is_astro else 28.0))
        penalties["clip"] = round(pen, 2)
        score -= pen

    crush_pct = float(metrics.get("crush_pct", 0.0))
    crush_thr = 32.0 if is_astro else 18.0
    if crush_pct > crush_thr:
        pen = min(28.0, (crush_pct - crush_thr) * 0.75)
        penalties["crush"] = round(pen, 2)
        score -= pen

    hfc = float(metrics.get("hf_chroma", 0.0))
    hfc_thr = 1.4 if is_astro else 1.8
    if hfc > hfc_thr:
        pen = min(22.0, (hfc - hfc_thr) * 6.0)
        penalties["chroma_noise"] = round(pen, 2)
        score -= pen

    if is_astro:
        glow = zones.get("sky_glow") or {}
        if glow.get("present"):
            diff = max(0.0, float(glow.get("center_minus_edge", 0.0)) - 0.06)
            pen = min(22.0, diff * 65.0)
            if pen > 0.2:
                penalties["skyglow"] = round(pen, 2)
                score -= pen

        # Shadow magenta/purple floor check on dark bottom strip
        sub = img01[::4, ::4]
        bot = sub[int(sub.shape[0] * 0.72) :]
        bl = luma(bot)
        sh_sel = (bl >= 0.008) & (bl <= 0.14)
        if int(sh_sel.sum()) >= 40:
            sh_rgb = bot[sh_sel].mean(axis=0)
            g_val = max(1e-4, float(sh_rgb[1]))
            rg, bg = float(sh_rgb[0]) / g_val, float(sh_rgb[2]) / g_val
            if rg > 1.32 and bg > 1.55:
                pen = min(18.0, (rg - 1.25) * 16.0 + (bg - 1.45) * 6.0)
                penalties["shadow_magenta"] = round(pen, 2)
                score -= pen

        # Prevent dark candidates from cheating skyglow/noise by collapsing pinpoint stars!
        p99 = float(metrics.get("p99", 0.0))
        if base_p99 is not None and base_p99 > 0.18 and p99 < base_p99 * 0.80:
            pen = min(20.0, (base_p99 * 0.80 - p99) * 80.0)
            penalties["star_dim"] = round(pen, 2)
            score -= pen
    else:
        for b in zones.get("hotspots") or []:
            hp98 = float(b.get("p98", 0.0))
            hc = float(b.get("clip_pct", 0.0))
            if hp98 > 0.88 or hc > 0.5:
                pen = min(18.0, max(0.0, hp98 - 0.86) * 60.0 + hc * 0.4)
                penalties["hotspot"] = round(penalties.get("hotspot", 0.0) + pen, 2)
                score -= pen

    # Modest dynamic-span bonus rewards open shadows + clean highlights without clipping.
    span = float(metrics.get("p95", 0.0)) - float(metrics.get("p05", 0.0))
    bonus = min(6.0, max(0.0, span * (9.0 if is_astro else 6.0)))
    score = round(float(np.clip(score + bonus, 0.0, 100.0)), 2)
    return {"score": score, "penalties": penalties, "span_bonus": round(bonus, 2)}


def make_blind_candidate_sheet(candidates: List[Tuple[str, np.ndarray]], max_panel: int = 440) -> np.ndarray:
    """Render a blind-labeled horizontal strip (`A | B | C ...`) with NO strategy names or scores leaked."""
    ims: List[Tuple[str, Image.Image]] = []
    for cid, arr in candidates:
        im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
        im.thumbnail((max_panel, max_panel), Image.Resampling.LANCZOS)
        ims.append((cid, im))
    gap, top_h = 8, 24
    tw = sum(im.width for _, im in ims) + gap * (len(ims) - 1)
    th = max(im.height for _, im in ims) + top_h
    cv = Image.new("RGB", (tw, th), (18, 20, 24))
    dr = ImageDraw.Draw(cv)
    x = 0
    for cid, im in ims:
        dr.text((x + 8, 5), f"CANDIDATE {cid}", fill=(220, 232, 245))
        cv.paste(im, (x, top_h))
        x += im.width + gap
    return np.asarray(cv, dtype=np.float32) / 255.0


def run_best_of_n(
    rt_proxy: np.ndarray,
    base_layers: List[Dict[str, Any]],
    mode: str,
    n_candidates: int,
    *,
    is_noisy: bool,
    sky_mask: Optional[np.ndarray],
    measure_fn: Callable[[np.ndarray], Dict[str, Any]],
    b64_fn: Callable[[np.ndarray, int], str],
    ollama_json_fn: Callable[..., Dict[str, Any]],
    ollama_url: str,
    model: str,
    user_prompt: str = "",
) -> Dict[str, Any]:
    """
    Generate N proxy candidates, rank with deterministic evals, ask a fresh-context blind verifier
    to pick the winner, and apply an eval guardrail so the verifier can never pick a clipped/noisy outlier.
    """
    specs = build_candidate_specs(base_layers, mode, n_candidates, is_noisy=is_noisy)
    eval_rows: List[Dict[str, Any]] = []
    rendered: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]] = []
    base_p99: Optional[float] = None

    for sp in specs:
        img, mask, sky_mask = apply_candidate(rt_proxy, sp, sky_mask=sky_mask)
        m = measure_fn(img)
        if base_p99 is None:
            base_p99 = float(m.get("p99", 0.0))
        z = analyze_spatial_zones(img, mode=mode, sky_mask=sky_mask)
        ev = score_candidate(img, m, mode, z, base_p99=base_p99)
        rendered.append((sp, img, mask, m, ev))
        eval_rows.append({"id": sp["id"], "strategy": sp["strategy"], "score": ev["score"], "penalties": ev["penalties"]})

    # Deterministic leader
    ranked = sorted(rendered, key=lambda r: r[4]["score"], reverse=True)
    top_item = ranked[0]
    top_score = float(top_item[4]["score"])

    winner_item = top_item
    winner_source = "deterministic_only"
    verifier_pick = ""
    verifier_reason = ""

    if len(rendered) >= 2:
        # Shuffle visual display slots deterministically so position/example bias never favors builder_base (A).
        seed = int(np.round(float(np.mean(rt_proxy[::16, ::16])) * 1_000_000)) ^ (len(rendered) * 9973)
        order = list(range(len(rendered)))
        random.Random(seed).shuffle(order)
        slot_labels = list(_LABELS[: len(rendered)])
        slot_to_item = {slot_labels[pos]: rendered[orig_i] for pos, orig_i in enumerate(order)}
        sheet = make_blind_candidate_sheet([(slot_labels[pos], rendered[orig_i][1]) for pos, orig_i in enumerate(order)])
        valid_slots = list(slot_to_item.keys())
        intent_line = f' User request (verbatim): "{user_prompt}".' if user_prompt.strip() else ""
        prompt = (
            f"You are an independent final verifier for a {mode} photo.{intent_line} "
            f"Inspect blind candidates {', '.join(valid_slots)} left-to-right. "
            "Judge purely on visual quality: highlight retention, shadow detail, absence of color cast "
            "(no magenta/purple shadows, no flat tint), clean noise/grain, and natural sky/edge transitions. "
            f'Pick exactly one label from {valid_slots}. Return STRICT JSON ONLY: {{"winner":"<label>","reason":"1 short sentence"}}'
        )
        try:
            ans = ollama_json_fn(ollama_url, model, prompt, [b64_fn(sheet, 960)], temperature=0.1, num_predict=180)
            pick_slot = str((ans or {}).get("winner") or "").strip().upper()
            verifier_reason = str((ans or {}).get("reason") or "").strip()[:180]
            matched = slot_to_item.get(pick_slot)
            if matched is not None:
                verifier_pick = matched[0]["id"]
                pick_score = float(matched[4]["score"])
                pick_clip = float(matched[3].get("clip_pct", 0.0))
                pick_mag = float((matched[4].get("penalties") or {}).get("shadow_magenta", 0.0))
                top_mag = float((top_item[4].get("penalties") or {}).get("shadow_magenta", 0.0))
                mag_regression = (pick_mag > 6.0 and top_mag < 2.0)
                if pick_score >= top_score - 6.0 and pick_clip <= 1.0 and not mag_regression:
                    winner_item = matched
                    winner_source = "verifier"
                else:
                    winner_item = top_item
                    winner_source = "eval_guardrail"
        except Exception:
            winner_source = "deterministic_fallback"
        slot_map = {k: v[0]["id"] for k, v in slot_to_item.items()}
    else:
        slot_map = {}

    w_spec, w_img, w_mask, w_metrics, w_eval = winner_item
    return {
        "spec": w_spec,
        "image": w_img,
        "mask": w_mask,
        "sky_mask": sky_mask,
        "metrics": w_metrics,
        "eval_rows": eval_rows,
        "slot_map": slot_map,
        "winner_id": w_spec["id"],
        "winner_strategy": w_spec["strategy"],
        "winner_score": w_eval["score"],
        "winner_source": winner_source,
        "verifier_pick": verifier_pick,
        "verifier_reason": verifier_reason,
    }
