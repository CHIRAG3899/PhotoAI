"""Non-destructive PhotoAI session manager with recipe timeline, proxy caching, guardrails, and full-res export."""

from __future__ import annotations

import copy
import datetime
import html
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .astro_engine import run_siril, run_starnet_stretch
from .color_lab import (
    apply_creative_look,
    bake_cube_lut,
    compute_look_distance,
    render_looks_grid,
    render_per_look_audit,
    sample_random_directions,
    write_looks_gallery,
)
from .config import OUT_DIR, default_tool_paths, find_exe, load_config
from .image_io import (
    FITS_HEADER_KEYS,
    afits,
    build_sky_mask,
    detect_mode,
    display_image,
    read_image_master,
    save_jpg,
    save_tiff_16bit,
    write_fits_master,
)
from .local_ops import apply_local_ops
from .rawtherapee import build_pp3_bytes, default_rt_params, pp3_signature, render_with_rawtherapee
from .telemetry import check_guardrails, compute_telemetry, make_contact_sheet, make_detail_crops_1to1, make_probe_strip

try:
    import tifffile
except ImportError:
    tifffile = None


def _read_tif_or_img(path: Path) -> np.ndarray:
    if tifffile is not None and path.suffix.lower() in {".tif", ".tiff"}:
        arr = tifffile.imread(str(path))
        if arr.dtype == np.uint16:
            return np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
        if arr.dtype == np.uint8:
            return np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
        return np.clip(arr.astype(np.float32), 0.0, 1.0)
    with Image.open(str(path)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


class PhotoSession:
    """Manages non-destructive editing state inside out/<backend>/<session_id>/."""

    def __init__(self, sdir: Path, cfg: Optional[Dict[str, Any]] = None) -> None:
        self.sdir = Path(sdir).resolve()
        self.cfg = cfg or load_config()
        self.recipe_path = self.sdir / "recipe.json"
        self.recipe: Dict[str, Any] = json.loads(self.recipe_path.read_text("utf-8"))

    @classmethod
    def resolve(cls, session_or_id: str, backend: str = "local") -> "PhotoSession":
        p = Path(session_or_id)
        if p.exists() and (p / "recipe.json").exists():
            return cls(p)
        safe = "".join(c for c in session_or_id if c.isalnum() or c in "-_.")
        if ".." in safe:
            raise ValueError("Invalid session_id.")
        for base in (OUT_DIR / backend, OUT_DIR / "local", OUT_DIR / "antigravity", OUT_DIR):
            cand = base / safe
            if cand.exists() and (cand / "recipe.json").exists():
                return cls(cand)
        raise FileNotFoundError(f"Session not found: {session_or_id}")

    @classmethod
    def open(
        cls,
        input_path: str,
        backend: str = "local",
        mode: str = "auto",
        is_stack: bool = False,
    ) -> Tuple["PhotoSession", Dict[str, Any]]:
        src = Path(input_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Input photo not found: {src}")

        cfg = load_config()
        eff_mode = detect_mode(src, mode)
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        clean_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in src.stem)[:24].strip("_") or "photo"
        sid = f"{clean_stem}_{ts}_{uuid.uuid4().hex[:6]}"
        sdir = (OUT_DIR / backend / sid).resolve()
        sdir.mkdir(parents=True, exist_ok=True)

        preview_max = int(cfg.get("preview_max_side", 1280))
        recipe: Dict[str, Any] = {
            "session_id": sid,
            "backend": backend,
            "source": str(src),
            "mode": eff_mode,
            "is_stack": bool(is_stack),
            "raw_backend": "none",
            "rt_params": None,
            "local_ops": [],
            "astro_state_idx": 0,
            "is_linear": False,
            "fits_header": {},
            "undo_stack": [],
            "redo_stack": [],
            "history": [],
            "stats": {},
        }

        if eff_mode == "deep_sky":
            img, is_lin, hdr = read_image_master(src, linear=True)
            states_dir = sdir / "astro_states"
            states_dir.mkdir(exist_ok=True)
            np.save(str(states_dir / "s00.npy"), img.astype(np.float32))
            recipe["is_linear"] = bool(is_lin)
            if hdr is not None:
                recipe["fits_header"] = {k: hdr[k] for k in FITS_HEADER_KEYS if k in hdr}
            work_img = img
            work_lin = is_lin
        else:
            rt_params = default_rt_params(src, eff_mode)
            recipe["rt_params"] = rt_params
            recipe["raw_backend"] = "rawtherapee"
            rt_cli = find_exe(cfg, "rawtherapee_cli", "RAWTHERAPEE_CLI", default_tool_paths("rawtherapee_cli"))
            if not rt_cli:
                raise RuntimeError("rawtherapee-cli.exe not found.")
            work_img = render_with_rawtherapee(rt_cli, src, rt_params, max_side=preview_max)
            save_tiff_16bit(work_img, sdir / "rt_cache.tif")
            recipe["rt_cache_sig"] = pp3_signature(rt_params, preview_max)
            work_lin = False

        sky_mask, h_conf, _ = (
            build_sky_mask(work_img, work_lin, force=(eff_mode == "nightscape"))
            if eff_mode == "nightscape"
            else (None, 0.0, None)
        )
        if sky_mask is not None:
            save_jpg(np.stack([sky_mask, sky_mask, sky_mask], axis=-1), sdir / "sky_mask.jpg", max_side=1024, quality=85)

        disp = display_image(work_img, work_lin)
        save_jpg(disp, sdir / "original.jpg", max_side=preview_max, quality=92)
        save_jpg(disp, sdir / "preview.jpg", max_side=preview_max, quality=92)
        crops_init = sdir / "detail_crops_1to1.jpg"
        make_detail_crops_1to1(None, disp, crops_init, crop_size=400)
        save_tiff_16bit(work_img, sdir / "cur_work.tif") if not work_lin else None

        stats = compute_telemetry(work_img, work_lin, sky_mask, h_conf)
        rt_meta = recipe.get("rt_params") or {}
        dng_be = rt_meta.get("dng_baseline_ev")
        probe_boost = float(np.clip(dng_be if (dng_be and dng_be > 1.2) else (3.5 if stats["lum_pct"]["p50"] < 0.05 else 2.2), 1.5, 4.2))
        probe_path = make_probe_strip(work_img, work_lin, sdir / "probe_strip.jpg", high_boost_ev=probe_boost)
        recipe["stats"] = stats
        r_tmp = sdir / ".recipe.json.tmp"
        r_tmp.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        os.replace(str(r_tmp), str(sdir / "recipe.json"))

        sess = cls(sdir, cfg)
        return sess, {
            "session_id": sid,
            "session_dir": str(sdir),
            "mode": eff_mode,
            "is_stack": bool(is_stack),
            "raw_backend": recipe.get("raw_backend", "none"),
            "is_linear": work_lin,
            "dng_baseline_ev": dng_be,
            "dng_iso": rt_meta.get("dng_iso"),
            "dng_exposure_s": rt_meta.get("dng_exposure_s"),
            "dng_noise_profile": rt_meta.get("dng_noise_profile"),
            "preview": str(sdir / "preview.jpg"),
            "detail_crops_1to1": str(crops_init),
            "probe_strip": str(probe_path),
            "current_rt_params": sess._compact_rt_params(),
            "stats": stats,
        }

    def _compact_rt_params(self) -> Optional[Dict[str, Any]]:
        rt = self.recipe.get("rt_params")
        if not rt:
            return None
        keys = (
            "auto_exposure", "ev", "contrast", "black", "highlight_compr", "shadow_compr",
            "highlights", "shadows", "temp_shift", "tint_shift", "vibrance",
            "saturation", "local_contrast", "epd_strength", "dehaze",
            "luma_denoise", "chroma_denoise", "impulse_denoise", "sharpen",
            "capture_sharpen", "demosaic_method", "green_eq", "vignette", "wb_mode",
        )
        return {k: rt[k] for k in keys if k in rt}

    def _save_recipe(self) -> None:
        tmp = self.recipe_path.with_name(f".{self.recipe_path.name}.tmp")
        tmp.write_text(json.dumps(self.recipe, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.recipe_path))

    def _snapshot_state(self) -> Dict[str, Any]:
        return {
            "rt_params": copy.deepcopy(self.recipe.get("rt_params")),
            "local_ops": copy.deepcopy(self.recipe.get("local_ops", [])),
            "astro_state_idx": int(self.recipe.get("astro_state_idx", 0)),
            "is_linear": bool(self.recipe.get("is_linear", False)),
            "mode": self.recipe["mode"],
        }

    def _restore_snapshot(self, snap: Dict[str, Any]) -> None:
        self.recipe["rt_params"] = copy.deepcopy(snap.get("rt_params"))
        self.recipe["local_ops"] = copy.deepcopy(snap.get("local_ops", []))
        self.recipe["astro_state_idx"] = int(snap.get("astro_state_idx", 0))
        self.recipe["is_linear"] = bool(snap.get("is_linear", False))
        self.recipe["mode"] = snap.get("mode", self.recipe["mode"])

    def _fits_header(self) -> Any:
        hd = self.recipe.get("fits_header") or {}
        if not hd or afits is None:
            return None
        hdr = afits.Header()
        for k, v in hd.items():
            if k in FITS_HEADER_KEYS:
                hdr[k] = v
        return hdr

    def _get_base_working_image(self, full_res: bool = False) -> Tuple[np.ndarray, bool]:
        """Return base image before local_ops (cached 1280px RawTherapee TIFF or full-res render / deep_sky npy)."""
        mode = self.recipe["mode"]
        if mode == "deep_sky":
            idx = int(self.recipe.get("astro_state_idx", 0))
            npy_path = self.sdir / "astro_states" / f"s{idx:02d}.npy"
            return np.load(str(npy_path)).astype(np.float32), bool(self.recipe.get("is_linear", False))

        src = Path(self.recipe["source"])
        rt_params = self.recipe["rt_params"]
        rt_cli = find_exe(self.cfg, "rawtherapee_cli", "RAWTHERAPEE_CLI", default_tool_paths("rawtherapee_cli"))
        if not rt_cli:
            raise RuntimeError("rawtherapee-cli.exe not found.")
        if full_res:
            return render_with_rawtherapee(rt_cli, src, rt_params, max_side=None), False

        preview_max = int(self.cfg.get("preview_max_side", 1280))
        sig = pp3_signature(rt_params, preview_max)
        cache_path = self.sdir / "rt_cache.tif"
        if cache_path.exists() and self.recipe.get("rt_cache_sig") == sig:
            return _read_tif_or_img(cache_path), False

        arr = render_with_rawtherapee(rt_cli, src, rt_params, max_side=preview_max)
        save_tiff_16bit(arr, cache_path)
        self.recipe["rt_cache_sig"] = sig
        return arr, False

    def render_current(self, full_res: bool = False) -> Tuple[np.ndarray, bool, Optional[np.ndarray], float]:
        """Render current base + local_ops cleanly."""
        base_img, is_lin = self._get_base_working_image(full_res=full_res)
        ops = self.recipe.get("local_ops", [])
        sky_mask, h_conf, h_band = (
            build_sky_mask(base_img, is_lin, force=(self.recipe["mode"] == "nightscape"))
            if (
                self.recipe["mode"] == "nightscape"
                and any(
                    o.get("region") in {"sky", "foreground", "horizon"}
                    or o.get("kind") in {"night_sky_stretch", "layer", "layer_stack"}
                    for o in ops
                )
            )
            else (None, 0.0, None)
        )
        starnet_exe = find_exe(self.cfg, "starnet", "STARNET_EXE", default_tool_paths("starnet")) or ""
        out_img, sky_mask, _ = apply_local_ops(
            base_img, ops, sky_mask=sky_mask, horizon_band=h_band,
            starnet_exe=starnet_exe, cache_dir=self.sdir,
        )
        rt_p = self.recipe.get("rt_params") or {}
        rt_vig = float(rt_p.get("vignette", 0) or 0)
        if abs(rt_vig) > 1e-4 and self.recipe["mode"] != "deep_sky":
            out_img, _, _ = apply_local_ops(out_img, [{"kind": "color_grade", "vignette": rt_vig / 100.0}])
        if sky_mask is None and self.recipe["mode"] == "nightscape":
            sky_mask, h_conf, _ = build_sky_mask(out_img, is_lin, force=True)
        return out_img, is_lin, sky_mask, h_conf

    def _commit_change(self, action_desc: str, before_snap: Dict[str, Any], before_img: np.ndarray, before_lin: bool) -> Dict[str, Any]:
        after_img, after_lin, sky_mask, h_conf = self.render_current(full_res=False)
        before_stats = self.recipe["stats"]
        after_stats = compute_telemetry(after_img, after_lin, sky_mask, h_conf)
        guard_ok, guard_reason = check_guardrails(before_stats, after_stats, after_img, self.recipe["mode"], self.cfg)

        step_num = len(self.recipe["history"]) + 1
        cmp_name = f"step_{step_num:02d}_compare.jpg"
        cmp_path = self.sdir / cmp_name
        make_contact_sheet(before_img, before_lin, after_img, after_lin, cmp_path)
        crops_name = f"step_{step_num:02d}_1to1.jpg"
        crops_path = self.sdir / crops_name
        make_detail_crops_1to1(display_image(before_img, before_lin), display_image(after_img, after_lin), crops_path, crop_size=360)

        if not guard_ok:
            self._restore_snapshot(before_snap)
            self.recipe["history"].append({
                "step": step_num,
                "action": action_desc,
                "accepted": False,
                "reason": f"Guardrail rejected: {guard_reason}",
                "compare_file": cmp_name,
                "detail_crops_file": crops_name,
            })
            self._save_recipe()
            return {
                "session_id": self.recipe["session_id"],
                "status": "REJECTED_BY_GUARDRAIL",
                "action": action_desc,
                "guardrail_reason": guard_reason,
                "compare": str(cmp_path),
                "detail_crops_1to1": str(crops_path),
                "current_rt_params": self._compact_rt_params(),
                "stats": self.recipe["stats"],
            }

        self.recipe["undo_stack"].append(before_snap)
        self.recipe["redo_stack"] = []
        self.recipe["stats"] = after_stats
        self.recipe["history"].append({
            "step": step_num,
            "action": action_desc,
            "accepted": True,
            "reason": "Applied",
            "before_p50": before_stats["lum_pct"]["p50"],
            "after_p50": after_stats["lum_pct"]["p50"],
            "before_clip": before_stats["highlight_clip_pct"],
            "after_clip": after_stats["highlight_clip_pct"],
            "before_crush": before_stats["shadow_crush_pct"],
            "after_crush": after_stats["shadow_crush_pct"],
            "compare_file": cmp_name,
            "detail_crops_file": crops_name,
        })
        disp_after = display_image(after_img, after_lin)
        save_jpg(disp_after, self.sdir / "preview.jpg", max_side=int(self.cfg.get("preview_max_side", 1280)), quality=92)
        make_detail_crops_1to1(display_image(before_img, before_lin), disp_after, self.sdir / "detail_crops_1to1.jpg", crop_size=360)
        self._save_recipe()
        return {
            "session_id": self.recipe["session_id"],
            "status": "APPLIED",
            "step": step_num,
            "action": action_desc,
            "compare": str(cmp_path),
            "detail_crops_1to1": str(crops_path),
            "preview": str(self.sdir / "preview.jpg"),
            "current_rt_params": self._compact_rt_params(),
            "before_stats": before_stats,
            "after_stats": after_stats,
        }

    def set_raw(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update RawTherapee non-destructive develop parameters cleanly."""
        if self.recipe["mode"] == "deep_sky" or self.recipe.get("rt_params") is None:
            raise RuntimeError("set_raw applies to normal/nightscape sessions. For deep_sky FITS use astro_process or local_adjust.")
        before_snap = self._snapshot_state()
        before_img, before_lin, _, _ = self.render_current(full_res=False)

        rt = self.recipe["rt_params"]
        changed = []
        allowed = {
            "auto_exposure", "ev", "contrast", "brightness", "black", "highlight_compr", "shadow_compr",
            "highlights", "shadows", "temp_shift", "tint_shift", "vibrance", "saturation",
            "local_contrast", "epd_strength", "dehaze", "luma_denoise", "chroma_denoise",
            "impulse_denoise", "sharpen", "capture_sharpen", "demosaic_method", "green_eq",
            "vignette", "histogram_matching", "curve_mode", "wb_mode",
        }
        if updates.get("ev") is not None and updates.get("auto_exposure") is None:
            rt["auto_exposure"] = False
        for k, v in updates.items():
            if k in allowed and v is not None:
                rt[k] = v
                changed.append(f"{k}={v}")
        if not changed:
            raise ValueError("No valid RawTherapee parameters supplied.")
        return self._commit_change("raw: " + ", ".join(changed), before_snap, before_img, before_lin)

    def add_local_op(self, op: Dict[str, Any], label: str) -> Dict[str, Any]:
        """Append a non-destructive spatial mask, HSL, color grade, heal, crop, or style match op."""
        before_snap = self._snapshot_state()
        before_img, before_lin, _, _ = self.render_current(full_res=False)
        self.recipe.setdefault("local_ops", []).append(op)
        return self._commit_change(label, before_snap, before_img, before_lin)

    def astro_process(self, tool: str, arg1: float = 0.0, arg2: float = 0.0, mode: str = "") -> Dict[str, Any]:
        """Execute a deep-sky linear/stretch operation via Siril 1.4.6 or StarNet2."""
        if self.recipe["mode"] != "deep_sky":
            # Allow escalating a nightscape DNG to deep_sky master if explicitly requested
            src = Path(self.recipe["source"])
            img, is_lin, hdr = read_image_master(src, linear=True)
            states_dir = self.sdir / "astro_states"
            states_dir.mkdir(exist_ok=True)
            np.save(str(states_dir / "s00.npy"), img.astype(np.float32))
            self.recipe["mode"] = "deep_sky"
            self.recipe["astro_state_idx"] = 0
            self.recipe["is_linear"] = bool(is_lin)

        before_snap = self._snapshot_state()
        before_img, before_lin, _, _ = self.render_current(full_res=False)

        cur_idx = int(self.recipe["astro_state_idx"])
        cur_master = np.load(str(self.sdir / "astro_states" / f"s{cur_idx:02d}.npy")).astype(np.float32)
        cur_lin = bool(self.recipe["is_linear"])
        hdr = self._fits_header()

        t = tool.strip().lower()
        if t in {"siril_fixbanding", "siril_rmgreen", "siril_autoghs", "siril_ght", "siril_asinh", "siril_clahe"}:
            op = t.replace("siril_", "")
            out_arr, out_lin, note = run_siril(self.cfg, cur_master, hdr, cur_lin, op=op, arg1=arg1, arg2=arg2, mode=mode or "human")
        elif t == "starnet_stretch":
            out_arr, out_lin, note = run_starnet_stretch(
                self.cfg, cur_master, hdr, cur_lin,
                nebula_d=arg1 if arg1 > 0 else 2.6,
                star_scale=arg2 if arg2 > 0 else 0.72,
                stretch_mode=mode or "ght",
            )
        else:
            raise ValueError(f"Unknown astro tool: {tool}")

        new_idx = cur_idx + 1
        np.save(str(self.sdir / "astro_states" / f"s{new_idx:02d}.npy"), out_arr.astype(np.float32))
        self.recipe["astro_state_idx"] = new_idx
        self.recipe["is_linear"] = bool(out_lin)
        return self._commit_change(note, before_snap, before_img, before_lin)

    def undo(self) -> Dict[str, Any]:
        """Undo the last accepted edit step cleanly."""
        stack = self.recipe.get("undo_stack") or []
        if not stack:
            return {"session_id": self.recipe["session_id"], "status": "NOTHING_TO_UNDO", "preview": str(self.sdir / "preview.jpg"), "stats": self.recipe["stats"]}
        cur_snap = self._snapshot_state()
        prev_snap = stack.pop()
        self.recipe.setdefault("redo_stack", []).append(cur_snap)
        self._restore_snapshot(prev_snap)

        img, is_lin, sky_mask, h_conf = self.render_current(full_res=False)
        stats = compute_telemetry(img, is_lin, sky_mask, h_conf)
        self.recipe["stats"] = stats
        self.recipe["history"].append({"step": len(self.recipe["history"]) + 1, "action": "undo", "accepted": True, "reason": "Reverted to previous state"})
        save_jpg(display_image(img, is_lin), self.sdir / "preview.jpg", max_side=int(self.cfg.get("preview_max_side", 1280)), quality=92)
        self._save_recipe()
        return {"session_id": self.recipe["session_id"], "status": "UNDONE", "preview": str(self.sdir / "preview.jpg"), "current_rt_params": self._compact_rt_params(), "stats": stats}

    def redo(self) -> Dict[str, Any]:
        """Redo the most recently undone edit step."""
        rstack = self.recipe.get("redo_stack") or []
        if not rstack:
            return {"session_id": self.recipe["session_id"], "status": "NOTHING_TO_REDO", "preview": str(self.sdir / "preview.jpg"), "stats": self.recipe["stats"]}
        cur_snap = self._snapshot_state()
        next_snap = rstack.pop()
        self.recipe.setdefault("undo_stack", []).append(cur_snap)
        self._restore_snapshot(next_snap)

        img, is_lin, sky_mask, h_conf = self.render_current(full_res=False)
        stats = compute_telemetry(img, is_lin, sky_mask, h_conf)
        self.recipe["stats"] = stats
        self.recipe["history"].append({"step": len(self.recipe["history"]) + 1, "action": "redo", "accepted": True, "reason": "Restored undone state"})
        save_jpg(display_image(img, is_lin), self.sdir / "preview.jpg", max_side=int(self.cfg.get("preview_max_side", 1280)), quality=92)
        self._save_recipe()
        return {"session_id": self.recipe["session_id"], "status": "REDONE", "preview": str(self.sdir / "preview.jpg"), "current_rt_params": self._compact_rt_params(), "stats": stats}

    def inspect(self) -> Dict[str, Any]:
        """Return current recipe parameters, telemetry, and preview path."""
        return {
            "session_id": self.recipe["session_id"],
            "mode": self.recipe["mode"],
            "is_stack": bool(self.recipe.get("is_stack", False)),
            "raw_backend": self.recipe.get("raw_backend", "none"),
            "rt_params": self.recipe.get("rt_params"),
            "local_ops": self.recipe.get("local_ops", []),
            "history_count": len(self.recipe.get("history", [])),
            "preview": str(self.sdir / "preview.jpg"),
            "detail_crops_1to1": str(self.sdir / "detail_crops_1to1.jpg"),
            "stats": self.recipe.get("stats", {}),
        }

    def _write_report(self) -> Path:
        blocks = []
        for entry in self.recipe.get("history", []):
            ok = entry.get("accepted", True)
            bg = "#1f7a3e" if ok else "#b3261e"
            cmp_f = entry.get("compare_file", "")
            img_html = f'<img src="{html.escape(cmp_f)}" style="max-width:100%;border-radius:6px;margin-top:8px;" />' if (cmp_f and (self.sdir / cmp_f).exists()) else ""
            blocks.append(
                f'<div style="border:1px solid #30343e;border-radius:8px;padding:12px;margin:12px 0;background:#17191f;">'
                f'<div style="display:flex;justify-content:space-between;"><strong>Step {entry.get("step")} — {html.escape(str(entry.get("action","")))}</strong>'
                f'<span style="background:{bg};color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;">{"APPLIED" if ok else "REJECTED"}</span></div>'
                f'<p style="color:#a4adbd;margin:6px 0 0;">{html.escape(str(entry.get("reason","")))}</p>{img_html}</div>'
            )
        doc = (
            '<!doctype html><html><head><meta charset="utf-8"><title>PhotoAI Edit Report</title></head>'
            '<body style="font-family:Segoe UI,Arial,sans-serif;background:#0e1014;color:#e6eaf2;max-width:1160px;margin:24px auto;padding:0 16px;">'
            f'<h2>PhotoAI Edit Session: {html.escape(self.recipe["session_id"])}</h2>'
            f'<p><b>Source:</b> {html.escape(self.recipe["source"])} | <b>Mode:</b> {html.escape(self.recipe["mode"])}</p>'
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:16px 0;">'
            '<div><h4>Baseline Preview</h4><img src="original.jpg" style="max-width:100%;border-radius:6px;" /></div>'
            '<div><h4>Final Export</h4><img src="final.jpg" style="max-width:100%;border-radius:6px;" /></div></div>'
            + "".join(blocks) + "</body></html>"
        )
        rep = self.sdir / "report.html"
        rep.write_text(doc, encoding="utf-8")
        return rep

    def save(self, output_dir: str = "") -> Dict[str, Any]:
        """Render final full-resolution outputs (JPG, 16-bit TIFF, .pp3, FITS if deep-sky, and report.html)."""
        final_img, is_lin, _, _ = self.render_current(full_res=True)
        disp = display_image(final_img, is_lin)

        dest = Path(output_dir).resolve() if output_dir else self.sdir
        dest.mkdir(parents=True, exist_ok=True)
        stem = Path(self.recipe["source"]).stem

        jpg_path = dest / ("final.jpg" if dest == self.sdir else f"{stem}_edited.jpg")
        tif_path = dest / ("final_16bit.tif" if dest == self.sdir else f"{stem}_edited_16bit.tif")
        save_jpg(disp, jpg_path, max_side=0, quality=98)
        save_tiff_16bit(disp, tif_path)

        # Always keep a full-resolution session final.jpg for report.html
        if jpg_path != self.sdir / "final.jpg":
            save_jpg(disp, self.sdir / "final.jpg", max_side=0, quality=98)

        pp3_out = ""
        if self.recipe.get("rt_params") is not None:
            pp3_p = self.sdir / "recipe.pp3"
            pp3_p.write_bytes(build_pp3_bytes(self.recipe["rt_params"], max_side=None))
            pp3_out = str(pp3_p)

        fits_out = ""
        if self.recipe["mode"] == "deep_sky" and afits is not None:
            fits_p = self.sdir / "final.fits"
            write_fits_master(final_img, fits_p, self._fits_header())
            fits_out = str(fits_p)

        # Save 1:1 native-pixel diagnostic sheet so full-res sharpness/grain/stars are always inspectable!
        crops_p = self.sdir / "detail_crops_1to1.jpg"
        make_detail_crops_1to1(None, disp, crops_p, crop_size=400)

        self._save_recipe()
        rep = self._write_report()
        return {
            "session_id": self.recipe["session_id"],
            "mode": self.recipe["mode"],
            "final_jpg": str(jpg_path),
            "final_16bit_tif": str(tif_path),
            "detail_crops_1to1": str(crops_p),
            "recipe_pp3": pp3_out,
            "final_fits": fits_out,
            "report_html": str(rep),
            "stats": compute_telemetry(final_img, is_lin),
        }

    def export_lut(self, out_path: str = "", title: str = "") -> Dict[str, Any]:
        """Bake the session's current local grading pipeline into a 33x33x33 .cube 3D LUT."""
        point_kinds = {"wb_adjust", "calibrate_primaries", "film_chroma", "hsl_color", "tone_curve", "color_wheels", "color_grade", "creative_look"}
        point_ops = [op for op in self.recipe.get("local_ops", []) if op.get("kind") in point_kinds]
        target = Path(out_path).resolve() if out_path else (self.sdir / "session_grade.cube")
        n = 33
        vals = np.linspace(0.0, 1.0, n, dtype=np.float32)
        bb, gg, rr = np.meshgrid(vals, vals, vals, indexing="ij")
        lattice = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=-1).reshape(1, n * n * n, 3)
        # Strip spatial blurs (orton/grain/vignette) so the 3D LUT stays purely pointwise
        pure_ops = []
        for op in point_ops:
            c = copy.deepcopy(op)
            for sp_k in ("orton_glow", "halation_glow", "grain", "vignette", "clarity", "dehaze", "focal_pop", "focal_cx", "focal_cy", "sky_only_clarity", "star_protect", "sky_ev"):
                c.pop(sp_k, None)
            pure_ops.append(c)
        graded, _, _ = apply_local_ops(lattice, pure_ops)
        rgb = graded.reshape(-1, 3)
        lines = [
            f'TITLE "{(title or self.recipe["session_id"]).replace(chr(34), "")}"',
            f"LUT_3D_SIZE {n}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ]
        lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rgb)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(target))
        return {"session_id": self.recipe["session_id"], "cube_lut": str(target), "ops_baked": len(pure_ops)}

    def sample_directions(
        self, count: int = 4, exclude_tags: Optional[List[str]] = None, include_editorial: bool = True
    ) -> Dict[str, Any]:
        """Cryptographically sample diverse art directions (B&W split-tone, bold experimental, film, editorial)."""
        picked = sample_random_directions(
            count=count,
            mode=self.recipe["mode"],
            exclude_tags=exclude_tags,
            include_editorial=include_editorial,
        )
        return {"session_id": self.recipe["session_id"], "mode": self.recipe["mode"], "directions": picked}

    def audit_look_candidate(
        self,
        spec: Dict[str, Any],
        index: int = 1,
        kept_specs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Render a high-detail 760px side-by-side audit sheet (FOUNDATION | LOOK k) + diversity & guardrails."""
        base_img, is_lin, sky_mask, h_conf = self.render_current(full_res=False)
        if sky_mask is None and self.recipe["mode"] in {"normal", "nightscape"}:
            sky_mask, h_conf, _ = build_sky_mask(base_img, is_lin, force=(self.recipe["mode"] == "nightscape"))
        base_disp = display_image(base_img, is_lin)
        base_stats = compute_telemetry(base_disp, False, sky_mask, h_conf)

        name = str(spec.get("name") or f"Look {index}").strip()[:40]
        graded = apply_creative_look(base_disp, spec, sky_mask=sky_mask)
        l_stats = compute_telemetry(graded, False, sky_mask, h_conf)
        g_ok, g_reason = check_guardrails(base_stats, l_stats, graded, self.recipe["mode"], self.cfg)

        dist_to_base = compute_look_distance(graded, base_disp)
        is_bw = bool(spec.get("monochrome", False))
        dists_same_medium = []
        for prev_spec in (kept_specs or []):
            if bool(prev_spec.get("monochrome", False)) != is_bw:
                continue
            prev_img = apply_creative_look(base_disp, prev_spec, sky_mask=sky_mask)
            dists_same_medium.append(compute_look_distance(graded, prev_img))
        min_dist_kept = round(min(dists_same_medium), 4) if dists_same_medium else round(dist_to_base, 4)
        sim_thresh = 0.014
        too_similar = bool((dists_same_medium and min_dist_kept < sim_thresh) or dist_to_base < 0.003)

        audit_p = self.sdir / f"audit_look_{index:02d}.jpg"
        render_per_look_audit(base_disp, graded, name, audit_p, panel_max=760)
        return {
            "index": index,
            "name": name,
            "style_note": str(spec.get("style_note", "")),
            "audit_sheet": str(audit_p),
            "guardrail_ok": g_ok,
            "guardrail_reason": g_reason,
            "min_distance_to_others": min_dist_kept,
            "distance_to_base": round(dist_to_base, 4),
            "too_similar": too_similar,
            "stats": l_stats,
        }

    def create_looks(self, looks: List[Dict[str, Any]], finalize: bool = False) -> Dict[str, Any]:
        """
        Render one or more named creative look recipes onto the current foundation,
        run guardrails + diversity + telemetry per look, and generate looks_sheet.jpg
        (+ full native-res quality=98 JPG, 16-bit TIFF, 33x33x33 .cube LUT, & gallery when finalize=True).
        """
        if not looks:
            raise ValueError("Specify at least one look recipe.")
        base_img, is_lin, sky_mask, h_conf = self.render_current(full_res=False)
        if sky_mask is None and self.recipe["mode"] in {"normal", "nightscape"}:
            sky_mask, h_conf, _ = build_sky_mask(base_img, is_lin, force=(self.recipe["mode"] == "nightscape"))
        base_disp = display_image(base_img, is_lin)
        base_stats = compute_telemetry(base_disp, False, sky_mask, h_conf)

        panels: List[Tuple[str, np.ndarray]] = [("0: FOUNDATION", base_disp)]
        rendered_prevs: List[np.ndarray] = []
        results: List[Dict[str, Any]] = []
        valid_looks: List[Dict[str, Any]] = []

        for idx, spec in enumerate(looks, 1):
            name = str(spec.get("name") or f"Look {idx}").strip()[:40]
            graded = apply_creative_look(base_disp, spec, sky_mask=sky_mask)
            l_stats = compute_telemetry(graded, False, sky_mask, h_conf)
            g_ok, g_reason = check_guardrails(base_stats, l_stats, graded, self.recipe["mode"], self.cfg)
            min_dist = min(
                [compute_look_distance(graded, base_disp)]
                + [compute_look_distance(graded, p) for p in rendered_prevs]
            )
            rendered_prevs.append(graded)
            panels.append((f"{idx}: {name}", graded))
            results.append({
                "index": idx,
                "name": name,
                "style_note": str(spec.get("style_note", "")),
                "guardrail_ok": g_ok,
                "guardrail_reason": g_reason,
                "min_distance_to_others": round(min_dist, 4),
                "too_similar": min_dist < 0.045,
                "stats": l_stats,
            })
            valid_looks.append(dict(spec, name=name))

        sheet_path = self.sdir / "looks_sheet.jpg"
        render_looks_grid(panels, sheet_path, cell_max=520)
        self.recipe["proposed_looks"] = valid_looks

        gallery_path = ""
        exported_looks: List[Dict[str, Any]] = []
        if finalize:
            looks_dir = self.sdir / "looks"
            looks_dir.mkdir(exist_ok=True)
            save_jpg(base_disp, looks_dir / "00_foundation_preview.jpg", max_side=1400, quality=92)

            full_img, full_lin, full_sky, _ = self.render_current(full_res=True)
            if full_sky is None and self.recipe["mode"] in {"normal", "nightscape"}:
                full_sky, _, _ = build_sky_mask(full_img, full_lin, force=(self.recipe["mode"] == "nightscape"))
            full_disp = display_image(full_img, full_lin)

            for idx, (spec, meta) in enumerate(zip(valid_looks, results, strict=True), 1):
                slug = "".join(c.lower() if c.isalnum() else "_" for c in spec["name"]).strip("_") or f"look_{idx}"
                while "__" in slug:
                    slug = slug.replace("__", "_")
                stem = f"look_{idx:02d}_{slug[:28]}"

                full_graded = apply_creative_look(full_disp, spec, sky_mask=full_sky)
                jpg_p = looks_dir / f"{stem}.jpg"
                prev_p = looks_dir / f"{stem}_preview.jpg"
                tif_p = looks_dir / f"{stem}_16bit.tif"
                cube_p = looks_dir / f"{stem}.cube"

                save_jpg(full_graded, jpg_p, max_side=0, quality=98)
                save_jpg(full_graded, prev_p, max_side=1400, quality=92)
                save_tiff_16bit(full_graded, tif_p)
                bake_cube_lut(spec, cube_p, size=33, title=spec["name"])

                entry = {
                    "index": idx,
                    "name": spec["name"],
                    "style_note": meta["style_note"],
                    "jpg_file": f"looks/{jpg_p.name}",
                    "preview_file": f"looks/{prev_p.name}",
                    "tif_file": f"looks/{tif_p.name}",
                    "cube_file": f"looks/{cube_p.name}",
                    "jpg_abs": str(jpg_p),
                    "tif_abs": str(tif_p),
                    "cube_abs": str(cube_p),
                    "guardrail_ok": meta["guardrail_ok"],
                    "stats": meta["stats"],
                    "recipe": spec,
                }
                exported_looks.append(entry)

            gal = write_looks_gallery(
                self.sdir,
                self.recipe["source"],
                self.recipe["mode"],
                "looks/00_foundation_preview.jpg",
                exported_looks,
            )
            gallery_path = str(gal)
            self.recipe["exported_looks"] = exported_looks

        self._save_recipe()
        return {
            "session_id": self.recipe["session_id"],
            "status": "LOOKS_FINALIZED" if finalize else "LOOKS_PREVIEW",
            "looks_sheet": str(sheet_path),
            "looks_gallery": gallery_path,
            "looks": exported_looks if finalize else results,
        }
