"""Astro linear processing and multi-frame burst stacking via Siril 1.4.6 and StarNet2 2.6.2."""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import default_tool_paths, find_exe, unload_ollama
from .image_io import (
    dng_as_shot_wb,
    ensure_rgb,
    is_fits_file,
    is_raw_file,
    luma,
    mtf_display,
    read_fits_master,
    read_image_master,
    save_tiff_16bit,
    screen_blend,
    write_fits_master,
)

try:
    import rawpy
except ImportError:
    rawpy = None


def _subtract_linear_pedestal(img01: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Subtract additive linear sky pedestal (preserving 3*MAD noise headroom) so stretches keep dark skies clean."""
    lum0 = luma(img01)
    med = float(np.median(lum0))
    mad = float(np.median(np.abs(lum0 - med))) * 1.4826
    ped = max(0.0, min(float(np.percentile(lum0, 0.3)), med - 3.0 * mad))
    if ped > 1e-4:
        out = np.clip((img01 - ped) / max(1e-5, 1.0 - ped), 0.0, 1.0).astype(np.float32)
        lum1 = luma(out)
        return out, float(np.median(lum1)), mad
    return img01.astype(np.float32, copy=False), med, mad


def run_siril(
    cfg: Dict[str, Any],
    img01: np.ndarray,
    header: Any,
    is_linear: bool,
    op: str = "autoghs",
    arg1: float = 0.5,
    arg2: float = 2.0,
    mode: str = "human",
) -> Tuple[np.ndarray, bool, str]:
    """Run Siril 1.4.6 CLI op: fixbanding, rmgreen, autoghs, ght, asinh, or clahe."""
    exe = find_exe(cfg, "siril_cli", "SIRIL_CLI", default_tool_paths("siril_cli"))
    if not exe:
        raise RuntimeError("siril-cli.exe not found.")

    work_img = img01
    op_low = op.strip().lower()
    if op_low == "fixbanding":
        amt = float(np.clip(arg1 if arg1 > 0 else 1.0, 0.2, 4.0))
        sig = float(np.clip(arg2 if arg2 > 0 else 1.0, 0.3, 5.0))
        vert = " -vertical" if "vert" in mode.lower() else ""
        lines, out_lin = [f"fixbanding {amt:.2f} {sig:.2f}{vert}"], is_linear
    elif op_low == "rmgreen":
        lines, out_lin = ["rmgreen"], is_linear
    elif op_low == "autoghs":
        if is_linear:
            work_img, _, _ = _subtract_linear_pedestal(work_img)
        sc = float(np.clip(arg1 if arg1 >= -0.5 else 0.5, -0.5, 2.0))
        sa = float(np.clip(arg2 if arg2 > 0 else 2.0, 0.2, 4.0))
        lines, out_lin = [f"autoghs -linked {sc:.2f} {sa:.2f}"], False
    elif op_low == "ght":
        if is_linear:
            work_img, med, mad = _subtract_linear_pedestal(work_img)
        else:
            lum_w = luma(work_img)
            med = float(np.median(lum_w))
            mad = float(np.median(np.abs(lum_w - med))) * 1.4826
        d = float(np.clip(arg1 if arg1 > 0 else 4.0, 0.2, 8.5))
        b = float(np.clip(arg2 if arg2 != 0 else 3.5, -3.0, 14.0))
        sp = float(np.clip(med + mad, 0.0005, 0.45))
        lp = 0.0 if is_linear else max(0.0, sp * 0.25)
        hp = min(1.0, max(sp + 0.15, 0.95))
        cflag = f"-{mode.lower()}" if mode.lower() in {"human", "even", "independent", "sat"} else "-human"
        lines, out_lin = [f"ght -D={d:.2f} -B={b:.2f} -LP={lp:.5f} -SP={sp:.5f} -HP={hp:.3f} -clipmode=rgbblend {cflag}"], False
    elif op_low == "asinh":
        if is_linear:
            work_img, _, _ = _subtract_linear_pedestal(work_img)
        sv = float(np.clip(arg1 if arg1 >= 1.0 else 40.0, 1.0, 200.0))
        hflag = "-human " if "default" not in mode.lower() else ""
        lines, out_lin = [f"asinh {hflag}{sv:.2f}"], False
    elif op_low == "clahe":
        if is_linear:
            raise RuntimeError("Stretch linear data with ght/autoghs/asinh before clahe.")
        clip = float(np.clip(arg1 if arg1 > 0 else 1.8, 0.5, 3.0))
        tile = int(np.clip(arg2 if arg2 > 0 else 8, 4, 16))
        lines, out_lin = [f"clahe {clip:.2f} {tile}"], False
    else:
        raise ValueError("Siril op must be one of: fixbanding, rmgreen, autoghs, ght, asinh, clahe")

    with tempfile.TemporaryDirectory(prefix="photoai_siril_") as td:
        w = Path(td)
        write_fits_master(work_img, w / "in.fit", header)
        ssf = w / "run.ssf"
        ssf.write_text(
            "\n".join(["requires 1.4.0", "set32bits", "setext fit", "load in.fit"] + lines + ["save out", "close"]) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run([exe, "-d", str(w), "-s", str(ssf)], capture_output=True, text=True, timeout=300)
        for nm in ("out.fit", "out.fits"):
            if (w / nm).exists():
                out_arr, _, _ = read_fits_master(w / nm)
                return out_arr, out_lin, f"siril {lines[0]}"
        raise RuntimeError(f"Siril failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")


def run_starnet_stretch(
    cfg: Dict[str, Any],
    img01: np.ndarray,
    header: Any,
    is_linear: bool,
    nebula_d: float = 4.0,
    star_scale: float = 0.85,
    stretch_mode: str = "ght",
) -> Tuple[np.ndarray, bool, str]:
    """Separate stars/nebula via StarNet2 (--unscreen), stretch nebula with Siril GHT, and Screen-blend stars."""
    if min(img01.shape[:2]) < 512:
        raise RuntimeError("StarNet2 requires at least 512x512 pixels.")
    exe = find_exe(cfg, "starnet", "STARNET_EXE", default_tool_paths("starnet"))
    if not exe:
        raise RuntimeError("starnet2.exe not found.")
    from .llm_client import resolve_provider

    if resolve_provider(cfg)["provider"] == "ollama":
        unload_ollama(cfg.get("ollama_url", "http://localhost:11434"))

    work_img = _subtract_linear_pedestal(img01)[0] if is_linear else img01

    ht_proc = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=20)
    ht = (ht_proc.stdout or "") + (ht_proc.stderr or "")
    has_unscreen = "--unscreen" in ht

    with tempfile.TemporaryDirectory(prefix="photoai_sn_") as td:
        w = Path(td)
        if is_linear and "--linear" in ht:
            inp, out_sl, out_st = w / "in.fits", w / "sl.fits", w / "st.fits"
            write_fits_master(work_img, inp, header)
            cmd = [exe, "--input", str(inp), "--output", str(out_sl), "--unscreen" if has_unscreen else "--mask", str(out_st), "--linear"]
            if "--quiet" in ht:
                cmd.append("--quiet")
            proc = subprocess.run(cmd, cwd=str(Path(exe).parent), capture_output=True, text=True, timeout=420)
            if not out_sl.exists():
                raise RuntimeError(f"StarNet2 failed: {(proc.stderr or proc.stdout)[-400:]}")
            sl, _, _ = read_fits_master(out_sl)
            st, _, _ = read_fits_master(out_st) if out_st.exists() else (np.clip(work_img - sl, 0.0, 1.0), is_linear, None)
        else:
            inp, out_sl, out_st = w / "in.fits", w / "sl.fits", w / "st.fits"
            write_fits_master(np.clip(ensure_rgb(work_img), 0.0, 1.0), inp, header)
            cmd = [exe, "--input", str(inp), "--output", str(out_sl), "--unscreen" if has_unscreen else "--mask", str(out_st)]
            if "--quiet" in ht:
                cmd.append("--quiet")
            proc = subprocess.run(cmd, cwd=str(Path(exe).parent), capture_output=True, text=True, timeout=420)
            if not out_sl.exists():
                raise RuntimeError(f"StarNet2 failed: {(proc.stderr or proc.stdout)[-400:]}")
            sl, _, _ = read_fits_master(out_sl)
            st, _, _ = read_fits_master(out_st) if out_st.exists() else (np.clip(work_img - sl, 0.0, 1.0), False, None)

    d_val = float(np.clip(nebula_d if nebula_d > 0 else 4.0, 0.4, 7.5))
    s_scale = float(np.clip(star_scale if star_scale > 0 else 0.85, 0.2, 1.0))
    try:
        op = "asinh" if "asinh" in stretch_mode.lower() else "ght"
        neb_st, _, _ = run_siril(cfg, sl, header, is_linear, op=op, arg1=d_val if op == "ght" else 40.0, arg2=3.5)
    except Exception:
        neb_st = mtf_display(sl, 0.11) if is_linear else sl

    stars_st = np.clip((np.arcsinh(18.0 * np.clip(st, 0.0, 1.0)) / math.asinh(18.0)) if is_linear else st, 0.0, 1.0) * s_scale
    combined = screen_blend(neb_st, stars_st) if has_unscreen else np.clip(neb_st + stars_st, 0.0, 1.0)
    return combined.astype(np.float32), False, f"starnet D={d_val:.2f}, star_scale={s_scale:.2f}"


_STACK_EXTS = {".dng", ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".tif", ".tiff", ".fit", ".fits", ".fts"}


def _decode_linear_frame(path: Path, locked_wb: Optional[List[float]]) -> Tuple[np.ndarray, Any, Optional[List[float]]]:
    """Decode one burst frame in linear float32 [0,1] with consistent WB locked from frame 0."""
    if is_fits_file(path):
        arr, _, hdr = read_fits_master(path)
        return arr, hdr, locked_wb
    if is_raw_file(path):
        if rawpy is None:
            raise RuntimeError("rawpy is required to stack RAW frames.")
        with rawpy.imread(str(path)) as raw:
            wb = locked_wb
            if wb is None:
                cwb = list(raw.camera_whitebalance)
                if len(cwb) >= 3 and all(float(cwb[i]) > 0.05 for i in range(3)):
                    wb = [float(cwb[0]), float(cwb[1]), float(cwb[2]), float(cwb[1])]
                else:
                    _, _, dng_wb = dng_as_shot_wb(path)
                    wb = dng_wb
            kw: Dict[str, Any] = {
                "output_bps": 16,
                "output_color": rawpy.ColorSpace.sRGB,
                "no_auto_bright": True,
                "gamma": (1, 1),
                "highlight_mode": rawpy.HighlightMode.Clip,
            }
            if wb is not None:
                kw["user_wb"] = wb
            else:
                kw["use_auto_wb"] = True
            rgb16 = raw.postprocess(**kw)
        return (rgb16.astype(np.float32) / 65535.0).astype(np.float32), None, wb
    arr, _, hdr = read_image_master(path, linear=True)
    return arr.astype(np.float32), hdr, locked_wb


def stack_nightscape_burst(
    cfg: Dict[str, Any],
    input_path: str | Path | List[Path],
    output_path: str | Path,
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    limit: Optional[int] = None,
    shift_only: bool = False,
) -> Dict[str, Any]:
    """
    Register and sigma-clip stack a multi-frame astro burst (RAW DNGs, TIFFs, or FITS) via Siril 1.4.6 CLI.
    Decodes all RAW frames linearly with white balance locked to frame 0 so sky color never drifts.
    """
    exe = find_exe(cfg, "siril_cli", "SIRIL_CLI", default_tool_paths("siril_cli"))
    if not exe:
        raise RuntimeError("siril-cli.exe not found (required for multi-frame stacking).")

    if isinstance(input_path, list):
        files = [Path(x).resolve() for x in input_path if Path(x).is_file()]
    else:
        ip = Path(input_path).resolve()
        if not ip.is_dir():
            raise FileNotFoundError(f"Stack input directory not found: {ip}")
        files = sorted(f for f in ip.iterdir() if f.is_file() and f.suffix.lower() in _STACK_EXTS)
    if limit is not None and limit > 0:
        files = files[: int(limit)]
    if len(files) < 2:
        raise ValueError(f"Need at least 2 frames to stack (found {len(files)}).")

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sl = float(np.clip(sigma_low, 1.5, 6.0))
    sh = float(np.clip(sigma_high, 1.5, 6.0))

    with tempfile.TemporaryDirectory(prefix="photoai_stack_") as td:
        w = Path(td)
        locked_wb: Optional[List[float]] = None
        base_shape: Optional[Tuple[int, int]] = None
        first_hdr: Any = None
        for idx, fp in enumerate(files, 1):
            arr, hdr, locked_wb = _decode_linear_frame(fp, locked_wb)
            if base_shape is None:
                base_shape = arr.shape[:2]
                first_hdr = hdr
            elif arr.shape[:2] != base_shape:
                raise ValueError(f"Frame dimension mismatch: {fp.name} has {arr.shape[:2]} vs expected {base_shape}")
            write_fits_master(arr, w / f"light_{idx:04d}.fit", hdr)

        reg_cmd = "register light -transf=shift" if shift_only else "register light"
        ssf = w / "stack.ssf"
        ssf.write_text(
            "\n".join([
                "requires 1.4.0",
                "set32bits",
                "setext fit",
                reg_cmd,
                f"stack r_light rej {sl:.1f} {sh:.1f} -norm=addscale -output_norm -out=stacked",
                "close",
            ]) + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run([exe, "-d", str(w), "-s", str(ssf)], capture_output=True, text=True, timeout=900)
        stacked_fit = next((w / nm for nm in ("stacked.fit", "stacked.fits") if (w / nm).exists()), None)
        if stacked_fit is None:
            tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-700:]
            raise RuntimeError(f"Siril stack failed (rc={proc.returncode}): {tail}")
        stacked_arr, _, _ = read_fits_master(stacked_fit)

    tmp_out = out_p.with_name(f".{out_p.name}.tmp")
    try:
        if out_p.suffix.lower() in {".tif", ".tiff"}:
            save_tiff_16bit(stacked_arr, tmp_out)
        else:
            write_fits_master(stacked_arr, tmp_out, first_hdr)
        os.replace(str(tmp_out), str(out_p))
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        raise

    return {
        "output": str(out_p),
        "frames": len(files),
        "shape": list(stacked_arr.shape),
        "sigma": [sl, sh],
        "shift_only": bool(shift_only),
        "elapsed_s": round(time.time() - t0, 2),
        "hint": f"python photoai.py \"{out_p}\" --mode nightscape --stack",
    }
