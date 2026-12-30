"""RawTherapee 5.13 headless non-destructive RAW/raster developer using plain-text .pp3 recipes.

Includes objective camera calibration fixes discovered on Google Pixel 8 Pro DNG 1.6 files:
- Auto-resolves Adobe Camera Raw Standard `.dcp` profiles matching Make/Model/LensModel
  (with fallback extraction of embedded DNG ProfileToneCurve/ProfileLookTable into a temp `.dcp`).
- Enables ToneCurve=true, ApplyLookTable=true, ApplyHueSatMap=true with WorkingProfile=ProPhoto.
- Fixes RawTherapee 5.13 `Cannot use camera white balance.` on DNG 1.6 files that store only
  `AsShotWhiteXY` + `CalibrationIlluminant3=255` / `ColorMatrix3` by injecting spec-exact
  `AsShotNeutral` and hiding tags 52529..52531 in a disposable temp copy (never modifying source DNGs).
- Guards against `HistogramMatching=true` on nightscape/deep_sky frames (blows out sky to p50~0.65).
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import adobe_dcp_dir
from .image_io import dng_as_shot_wb, dng_baseline_exposure, is_raw_file

try:
    import rawpy
except ImportError:
    rawpy = None

try:
    import tifffile
except ImportError:
    tifffile = None

ADOBE_DCP_DIR = adobe_dcp_dir()


def _rat_mat(val: Any) -> np.ndarray:
    if len(val) == 18:
        nums = [float(val[i]) / float(val[i + 1]) for i in range(0, 18, 2)]
    else:
        nums = [float(v) for v in val]
    return np.array(nums, dtype=np.float64).reshape(3, 3)


def _exif_orientation(path: Path) -> int:
    if tifffile is not None and path.suffix.lower() in {".dng", ".tif", ".tiff"}:
        try:
            with tifffile.TiffFile(str(path)) as tf:
                tag = tf.pages[0].tags.get("Orientation")
                if tag is not None:
                    return int(tag.value)
        except Exception:
            pass
    try:
        with Image.open(str(path)) as im:
            return int(im.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def _dng_meta(src_path: Path) -> Dict[str, Any]:
    """Read objective camera metadata tags from DNG (make, model, lens, ISO, ExposureTime, BayerGreenSplit, NoiseProfile, WB)."""
    meta: Dict[str, Any] = {
        "make": "",
        "model": "",
        "lens_model": "",
        "focal_35": None,
        "iso": None,
        "exposure_s": None,
        "bayer_green_split": 0,
        "noise_profile": None,
        "missing_cam_wb": False,
        "has_as_shot_white_xy": False,
        "has_as_shot_neutral": False,
        "has_ci3_255": False,
        "has_opcode2": False,
        "has_opcode3": False,
    }
    if src_path.suffix.lower() != ".dng":
        return meta
    if tifffile is not None:
        try:
            with tifffile.TiffFile(str(src_path)) as tf:
                pg = tf.pages[0]
                tags = pg.tags
                if "Make" in tags:
                    meta["make"] = str(tags["Make"].value).strip()
                if "Model" in tags:
                    meta["model"] = str(tags["Model"].value).strip()
                meta["has_as_shot_white_xy"] = "AsShotWhiteXY" in tags
                meta["has_as_shot_neutral"] = "AsShotNeutral" in tags
                ci3 = tags.get("CalibrationIlluminant3") or tags.get(52529)
                if ci3 is not None and int(ci3.value) == 255:
                    meta["has_ci3_255"] = True
                ex = tags.get("ExifTag")
                if ex is not None and isinstance(ex.value, dict):
                    ev = ex.value
                    meta["lens_model"] = str(ev.get("LensModel") or "").strip()
                    fl35 = ev.get("FocalLengthIn35mmFilm")
                    if fl35 is not None:
                        meta["focal_35"] = float(fl35[0] if isinstance(fl35, (tuple, list)) else fl35)
                    iso = ev.get("ISOSpeedRatings") or ev.get("PhotographicSensitivity")
                    if iso is not None:
                        meta["iso"] = int(iso[0] if isinstance(iso, (tuple, list)) else iso)
                    et = ev.get("ExposureTime")
                    if isinstance(et, (tuple, list)) and len(et) >= 2 and float(et[1]) != 0.0:
                        meta["exposure_s"] = round(float(et[0]) / float(et[1]), 4)
                    elif isinstance(et, (int, float)):
                        meta["exposure_s"] = round(float(et), 4)
                np_tag = tags.get("NoiseProfile")
                if np_tag is not None:
                    meta["noise_profile"] = [round(float(v), 10) for v in list(np_tag.value)[:6]]
                sub_tags = pg.pages[0].tags if pg.pages else None
                meta["has_opcode2"] = ("OpcodeList2" in tags) or (sub_tags is not None and "OpcodeList2" in sub_tags)
                meta["has_opcode3"] = ("OpcodeList3" in tags) or (sub_tags is not None and "OpcodeList3" in sub_tags)
                if pg.pages:
                    bgs = pg.pages[0].tags.get("BayerGreenSplit")
                    if bgs is not None:
                        meta["bayer_green_split"] = int(bgs.value)
        except Exception:
            pass
    if rawpy is not None:
        try:
            with rawpy.imread(str(src_path)) as raw:
                cwb = list(raw.camera_whitebalance)
                if len(cwb) < 3 or any(float(cwb[i]) <= 0.05 for i in range(3)):
                    meta["missing_cam_wb"] = True
        except Exception:
            pass
    return meta


def dng_as_shot_neutral(src_path: Path) -> Optional[List[float]]:
    """
    Compute DNG-spec `AsShotNeutral` [r, g=1.0, b] from `AsShotWhiteXY` using inverse-CCT-interpolated
    `CameraCalibration1/2 @ ColorMatrix1/2 @ XYZ`. Returns None if tags are missing.
    """
    if tifffile is None or src_path.suffix.lower() != ".dng":
        return None
    try:
        with tifffile.TiffFile(str(src_path)) as tf:
            tags = tf.pages[0].tags
            if "AsShotNeutral" in tags:
                raw_n = tags["AsShotNeutral"].value
                if len(raw_n) == 6:
                    vals = [float(raw_n[i]) / max(1e-9, float(raw_n[i + 1])) for i in (0, 2, 4)]
                else:
                    vals = [float(v) for v in raw_n[:3]]
                if vals[1] > 1e-6:
                    return [v / vals[1] for v in vals]
            if "AsShotWhiteXY" not in tags or "ColorMatrix1" not in tags or "ColorMatrix2" not in tags:
                return None
            xy = tags["AsShotWhiteXY"].value
            x, y = float(xy[0]) / float(xy[1]), float(xy[2]) / float(xy[3])
            if y <= 1e-6:
                return None
            ill_t = {17: 2856.0, 18: 4000.0, 19: 5000.0, 20: 5500.0, 21: 6504.0, 22: 7500.0, 23: 5003.0, 24: 3200.0}
            t1 = ill_t.get(int(tags["CalibrationIlluminant1"].value), 2856.0) if "CalibrationIlluminant1" in tags else 2856.0
            t2 = ill_t.get(int(tags["CalibrationIlluminant2"].value), 6504.0) if "CalibrationIlluminant2" in tags else 6504.0
            denom_xy = 0.1858 - y
            if abs(denom_xy) <= 1e-6:
                return None
            n = (x - 0.3320) / denom_xy
            cct = float(np.clip(449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33, 2000.0, 15000.0))
            inv_span = (1.0 / t1) - (1.0 / t2)
            g = float(np.clip(((1.0 / cct) - (1.0 / t2)) / inv_span, 0.0, 1.0)) if abs(inv_span) > 1e-9 else 0.5
            cm = g * _rat_mat(tags["ColorMatrix1"].value) + (1.0 - g) * _rat_mat(tags["ColorMatrix2"].value)
            cc1 = _rat_mat(tags["CameraCalibration1"].value) if "CameraCalibration1" in tags else np.eye(3)
            cc2 = _rat_mat(tags["CameraCalibration2"].value) if "CameraCalibration2" in tags else np.eye(3)
            cc = g * cc1 + (1.0 - g) * cc2
            xyz = np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)
            cam_n = (cc @ cm) @ xyz
            if abs(cam_n[1]) <= 1e-9 or any(v <= 0.0 for v in cam_n):
                return None
            return [float(v / cam_n[1]) for v in cam_n]
    except Exception:
        return None


def find_adobe_dcp(src_path: Path, dcp_dir: Path = ADOBE_DCP_DIR) -> Optional[Path]:
    """
    Dynamically match an Adobe Standard `.dcp` profile for `src_path` from CameraRaw's local
    profile directory using DNG Make, Model, LensModel, and 35mm focal length.
    Never modifies the profile directory; returns None if no confident match exists.
    """
    if src_path.suffix.lower() != ".dng" or not dcp_dir.is_dir():
        return None
    meta = _dng_meta(src_path)
    make = meta["make"]
    model = meta["model"]
    if not model:
        return None
    prefix = f"{make} {model}".strip() if make and not model.lower().startswith(make.lower()) else model
    cands = sorted(dcp_dir.glob(f"{prefix}*Adobe Standard.dcp"))
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]

    lens_low = meta["lens_model"].lower()
    fl35 = meta["focal_35"]
    want: Optional[str] = None
    if "front" in lens_low:
        want = "front"
    elif "tele" in lens_low:
        want = "telephoto"
    elif "ultra" in lens_low:
        want = "ultrawide"
    elif fl35 is not None:
        if fl35 <= 18.0:
            want = "ultrawide"
        elif fl35 >= 70.0:
            want = "telephoto"
        else:
            want = "wide"
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*mm", lens_low)
        if m:
            fl_mm = float(m.group(1))
            if fl_mm <= 3.5:
                want = "ultrawide"
            elif fl_mm >= 12.0:
                want = "telephoto"
            else:
                want = "wide"

    if want:
        for p in cands:
            name_low = p.stem.lower()
            if f" {want} " in f" {name_low} ":
                return p
            if want == "ultrawide" and "ultra wide" in name_low:
                return p
    for p in cands:
        if "wide" in p.stem.lower() and "ultra" not in p.stem.lower():
            return p
    return cands[0]


def _encode_dcp(tags_spec: List[Tuple[int, int, int, bytes]]) -> bytes:
    """Serialize sorted (tag, tiff_type, count, payload) tuples into a little-endian Adobe DCP ('IIRC')."""
    tags_spec = sorted(tags_spec, key=lambda x: x[0])
    header = bytearray(struct.pack("<2sHI", b"II", 0x4352, 8))
    ifd = bytearray(struct.pack("<H", len(tags_spec)))
    extra = bytearray()
    base_extra = 8 + 2 + 12 * len(tags_spec) + 4
    for code, dtype, cnt, payload in tags_spec:
        if len(payload) <= 4:
            padded = payload + b"\x00" * (4 - len(payload))
            ifd += struct.pack("<HHI4s", code, dtype, cnt, padded)
        else:
            if len(extra) % 2:
                extra += b"\x00"
            off = base_extra + len(extra)
            ifd += struct.pack("<HHII", code, dtype, cnt, off)
            extra += payload
    ifd += struct.pack("<I", 0)
    return bytes(header + ifd + extra)


def extract_embedded_dcp(src_path: Path, out_dcp: Path) -> bool:
    """Fallback: extract a DNG's embedded ColorMatrix1/2, ForwardMatrix1/2, ProfileToneCurve, ProfileLookTable into a real `.dcp`."""
    if tifffile is None or src_path.suffix.lower() != ".dng":
        return False
    try:
        with tifffile.TiffFile(str(src_path)) as tf:
            tags = tf.pages[0].tags
            if "ProfileToneCurve" not in tags and "ProfileLookTableData" not in tags:
                return False
            spec: List[Tuple[int, int, int, bytes]] = []

            def add_ascii(code: int, s: str) -> None:
                raw = s.encode("ascii", errors="replace") + b"\x00"
                spec.append((code, 2, len(raw), raw))

            def add_srat(code: int, tup: Any) -> None:
                data = b"".join(struct.pack("<ii", int(tup[i]), int(tup[i + 1])) for i in range(0, len(tup), 2))
                spec.append((code, 10, len(tup) // 2, data))

            def add_floats(code: int, arr: Any) -> None:
                f = np.asarray(arr, dtype="<f4").ravel()
                spec.append((code, 11, int(f.size), f.tobytes()))

            make = str(tags["Make"].value) if "Make" in tags else ""
            model = str(tags["Model"].value) if "Model" in tags else ""
            add_ascii(50708, f"{make} {model}".strip())
            add_ascii(50936, str(tags["ProfileName"].value) if "ProfileName" in tags else "Embedded")
            if "CalibrationIlluminant1" in tags:
                spec.append((50778, 3, 1, struct.pack("<H", int(tags["CalibrationIlluminant1"].value))))
            if "CalibrationIlluminant2" in tags:
                spec.append((50779, 3, 1, struct.pack("<H", int(tags["CalibrationIlluminant2"].value))))
            if "ColorMatrix1" in tags:
                add_srat(50721, tags["ColorMatrix1"].value)
            if "ColorMatrix2" in tags:
                add_srat(50722, tags["ColorMatrix2"].value)
            if "ForwardMatrix1" in tags:
                add_srat(50964, tags["ForwardMatrix1"].value)
            if "ForwardMatrix2" in tags:
                add_srat(50965, tags["ForwardMatrix2"].value)
            if "ProfileToneCurve" in tags:
                add_floats(50940, tags["ProfileToneCurve"].value)
            if "ProfileLookTableDims" in tags and "ProfileLookTableData" in tags:
                dims = [int(v) for v in tags["ProfileLookTableDims"].value]
                spec.append((50981, 4, len(dims), struct.pack(f"<{len(dims)}I", *dims)))
                add_floats(50982, tags["ProfileLookTableData"].value)
            spec.append((50941, 4, 1, struct.pack("<I", 0)))
            out_dcp.write_bytes(_encode_dcp(spec))
        return out_dcp.exists() and out_dcp.stat().st_size > 64
    except Exception:
        return False


def patch_dng_for_rt_camwb(src_path: Path, dst_path: Path, asn: List[float]) -> bool:
    """
    Write a disposable little-endian temp copy of `src_path` with tag 50728 (`AsShotNeutral`)
    replacing 50729 (`AsShotWhiteXY`) and hiding DNG 1.6 tags 52529..52531 (`CalibrationIlluminant3=255`,
    `CameraCalibration3`, `ColorMatrix3`) so RawTherapee 5.13 parses exact camera WB cleanly.
    Original source DNG is NEVER modified.
    """
    try:
        data = bytearray(src_path.read_bytes())
        if len(data) < 16 or data[:2] != b"II":
            return False
        ifd0 = struct.unpack_from("<I", data, 4)[0]
        if ifd0 + 2 > len(data):
            return False
        n = struct.unpack_from("<H", data, ifd0)[0]
        if ifd0 + 2 + n * 12 > len(data):
            return False
        codes = [struct.unpack_from("<H", data, ifd0 + 2 + i * 12)[0] for i in range(n)]
        has_50728 = 50728 in codes
        has_50729 = 50729 in codes
        rat_off = len(data)
        if has_50729 and not has_50728:
            if len(asn) < 3:
                return False
            for v in asn[:3]:
                data += struct.pack("<II", max(1, int(round(float(v) * 1_000_000))), 1_000_000)
        patched = False
        for i, code in enumerate(codes):
            pos = ifd0 + 2 + i * 12
            if code == 50729 and not has_50728:
                struct.pack_into("<HHII", data, pos, 50728, 5, 3, rat_off)
                patched = True
            elif code in (52529, 52530, 52531):
                struct.pack_into("<H", data, pos, 65000 + (code - 52529))
                patched = True
        if not patched:
            return False
        dst_path.write_bytes(data)
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=32)
def _has_lensfun_profile(make: str, model: str, lens_model: str) -> bool:
    """Check once whether RawTherapee 5.13's bundled lensfun XML database lists this camera/lens."""
    if not make and not model:
        return False
    prog = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
    lf_dir = prog / "RawTherapee" / "5.13" / "share" / "lensfun"
    if not lf_dir.is_dir():
        return False
    needles = [s.strip().lower() for s in (model, lens_model) if s and len(s.strip()) >= 4]
    if not needles:
        return False
    # Require an exact XML model tag hit so unsupported mobile DNGs (e.g. Pixel 8 Pro) stay untouched.
    for xml_p in lf_dir.rglob("*.xml"):
        try:
            txt = xml_p.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        if any(f">{n}<" in txt for n in needles):
            return True
    return False


def default_rt_params(src_path: Path, mode: str = "normal") -> Dict[str, Any]:
    """
    Build a completely neutral, un-opinionated RawTherapee 5.13 starting state with ZERO fixed
    creative settings. Resolves objective DNG calibration metadata (Adobe Standard `.dcp` profile,
    BaselineExposure, ISO, BayerGreenSplit, NoiseProfile, exact AsShotNeutral capability) while
    leaving all exposure/color/denoise/sharpen sliders neutral for the caller or AI to decide.
    """
    is_raw = is_raw_file(src_path)
    cct, green, _ = dng_as_shot_wb(src_path) if is_raw else (None, None, None)
    asn = dng_as_shot_neutral(src_path) if is_raw else None
    be = dng_baseline_exposure(src_path) if is_raw else None
    dmeta = _dng_meta(src_path) if is_raw else {}
    dcp = find_adobe_dcp(src_path) if is_raw else None
    missing_cam_wb = bool(dmeta.get("missing_cam_wb", False)) and (asn is None)
    bgs = int(dmeta.get("bayer_green_split") or 0)
    demosaic = "lmmse" if mode in {"nightscape", "deep_sky"} else "amazevng4"
    has_lf = bool(is_raw and _has_lensfun_profile(dmeta.get("make", ""), dmeta.get("model", ""), dmeta.get("lens_model", "")))
    has_op2 = bool(is_raw and dmeta.get("has_opcode2", False))
    has_op3 = bool(is_raw and dmeta.get("has_opcode3", False))
    fl35 = dmeta.get("focal_35")
    lens_low = str(dmeta.get("lens_model") or "").lower()
    is_wide = bool(is_raw and ((fl35 is not None and float(fl35) <= 28.0) or "ultra" in lens_low))
    # Prefer embedded DNG OpcodeList3 (WarpRectilinear/WarpRectilinear2) when present; Lensfun otherwise.
    lc_mode = "metadata" if has_op3 else ("lfauto" if has_lf else "")

    exp_s = float(dmeta.get("exposure_s") or 0.0)
    be_val = float(be) if be is not None else 0.0
    # GainMap (OpcodeList2) flattens daylight wide-angle corner shading cleanly,
    # but amplifies magenta/purple read-noise tint in astro, long-exposure, and heavily pushed dark frames.
    flatfield_meta = bool(has_op2 and mode not in {"nightscape", "deep_sky"} and exp_s < 2.0 and be_val < 2.0)

    base: Dict[str, Any] = {
        "is_raw": is_raw,
        "mode": mode,
        "dcp_profile": str(dcp) if dcp is not None else "",
        "use_lens_correction": bool(lc_mode),
        "lc_mode": lc_mode,
        "use_ca": bool(lc_mode),
        "ca_avoid_colourshift": bool(is_raw),
        "flatfield_from_metadata": flatfield_meta,
        "working_profile": "ProPhoto",
        "wb_mode": ("Auto" if missing_cam_wb else "Camera") if is_raw else "Auto_Bypass",
        "base_temp": int(cct) if cct is not None else 5500,
        "base_green": float(green) if green is not None else 1.0,
        "dng_baseline_ev": round(float(be), 2) if be is not None else None,
        "dng_iso": dmeta.get("iso"),
        "dng_exposure_s": dmeta.get("exposure_s"),
        "dng_noise_profile": dmeta.get("noise_profile"),
        "green_eq": int(np.clip(bgs, 0, 5000)) if is_raw else 0,
        "demosaic_method": demosaic,
        "capture_sharpen": bool(is_raw),
        "false_color_steps": 0,
        "lmmse_iterations": 2,
        "hot_dead_thresh": 100,
        "defringe": bool(is_wide or has_op3),
        "defringe_radius": 2.5,
        "defringe_threshold": 15,
        "lab_auto_chroma_nr": False,
        "nr_median_ab": False,
        "nr_gamma": 1.7,
        "nr_ldetail": 70,
        "exposure_curve": "",
        "impulse_denoise": 0,
        "temp_shift": 0,
        "tint_shift": 0.0,
        "auto_exposure": False,
        "ev": 0.0,
        "contrast": 0,
        "brightness": 0,
        "black": 0,
        "highlight_compr": 0,
        "shadow_compr": 0,
        "highlights": 0,
        "shadows": 0,
        "vibrance": 0,
        "saturation": 0,
        "local_contrast": 0.0,
        "epd_strength": 0.0,
        "dehaze": 0,
        "luma_denoise": 0,
        "chroma_denoise": 0,
        "sharpen": 0,
        "vignette": 0,
        "histogram_matching": False,
        "curve_mode": "Standard",
    }
    return base


def build_pp3_bytes(params: Dict[str, Any], max_side: Optional[int] = 1280) -> bytes:
    """Serialize RawTherapee parameters into a UTF-8 (no BOM) .pp3 INI payload."""
    is_raw = bool(params.get("is_raw", True))
    mode = str(params.get("mode", "normal")).strip().lower()
    ev = float(np.clip(params.get("ev", 0.0), -3.0, 5.0))
    contrast = int(np.clip(params.get("contrast", 0), -50, 80))
    brightness = int(np.clip(params.get("brightness", 0), -50, 50))
    hl_compr = int(np.clip(params.get("highlight_compr", 0), 0, 100))
    highlights = int(np.clip(params.get("highlights", 0), 0, 100))
    shadows = int(np.clip(params.get("shadows", 0), 0, 100))
    vibrance = int(np.clip(params.get("vibrance", 0), -50, 80))
    sat = int(np.clip(params.get("saturation", 0), -100, 60))
    lc = float(np.clip(params.get("local_contrast", 0.0), 0.0, 0.80))
    epd = float(np.clip(params.get("epd_strength", 0.0), 0.0, 0.60))
    dehaze = int(np.clip(params.get("dehaze", 0), 0, 60))
    luma_dn = int(np.clip(params.get("luma_denoise", 0), 0, 60))
    chroma_dn = int(np.clip(params.get("chroma_denoise", 0), 0, 60))
    impulse_dn = int(np.clip(params.get("impulse_denoise", 0), 0, 100))
    sharpen = int(np.clip(params.get("sharpen", 0), 0, 350))
    cap_sharp = bool(params.get("capture_sharpen", is_raw))
    green_eq = int(np.clip(params.get("green_eq", 0), 0, 5000))
    fc_steps = int(np.clip(params.get("false_color_steps", 0), 0, 4))
    lmmse_iter = int(np.clip(params.get("lmmse_iterations", 2), 0, 6))
    hd_thresh = int(np.clip(params.get("hot_dead_thresh", 100), 20, 200))
    defringe = bool(params.get("defringe", False))
    def_rad = float(np.clip(params.get("defringe_radius", 2.5), 0.5, 5.0))
    def_thr = int(np.clip(params.get("defringe_threshold", 15), 5, 100))
    lab_auto_nr = bool(params.get("lab_auto_chroma_nr", False))
    nr_med_ab = bool(params.get("nr_median_ab", False))
    nr_gamma = float(np.clip(params.get("nr_gamma", 1.7), 1.0, 3.0))
    nr_ldetail = int(np.clip(params.get("nr_ldetail", 75), 0, 100))
    exp_curve = str(params.get("exposure_curve") or "").strip()
    demosaic = str(params.get("demosaic_method", "amazevng4")).strip().lower()
    valid_dm = {"amazevng4", "rcdvng4", "dcbvng4", "amaze", "rcd", "lmmse", "dcb", "igv", "vng4", "ahd"}
    if demosaic not in valid_dm:
        demosaic = "amazevng4"
    is_dual = demosaic in {"amazevng4", "rcdvng4", "dcbvng4"}
    # HistogramMatching blows out nightscape sky medians to ~0.65 white; forbid it on astro frames.
    hist_match = bool(params.get("histogram_matching", False)) and mode not in {"nightscape", "deep_sky"}
    auto_exp = bool(params.get("auto_exposure", False))
    curve_mode = str(params.get("curve_mode", "Standard"))
    if curve_mode not in {"Standard", "WeightedStd", "FilmLike", "SatAndValueBlending", "Luminance"}:
        curve_mode = "Standard"

    temp = int(np.clip(params.get("base_temp", 5500) + params.get("temp_shift", 0), 2200, 12000))
    green = float(np.clip(params.get("base_green", 1.0) + params.get("tint_shift", 0.0), 0.60, 1.50))
    wb_mode = params.get("wb_mode", "Camera")
    has_wb_shift = abs(params.get("temp_shift", 0)) > 1 or abs(params.get("tint_shift", 0.0)) > 1e-3

    dcp_path = str(params.get("dcp_profile") or "").strip()
    use_dcp = is_raw and bool(dcp_path)
    wp = str(params.get("working_profile") or "ProPhoto").strip()
    if wp not in {"ProPhoto", "sRGB", "Adobe RGB", "Rec2020"}:
        wp = "ProPhoto"

    ff_meta = bool(params.get("flatfield_from_metadata", False)) and is_raw and mode not in {"nightscape", "deep_sky"}
    ca_avoid_shift = bool(params.get("ca_avoid_colourshift", is_raw))
    raw_lc = str(params.get("lc_mode") or "").strip().lower()
    if raw_lc not in {"lfauto", "metadata"}:
        raw_lc = "lfauto" if bool(params.get("use_lens_correction", False)) else ""
    emit_lens_prof = is_raw and bool(raw_lc) and bool(params.get("use_lens_correction", bool(raw_lc)))
    use_ca = bool(params.get("use_ca", False))

    # Note: RT 5.13 ignores [Exposure] Black and ShadowCompr on CLI Pixel DNGs;
    # we keep them 0 here and apply them faithfully in float32 after TIFF decode.
    lines = [
        "[Version]",
        "AppVersion=5.13",
        "Version=351",
        "",
        "[Exposure]",
        f"Auto={'true' if auto_exp else 'false'}",
        "Clip=0.01" if auto_exp else f"Compensation={ev:.2f}",
        f"Brightness={brightness}",
        f"Contrast={contrast}",
        f"Saturation={sat}",
        "Black=0",
        f"HighlightCompr={hl_compr}",
        "HighlightComprThreshold=0",
        "ShadowCompr=0",
        f"HistogramMatching={'true' if (is_raw and hist_match) else 'false'}",
        "ClampOOG=true",
        f"CurveMode={curve_mode}",
        *([f"Curve={exp_curve}"] if exp_curve else []),
        "",
        "[HLRecovery]",
        f"Enabled={'true' if is_raw else 'false'}",
        "Method=Coloropp",
        "",
        "[RAW]",
        "CA=true",
        f"CAAvoidColourshift={'true' if ca_avoid_shift else 'false'}",
        "CAAutoIterations=2",
        f"FlatFieldFromMetaData={'true' if ff_meta else 'false'}",
        f"HotPixelFilter={'true' if is_raw else 'false'}",
        f"DeadPixelFilter={'true' if is_raw else 'false'}",
        f"HotDeadPixelThresh={hd_thresh}",
        "",
        "[RAW Bayer]",
        f"Method={demosaic}",
        f"GreenEqThreshold={green_eq}",
        f"CcSteps={fc_steps}",
        *(["DualDemosaicAutoContrast=true"] if is_dual else []),
        *([f"LMMSEIterations={lmmse_iter}"] if demosaic == "lmmse" else []),
        "",
        "[PostDemosaicSharpening]",
        f"Enabled={'true' if (is_raw and cap_sharp) else 'false'}",
        "AutoContrast=true",
        "AutoRadius=true",
        "DeconvIterations=20",
        "",
    ]

    if is_raw or has_wb_shift:
        if has_wb_shift or wb_mode == "Custom":
            setting = "Custom"
        elif is_raw and wb_mode in {"Camera", "Auto"}:
            setting = wb_mode
        else:
            setting = "Auto"
        lines += [
            "[White Balance]",
            f"Setting={setting}",
            f"Temperature={temp}",
            f"Green={green:.3f}",
            "Equal=1",
            "",
        ]

    lines += [
        "[Shadows & Highlights]",
        f"Enabled={'true' if (shadows > 0 or highlights > 0) else 'false'}",
        f"Highlights={highlights}",
        "HighlightTonalWidth=50",
        f"Shadows={shadows}",
        "ShadowTonalWidth=50",
        "Radius=40",
        "",
        "[Vibrance]",
        f"Enabled={'true' if vibrance != 0 else 'false'}",
        f"Pastels={vibrance}",
        f"Saturated={int(round(vibrance * 0.5))}",
        "ProtectSkins=true",
        "AvoidColorShift=true",
        "",
        "[Local Contrast]",
        f"Enabled={'true' if lc > 0.005 else 'false'}",
        "Radius=80",
        f"Amount={lc:.2f}",
        "Darkness=1.0",
        "Lightness=1.0",
        "",
        "[EPD]",
        f"Enabled={'true' if epd > 0.005 else 'false'}",
        f"Strength={epd:.2f}",
        "Gamma=1.0",
        "EdgeStopping=1.4",
        "Scale=0.5",
        "",
        "[Dehaze]",
        f"Enabled={'true' if dehaze > 0 else 'false'}",
        f"Strength={dehaze}",
        "ShowDepthMap=false",
        "Depth=30",
        "Saturation=50",
        "",
        "[Defringing]",
        f"Enabled={'true' if defringe else 'false'}",
        f"Radius={def_rad:.1f}",
        f"Threshold={def_thr}",
        "",
        "[Impulse Denoising]",
        f"Enabled={'true' if impulse_dn > 0 else 'false'}",
        f"Threshold={impulse_dn}",
        "",
        "[Directional Pyramid Denoising]",
        f"Enabled={'true' if (luma_dn > 0 or chroma_dn > 0 or lab_auto_nr or nr_med_ab) else 'false'}",
        "Enhance=false",
        *(
            [
                "Method=Lab",
                "LMethod=SLI",
                "CMethod=AUT",
                "C2Method=AUTO",
                f"Median={'true' if nr_med_ab else 'false'}",
                "MedMethod=55",
                "MethodMed=ab",
                f"Luma={luma_dn}",
                f"Ldetail={nr_ldetail}",
                f"Chroma={chroma_dn}",
                f"Gamma={nr_gamma:.1f}",
            ]
            if lab_auto_nr
            else [
                f"Median={'true' if nr_med_ab else 'false'}",
                *(["MedMethod=55", "MethodMed=ab"] if nr_med_ab else []),
                f"Luma={luma_dn}",
                f"Ldetail={nr_ldetail}",
                f"Chroma={chroma_dn}",
            ]
        ),
        "",
        "[Sharpening]",
        f"Enabled={'true' if sharpen > 0 else 'false'}",
        "Method=usm",
        "Radius=0.65",
        f"Amount={sharpen}",
        "Threshold=40;140;2000;1200;",
        "",
        "[PCVignette]",
        "Enabled=false",
        "",
        *(
            [
                "[LensProfile]",
                f"LcMode={raw_lc}",
                "UseDistortion=true",
                "UseVignette=true",
                f"UseCA={'true' if use_ca else 'false'}",
                "",
            ]
            if emit_lens_prof
            else []
        ),
        "[Color Management]",
        f"InputProfile={'file:' + dcp_path.replace(chr(92), '/') if use_dcp else '(camera)'}",
        f"ToneCurve={'true' if use_dcp else 'false'}",
        f"ApplyLookTable={'true' if use_dcp else 'false'}",
        "ApplyBaselineExposureOffset=false",
        f"ApplyHueSatMap={'true' if use_dcp else 'false'}",
        f"WorkingProfile={wp}",
        "OutputProfile=RTv4_sRGB",
        "DCPIlluminant=0",
        "",
    ]

    if max_side and max_side > 0:
        lines += [
            "[Resize]",
            "Enabled=true",
            "Scale=1",
            "AppliesTo=All",
            "Method=Lanczos",
            "DataSpecified=3",
            f"Width={int(max_side)}",
            f"Height={int(max_side)}",
            "AllowUpscaling=false",
            "",
        ]
    else:
        lines += ["[Resize]", "Enabled=false", ""]

    return "\n".join(lines).encode("utf-8")


def pp3_signature(params: Dict[str, Any], max_side: Optional[int]) -> str:
    return hashlib.sha256(build_pp3_bytes(params, max_side=max_side)).hexdigest()[:16]


def render_with_rawtherapee(
    rt_cli: str,
    src_path: Path,
    params: Dict[str, Any],
    max_side: Optional[int] = 1280,
) -> np.ndarray:
    """
    Run RawTherapee 5.13 CLI headlessly on src_path using a temporary UTF-8 no-BOM .pp3.
    Automatically applies matched Adobe Standard DCP (or embedded DNG DCP fallback) and patches
    AsShotNeutral + hides CalibrationIlluminant3=255 / CM3 in a disposable temp copy when needed
    so Pixel/DNG 1.6 files render with exact camera WB and zero `Cannot use camera white balance.` errors.
    Returns an oriented float32 RGB image in [0, 1] from 16-bit TIFF output.
    """
    if not rt_cli or not Path(rt_cli).exists():
        raise RuntimeError(f"rawtherapee-cli.exe not found: {rt_cli}")

    src_orient = _exif_orientation(src_path)
    eff_params = dict(params)
    is_dng = src_path.suffix.lower() == ".dng"

    with tempfile.TemporaryDirectory(prefix="photoai_rt_") as td:
        work = Path(td)
        eff_src = src_path
        if is_dng:
            if not eff_params.get("dcp_profile"):
                dcp = find_adobe_dcp(src_path)
                if dcp is not None:
                    eff_params["dcp_profile"] = str(dcp)
                else:
                    emb = work / "embedded.dcp"
                    if extract_embedded_dcp(src_path, emb):
                        eff_params["dcp_profile"] = str(emb)

            dmeta = _dng_meta(src_path)
            if (dmeta["has_as_shot_white_xy"] and not dmeta["has_as_shot_neutral"]) or dmeta["has_ci3_255"]:
                asn = dng_as_shot_neutral(src_path)
                if asn is not None:
                    patched = work / "wb_fixed.dng"
                    if patch_dng_for_rt_camwb(src_path, patched, asn):
                        eff_src = patched

        pp3_path = work / "recipe.pp3"
        out_tif = work / "rendered.tif"
        pp3_path.write_bytes(build_pp3_bytes(eff_params, max_side=max_side))

        cmd = [
            rt_cli,
            "-d",
            "-p",
            str(pp3_path),
            "-t",
            "-b16",
            "-Y",
            "-o",
            str(out_tif),
            "-c",
            str(eff_src),
        ]
        proc = None
        for attempt in range(2):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode == 0 and out_tif.exists():
                break
            # Retry once on transient Windows OpenMP/CRT crash codes inside rawtherapee-cli 5.13.
            if attempt == 0 and proc.returncode in (3221226505, -1073740791, 3221225477, -1073741819):
                if out_tif.exists():
                    out_tif.unlink(missing_ok=True)
                continue
            break
        if proc is None or proc.returncode != 0 or not out_tif.exists():
            rc = proc.returncode if proc is not None else -1
            msg = ((proc.stderr or proc.stdout)[-400:]) if proc is not None else "no process"
            raise RuntimeError(f"rawtherapee-cli failed (rc={rc}): {msg}")
        out_orient = _exif_orientation(out_tif)
        if tifffile is not None:
            arr = tifffile.imread(str(out_tif))
            if arr.dtype == np.uint16:
                out = arr.astype(np.float32) / 65535.0
            elif arr.dtype == np.uint8:
                out = arr.astype(np.float32) / 255.0
            else:
                out = np.clip(arr.astype(np.float32), 0.0, 1.0)
            out = np.clip(out[..., :3] if out.ndim == 3 else np.stack([out] * 3, axis=-1), 0.0, 1.0)
        else:
            with Image.open(str(out_tif)) as im:
                out = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    # Bake EXIF rotation if RawTherapee CLI `-d` left sensor-orientation pixels unrotated.
    if src_orient in (6, 8) and out_orient == 1 and out.shape[0] < out.shape[1]:
        out = np.rot90(out, 3 if src_orient == 6 else 1)
    elif src_orient == 3 and out_orient == 1:
        out = np.rot90(out, 2)

    # Note: DNG 1.6 ProfileGainTableMap is intentionally not applied (amplified corner tint & snow aliasing in tests).

    # Apply Black point & ShadowCompr in float32 (verified RT 5.13 ignores them in .pp3 on CLI Pixel DNGs!)
    bp = float(np.clip(eff_params.get("black", 0), -500, 800)) / 8000.0
    if abs(bp) > 1e-4:
        if bp > 0.0:
            out = np.clip((out - bp) / max(1e-4, 1.0 - bp), 0.0, 1.0)
        else:
            lift = abs(bp) * 0.6
            out = np.clip(lift + out * (1.0 - lift), 0.0, 1.0)
    sc = float(np.clip(eff_params.get("shadow_compr", 0), 0, 100)) / 100.0
    if sc > 1e-3:
        lum_s = np.clip(0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2], 1e-4, 1.0)
        w_s = np.clip((0.45 - lum_s) / 0.45, 0.0, 1.0) ** 1.4
        out = np.clip(out * np.clip(np.power(lum_s, -sc * 0.30 * w_s), 1.0, 1.85)[..., None], 0.0, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)
