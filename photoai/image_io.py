"""Image I/O, DNG white-balance metadata, float32 math primitives, and sky/horizon masking."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

try:
    import rawpy
except ImportError:
    rawpy = None

try:
    import tifffile
except ImportError:
    tifffile = None

try:
    from astropy.io import fits as afits
except ImportError:
    afits = None

RAW_EXTS = {".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef"}
FITS_EXTS = {".fit", ".fits", ".fts"}
RASTER_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp"}
FITS_HEADER_KEYS = ("OBJECT", "EXPTIME", "DATE-OBS", "FILTER", "TELESCOP", "INSTRUME")


def is_fits_file(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith((".fit.gz", ".fits.gz")) or path.suffix.lower() in FITS_EXTS


def is_raw_file(path: Path) -> bool:
    return path.suffix.lower() in RAW_EXTS


def luma(img01: np.ndarray) -> np.ndarray:
    if img01.ndim == 2:
        return img01.astype(np.float32, copy=False)
    return (0.2126 * img01[..., 0] + 0.7152 * img01[..., 1] + 0.0722 * img01[..., 2]).astype(np.float32)


def ensure_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    return arr[..., :3] if arr.shape[-1] == 4 else arr


def resample_2d_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast C-accelerated float32 bilinear resize (using Pillow mode='F' cleanly per plane)."""
    h, w = arr.shape[:2]
    if h == out_h and w == out_w:
        return arr.astype(np.float32, copy=True)
    if arr.ndim == 2:
        p = np.ascontiguousarray(arr, dtype=np.float32)
        return np.asarray(Image.fromarray(p, mode="F").resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.float32)
    chans = [
        np.asarray(
            Image.fromarray(np.ascontiguousarray(arr[..., c], dtype=np.float32), mode="F").resize(
                (out_w, out_h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        for c in range(arr.shape[2])
    ]
    return np.stack(chans, axis=-1)


def run_stripwise(
    img01: np.ndarray,
    fn: Callable[[np.ndarray, int, int, int, int], np.ndarray],
    max_chunk_rows: int = 128,
) -> np.ndarray:
    """Execute independent row-strip transforms across CPU threads cleanly on large (>1.5MP) images."""
    h, w = img01.shape[:2]
    if h * w <= 1_500_000 or h <= 64:
        return fn(img01, 0, h, h, w).astype(np.float32, copy=False)
    n_workers = min(8, os.cpu_count() or 4)
    step = max(64, min(max_chunk_rows, max(64, h // (n_workers * 2))))
    slices = [(y0, min(h, y0 + step)) for y0 in range(0, h, step)]
    out_shape = (h, w, img01.shape[2]) if img01.ndim == 3 else (h, w)
    out = np.empty(out_shape, dtype=np.float32)

    def _run(span: Tuple[int, int]) -> None:
        y0, y1 = span
        out[y0:y1] = fn(img01[y0:y1], y0, y1, h, w)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        list(pool.map(_run, slices))
    return out


def _box_blur_1d(arr: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r <= 0:
        return arr.astype(np.float32, copy=True)
    k = 2 * r + 1
    acc_dtype = np.float32 if k <= 33 else np.float64
    if axis == 0:
        pd = np.pad(arr.astype(acc_dtype), ((r, r), (0, 0)), mode="edge")
        cs = np.concatenate([np.zeros((1, arr.shape[1]), dtype=acc_dtype), np.cumsum(pd, axis=0)], axis=0)
        return ((cs[k:, :] - cs[:-k, :]) / float(k)).astype(np.float32)
    pd = np.pad(arr.astype(acc_dtype), ((0, 0), (r, r)), mode="edge")
    cs = np.concatenate([np.zeros((arr.shape[0], 1), dtype=acc_dtype), np.cumsum(pd, axis=1)], axis=1)
    return ((cs[:, k:] - cs[:, :-k]) / float(k)).astype(np.float32)


def _gaussian_1d(arr: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """Exact separable normalized 1D Gaussian filter with edge padding (zero sigma inflation at small radii)."""
    half = min(max(1, int(math.ceil(3.0 * sigma))), max(1, (arr.shape[axis] - 1) // 2))
    xs = np.arange(-half, half + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (xs / float(sigma)) ** 2)
    kern = (kern / float(np.sum(kern))).astype(np.float32)
    pad_spec = ((half, half), (0, 0)) if axis == 0 else ((0, 0), (half, half))
    pd = np.pad(arr.astype(np.float32, copy=False), pad_spec, mode="edge")
    acc = np.zeros_like(arr, dtype=np.float32)
    if axis == 0:
        n = arr.shape[0]
        for i, w in enumerate(kern):
            if w > 1e-6:
                acc += w * pd[i : i + n, :]
    else:
        n = arr.shape[1]
        for i, w in enumerate(kern):
            if w > 1e-6:
                acc += w * pd[:, i : i + n]
    return acc


def gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Accurate separable float32 Gaussian blur (exact kernel for sigma <= 4.5, downsampled exact kernel for larger)."""
    h, w = arr.shape[:2]
    if sigma <= 0.25 or min(h, w) < 4:
        return arr.astype(np.float32, copy=True)
    if arr.ndim == 3:
        if sigma > 4.5 and min(h, w) > 64:
            s = min(8, max(2, int(sigma // 3.0)))
            nh, nw = max(8, h // s), max(8, w // s)
            small = resample_2d_bilinear(arr, nh, nw)
            sig_s = float(sigma) / float(s)
            chans = [_gaussian_1d(_gaussian_1d(small[..., c], sig_s, 1), sig_s, 0) for c in range(arr.shape[-1])]
            return resample_2d_bilinear(np.stack(chans, axis=-1), h, w)
        return np.stack([gaussian_blur_2d(arr[..., c], sigma) for c in range(arr.shape[-1])], axis=-1)
    src = arr.astype(np.float32, copy=False)
    if sigma > 3.0 and min(h, w) > 64:
        s = min(8, max(2, int(sigma // 2.5)))
        nh, nw = max(8, h // s), max(8, w // s)
        small = resample_2d_bilinear(src, nh, nw)
        sig_s = float(sigma) / float(s)
        if sig_s <= 3.0:
            out_s = _gaussian_1d(_gaussian_1d(small, sig_s, 1), sig_s, 0)
        else:
            r_s = min(max(1, int(round(math.sqrt(sig_s ** 2 + 0.25) - 0.5))), max(1, min(nh, nw) // 3))
            out_s = small
            for _ in range(3):
                out_s = _box_blur_1d(_box_blur_1d(out_s, r_s, 1), r_s, 0)
        return resample_2d_bilinear(out_s, h, w)
    return _gaussian_1d(_gaussian_1d(src, sigma, 1), sigma, 0)


def guided_filter_base(lum: np.ndarray, r_sigma: float, eps: float = 0.02) -> np.ndarray:
    """Fast edge-preserving Guided Filter base luminance layer without full-res redundant blurs."""
    h, w = lum.shape[:2]
    if r_sigma > 4.5 and min(h, w) > 128:
        s = min(10, max(2, int(r_sigma // 3.0)))
        nh, nw = max(8, h // s), max(8, w // s)
        ls = resample_2d_bilinear(lum, nh, nw)
        sig_s = float(r_sigma) / float(s)
        mi = gaussian_blur_2d(ls, sig_s)
        vi = np.maximum(gaussian_blur_2d(ls * ls, sig_s) - mi * mi, 0.0)
        a_s = vi / (vi + float(eps))
        b_s = (1.0 - a_s) * mi
        a_full = resample_2d_bilinear(gaussian_blur_2d(a_s, sig_s), h, w)
        b_full = resample_2d_bilinear(gaussian_blur_2d(b_s, sig_s), h, w)
        return run_stripwise(
            lum,
            lambda p, y0, y1, _h, _w: np.clip(a_full[y0:y1] * p + b_full[y0:y1], 0.0, 1.0),
        )
    mi = gaussian_blur_2d(lum, r_sigma)
    vi = np.maximum(gaussian_blur_2d(lum * lum, r_sigma) - mi * mi, 0.0)
    a = vi / (vi + float(eps))
    b = (1.0 - a) * mi
    return np.clip(gaussian_blur_2d(a, r_sigma) * lum + gaussian_blur_2d(b, r_sigma), 0.0, 1.0).astype(np.float32)


def _blur_1d_vec(vec: np.ndarray, r: int) -> np.ndarray:
    if r <= 0 or vec.size < 3:
        return vec.astype(np.float32, copy=True)
    r = min(r, max(1, vec.size // 3))
    k = 2 * r + 1
    p = np.pad(vec.astype(np.float64), (r, r), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(p)])
    return ((cs[k:] - cs[:-k]) / float(k)).astype(np.float32)


def rgb_to_hsl(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    l = 0.5 * (cmax + cmin)
    s = np.zeros_like(l)
    denom = 1.0 - np.abs(2.0 * l - 1.0)
    valid = (delta > 1e-6) & (denom > 1e-6)
    s[valid] = np.clip(delta[valid] / denom[valid], 0.0, 1.0)

    h = np.zeros_like(l)
    nz = delta > 1e-6
    rm = nz & (cmax == r)
    gm = nz & (cmax == g) & (~rm)
    bm = nz & (~rm) & (~gm)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    return (h / 6.0) % 1.0, s, l


def hsl_to_rgb(h: np.ndarray, s: np.ndarray, l: np.ndarray) -> np.ndarray:
    h, s, l = h % 1.0, np.clip(s, 0.0, 1.0), np.clip(l, 0.0, 1.0)
    c = (1.0 - np.abs(2.0 * l - 1.0)) * s
    h6 = h * 6.0
    m = l - 0.5 * c
    r = c * np.clip(np.abs(h6 - 3.0) - 1.0, 0.0, 1.0) + m
    g = c * np.clip(2.0 - np.abs(h6 - 2.0), 0.0, 1.0) + m
    b = c * np.clip(2.0 - np.abs(h6 - 4.0), 0.0, 1.0) + m
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)


def screen_blend(base: np.ndarray, top: np.ndarray) -> np.ndarray:
    return (1.0 - (1.0 - np.clip(base, 0.0, 1.0)) * (1.0 - np.clip(top, 0.0, 1.0))).astype(np.float32)


def dng_baseline_exposure(path: Path) -> Optional[float]:
    """Read DNG BaselineExposure EV tag (returns float or None)."""
    if tifffile is None or path.suffix.lower() != ".dng":
        return None
    try:
        with tifffile.TiffFile(str(path)) as tf:
            be = tf.pages[0].tags.get("BaselineExposure")
            if be is None:
                return None
            val = be.value
            if isinstance(val, (tuple, list)) and len(val) >= 2 and float(val[1]) != 0.0:
                return float(val[0]) / float(val[1])
            return float(val)
    except Exception:
        return None


def dng_as_shot_wb(path: Path) -> Tuple[Optional[int], Optional[float], Optional[list]]:
    """
    Extract (CCT_Kelvin, RawTherapee_Green_Tint, rawpy_user_wb_4) from DNG AsShotWhiteXY
    and ColorMatrix2 when available. Fixes Pixel/computational DNGs where LibRaw reports
    cam_wb = [0, 1, 0, 0].
    """
    if tifffile is None or path.suffix.lower() != ".dng":
        return None, None, None
    try:
        with tifffile.TiffFile(str(path)) as tf:
            tags = tf.pages[0].tags
            if "AsShotWhiteXY" not in tags:
                return None, None, None
            xy = tags["AsShotWhiteXY"].value
            x, y = float(xy[0]) / float(xy[1]), float(xy[2]) / float(xy[3])
            if y <= 1e-6:
                return None, None, None

            # McCamy (1992) CCT approximation: n = (x - 0.3320) / (0.1858 - y)
            denom_xy = 0.1858 - y
            if abs(denom_xy) <= 1e-6:
                return None, None, None
            n = (x - 0.3320) / denom_xy
            cct = float(np.clip(449.0 * (n ** 3) + 3525.0 * (n ** 2) + 6823.3 * n + 5520.33, 2200.0, 12000.0))

            # CIE 1960 uv signed Duv relative to Planckian locus -> RawTherapee Green tint (~1.0 neutral)
            denom = max(1e-6, -2.0 * x + 12.0 * y + 3.0)
            u, v = 4.0 * x / denom, 6.0 * y / denom
            t = cct
            u_p = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (
                1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t
            )
            v_p = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (
                1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t
            )
            duv = math.hypot(u - u_p, v - v_p) * (1.0 if v >= v_p else -1.0)
            green = float(np.clip(1.0 - duv * 8.0, 0.85, 1.15))

            user_wb = None
            cm_tag = tags.get("ColorMatrix2") or tags.get("ColorMatrix1")
            if cm_tag is not None:
                cm_raw = cm_tag.value
                if len(cm_raw) == 18:
                    cm = np.array([cm_raw[i] / cm_raw[i + 1] for i in range(0, 18, 2)], dtype=np.float64).reshape(3, 3)
                else:
                    cm = np.array(cm_raw, dtype=np.float64).reshape(3, 3)
                xyz = np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)
                cam = np.maximum(cm @ xyz, 1e-6)
                gains = (1.0 / cam)
                gains = gains / gains[1]
                user_wb = [float(gains[0]), float(gains[1]), float(gains[2]), float(gains[1])]
            return round(cct), round(green, 3), user_wb
    except Exception:
        return None, None, None


def detect_mode(path: Path, requested_mode: str = "auto") -> str:
    """Resolve effective editing mode: normal, nightscape, or deep_sky."""
    req = (requested_mode or "auto").strip().lower()
    if req in {"normal", "nightscape", "deep_sky"}:
        return req
    if is_fits_file(path):
        return "deep_sky"
    name_up = path.name.upper()
    if "NIGHT" in name_up or "ASTRO" in name_up or "MILKY" in name_up:
        return "nightscape"
    return "normal"


def mtf_display(img01: np.ndarray, target_bg: float = 0.11) -> np.ndarray:
    """
    Channel-neutralized linked luminance MTF preview stretch for linear astro data.
    Subtracts each channel's 1.0th-percentile sky pedestal independently before stretching
    so linear sensor previews keep clean dark charcoal backgrounds without color cast.
    """
    arr = np.clip(img01, 0.0, 1.0).astype(np.float32)
    norm = np.empty_like(arr)
    for c in range(3):
        ped = max(0.0, float(np.percentile(arr[..., c], 1.0)) * 0.90)
        norm[..., c] = np.clip((arr[..., c] - ped) / max(1e-6, 1.0 - ped), 0.0, 1.0)
    lum = luma(norm)
    x = float(np.median(lum))
    if x <= 1e-6 or x >= 0.9999:
        return norm
    t = float(np.clip(target_bg, 0.05, 0.35))
    m = float(np.clip((x * (1.0 - t)) / max(1e-6, t - x * (2.0 * t - 1.0)), 0.0005, 0.9995))
    y_lum = ((m - 1.0) * lum) / ((2.0 * m - 1.0) * lum - m + 1e-7)
    gain = np.minimum(y_lum / (lum + 1e-5), 120.0)
    return np.clip(norm * gain[..., None], 0.0, 1.0).astype(np.float32)


def display_image(img01: np.ndarray, is_linear: bool) -> np.ndarray:
    return mtf_display(img01, 0.14) if is_linear else np.clip(img01, 0.0, 1.0).astype(np.float32)


def read_fits_master(path: Path) -> Tuple[np.ndarray, bool, Any]:
    if afits is None:
        raise RuntimeError("astropy is required to read FITS files.")
    with afits.open(str(path)) as hdul:
        data, hdr = None, None
        for hdu in hdul:
            if hdu.data is not None:
                data, hdr = hdu.data, hdu.header.copy()
                break
        if data is None:
            raise RuntimeError(f"No image HDU found in {path}")
    arr = np.asarray(data)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.int16:
        arr = (arr.astype(np.float32) + 32768.0) / 65535.0
    else:
        arr = arr.astype(np.float32)
        mx = float(np.nanpercentile(arr, 99.99)) if arr.size else 1.0
        if mx > 1.5:
            arr = arr / mx
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(ensure_rgb(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)), 0.0, 1.0).astype(np.float32)
    is_lin = float(np.median(luma(arr))) < 0.06
    return arr, is_lin, hdr


def write_fits_master(img01: np.ndarray, path: Path, header: Any = None) -> None:
    if afits is None:
        raise RuntimeError("astropy is required to write FITS files.")
    cube = np.transpose(np.clip(ensure_rgb(img01), 0.0, 1.0).astype(np.float32), (2, 0, 1))
    hdu = afits.PrimaryHDU(data=cube)
    if header is not None:
        for key in FITS_HEADER_KEYS:
            if key in header:
                hdu.header[key] = header[key]
    hdu.writeto(str(path), overwrite=True)


def read_image_master(path: Path, linear: bool = False) -> Tuple[np.ndarray, bool, Any]:
    """Load FITS, RAW (using AsShotWhiteXY fallback if needed), TIFF, or raster image into float32 [0,1]."""
    if is_fits_file(path):
        return read_fits_master(path)
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        if rawpy is None:
            raise RuntimeError("rawpy is required to decode RAW files.")
        _, _, dng_wb = dng_as_shot_wb(path)
        with rawpy.imread(str(path)) as raw:
            cwb = list(raw.camera_whitebalance)
            has_cam_wb = len(cwb) >= 3 and all(float(cwb[i]) > 0.05 for i in range(3))
            kw: dict = {
                "output_bps": 16,
                "output_color": rawpy.ColorSpace.sRGB,
                "no_auto_bright": linear,
                "auto_bright_thr": 0.001 if not linear else 0.0,
                "gamma": (1, 1) if linear else (2.222, 4.5),
                "highlight_mode": rawpy.HighlightMode.Reconstruct(5),
            }
            if has_cam_wb:
                kw["use_camera_wb"] = True
            elif dng_wb is not None:
                kw["user_wb"] = dng_wb
            else:
                kw["use_auto_wb"] = True
            rgb16 = raw.postprocess(**kw)
        return rgb16.astype(np.float32) / 65535.0, bool(linear), None

    if ext in {".tif", ".tiff"} and tifffile is not None:
        arr = tifffile.imread(str(path))
        if arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            mx = float(np.nanpercentile(arr, 99.99)) if arr.size else 1.0
            if mx > 1.5:
                arr = arr / mx
        arr = np.clip(ensure_rgb(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)), 0.0, 1.0)
        return arr, bool(linear or float(np.median(luma(arr))) < 0.04), None

    with Image.open(str(path)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(rgb, dtype=np.float32) / 255.0, False, None


_SRGB_ICC_BYTES: Optional[bytes] = None


def get_srgb_icc_bytes() -> Optional[bytes]:
    """Return standard sRGB ICC profile bytes (prefers RTv4_sRGB.icc if installed, else Pillow CMS)."""
    global _SRGB_ICC_BYTES
    if _SRGB_ICC_BYTES is not None:
        return _SRGB_ICC_BYTES or None
    prog = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
    rt_icc = prog / "RawTherapee" / "5.13" / "iccprofiles" / "output"
    for cand in (
        rt_icc / "RTv4_sRGB.icc",
        rt_icc / "RTv2_sRGB.icc",
    ):
        if cand.exists():
            try:
                _SRGB_ICC_BYTES = cand.read_bytes()
                return _SRGB_ICC_BYTES
            except Exception:
                pass
    try:
        from PIL import ImageCms
        _SRGB_ICC_BYTES = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        return _SRGB_ICC_BYTES
    except Exception:
        _SRGB_ICC_BYTES = b""
        return None


def extract_dng_exif_bytes(src_path: Path, software: str = "PhotoAI + RawTherapee 5.13") -> Optional[bytes]:
    """Build standard JPEG/TIFF EXIF bytes preserving key camera metadata from source DNG/raster."""
    try:
        ex = Image.Exif()
        ex[274] = 1  # Orientation baked upright
        ex[305] = software
        if tifffile is not None and src_path.suffix.lower() in {".dng", ".tif", ".tiff"}:
            with tifffile.TiffFile(str(src_path)) as tf:
                tags = tf.pages[0].tags
                if "Make" in tags:
                    ex[271] = str(tags["Make"].value).strip()
                if "Model" in tags:
                    ex[272] = str(tags["Model"].value).strip()
                if "DateTime" in tags:
                    ex[306] = str(tags["DateTime"].value).strip()
                et_tag = tags.get("ExifTag")
                if et_tag is not None and isinstance(et_tag.value, dict):
                    ev = et_tag.value
                    sub = ex.get_ifd(0x8769)
                    if ev.get("DateTimeOriginal"):
                        sub[36867] = str(ev["DateTimeOriginal"]).strip()
                    if ev.get("DateTimeDigitized"):
                        sub[36868] = str(ev["DateTimeDigitized"]).strip()
                    exp_t = ev.get("ExposureTime")
                    if isinstance(exp_t, (tuple, list)) and len(exp_t) >= 2 and exp_t[1]:
                        sub[33434] = float(exp_t[0]) / float(exp_t[1])
                    fn = ev.get("FNumber")
                    if isinstance(fn, (tuple, list)) and len(fn) >= 2 and fn[1]:
                        sub[33437] = float(fn[0]) / float(fn[1])
                    iso = ev.get("ISOSpeedRatings") or ev.get("PhotographicSensitivity")
                    if iso is not None:
                        sub[34855] = int(iso[0] if isinstance(iso, (tuple, list)) else iso)
                    fl = ev.get("FocalLength")
                    if isinstance(fl, (tuple, list)) and len(fl) >= 2 and fl[1]:
                        sub[37386] = float(fl[0]) / float(fl[1])
                    fl35 = ev.get("FocalLengthIn35mmFilm")
                    if fl35 is not None:
                        sub[41989] = int(fl35[0] if isinstance(fl35, (tuple, list)) else fl35)
                    if ev.get("LensModel"):
                        sub[42036] = str(ev["LensModel"]).strip()
        else:
            with Image.open(str(src_path)) as im:
                raw_ex = im.getexif()
                if raw_ex:
                    return raw_ex.tobytes()
        return ex.tobytes()
    except Exception:
        return None


def save_jpg(
    img01: np.ndarray,
    path: Path,
    max_side: int = 0,
    quality: int = 98,
    icc_profile: Optional[bytes] = None,
    exif_bytes: Optional[bytes] = None,
) -> None:
    pil = Image.fromarray(np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    if max_side and max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    kw: dict = {"format": "JPEG", "quality": quality, "subsampling": 0 if quality >= 92 else 2}
    icc = icc_profile if icc_profile is not None else get_srgb_icc_bytes()
    if icc:
        kw["icc_profile"] = icc
    if exif_bytes:
        kw["exif"] = exif_bytes
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        pil.save(str(tmp), **kw)
        os.replace(str(tmp), str(path))
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def save_tiff_16bit(img01: np.ndarray, path: Path) -> None:
    arr16 = np.clip(img01 * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    if tifffile is not None:
        tifffile.imwrite(str(path), arr16)
    else:
        Image.fromarray((arr16 >> 8).astype(np.uint8), mode="RGB").save(str(path))


def is_valid_jpg(path: Path, min_bytes: int = 16384) -> bool:
    """Verify a JPEG output exists, is non-trivial in size, and passes Pillow header/stream integrity."""
    try:
        if not path.is_file() or path.stat().st_size < min_bytes:
            return False
        with Image.open(str(path)) as im:
            if im.format != "JPEG":
                return False
            im.verify()
        return True
    except Exception:
        return False


def build_sky_mask(
    img01: np.ndarray, is_linear: bool = False, force: bool = False
) -> Tuple[Optional[np.ndarray], float, Optional[np.ndarray]]:
    """
    Detect a sky/foreground horizon ridge using luminance drop, vertical smoothness,
    blue-chroma ratio (for foggy/city/forest daylight horizons), and isolated star density.
    Returns (sky_mask [H,W] in [0,1] or None, confidence, horizon_band [H,W] or None).
    """
    h, w = img01.shape[:2]
    if min(h, w) < 64:
        return None, 0.0, None
    disp = display_image(img01, is_linear)
    lum = luma(disp)
    scale = min(1.0, 384.0 / float(max(h, w)))
    hs, ws = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    lum_s = resample_2d_bilinear(lum, hs, ws)
    smooth_s = gaussian_blur_2d(lum_s, 1.2)
    rgb_s = np.stack([resample_2d_bilinear(disp[..., c], hs, ws) for c in range(3)], axis=-1)
    # Foggy/overcast/city skies are smoother and bluer than forest/building silhouettes below the horizon.
    blue_exc = np.clip(rgb_s[..., 2] - 0.5 * (rgb_s[..., 0] + rgb_s[..., 1]), -0.25, 0.50).astype(np.float32)
    tex_s = gaussian_blur_2d(np.abs(lum_s - smooth_s), 2.5)
    flat_s = np.clip(1.0 - tex_s * 12.0, 0.0, 1.0).astype(np.float32)

    stars_s = (np.clip(lum_s - gaussian_blur_2d(lum_s, 2.2), 0.0, 1.0) > 0.045).astype(np.float32)
    star_dens = gaussian_blur_2d(stars_s, 3.5)

    band = max(4, hs // 12)
    cs_lum = np.concatenate([np.zeros((1, ws), dtype=np.float64), np.cumsum(smooth_s.astype(np.float64), axis=0)], axis=0)
    cs_star = np.concatenate([np.zeros((1, ws), dtype=np.float64), np.cumsum(star_dens.astype(np.float64), axis=0)], axis=0)
    cs_blue = np.concatenate([np.zeros((1, ws), dtype=np.float64), np.cumsum(blue_exc.astype(np.float64), axis=0)], axis=0)
    cs_flat = np.concatenate([np.zeros((1, ws), dtype=np.float64), np.cumsum(flat_s.astype(np.float64), axis=0)], axis=0)

    y_min, y_max = max(band, int(0.18 * hs)), min(hs - band - 1, int(0.92 * hs))
    if y_max <= y_min:
        return None, 0.0, None

    ys = np.arange(y_min, y_max, dtype=np.int32)
    above_lum = (cs_lum[ys, :] - cs_lum[ys - band, :]) / float(band)
    below_lum = (cs_lum[ys + band, :] - cs_lum[ys, :]) / float(band)
    above_star = (cs_star[ys, :] - cs_star[ys - band, :]) / float(band)
    below_star = (cs_star[ys + band, :] - cs_star[ys, :]) / float(band)
    above_blue = (cs_blue[ys, :] - cs_blue[ys - band, :]) / float(band)
    below_blue = (cs_blue[ys + band, :] - cs_blue[ys, :]) / float(band)
    above_flat = (cs_flat[ys, :] - cs_flat[ys - band, :]) / float(band)
    below_flat = (cs_flat[ys + band, :] - cs_flat[ys, :]) / float(band)

    pos_prior = -0.04 * (((ys.astype(np.float32) / float(hs)) - 0.62) ** 2)[:, None]
    score = (
        1.45 * (above_lum - below_lum)
        + 8.0 * (above_star - below_star)
        + 1.35 * (above_blue - below_blue)
        + 0.45 * (above_flat - below_flat)
    ).astype(np.float32) + pos_prior
    ridge_y = ys[np.argmax(score, axis=0)].astype(np.float32)
    ridge_scores = np.max(score, axis=0)
    ridge_smooth = _blur_1d_vec(_blur_1d_vec(ridge_y, max(2, ws // 48)), max(2, ws // 48))

    yy = np.arange(hs, dtype=np.float32)[:, None]
    dist = ridge_smooth[None, :] - yy
    feather = max(4.0, hs * 0.045)
    geom_sky = 1.0 / (1.0 + np.exp(-np.clip(dist / feather, -12.0, 12.0)))

    sky_vals, fg_vals = smooth_s[geom_sky > 0.75], smooth_s[geom_sky < 0.25]
    if sky_vals.size < 20 or fg_vals.size < 20:
        return None, 0.0, None

    sky_med, fg_med = float(np.median(sky_vals)), float(np.median(fg_vals))
    star_sep = max(0.0, float(np.mean(star_dens[geom_sky > 0.75])) - float(np.mean(star_dens[geom_sky < 0.25])))
    conf = float(np.clip(float(np.median(ridge_scores)) * 2.2 + abs(sky_med - fg_med) * 1.4 + star_sep * 12.0, 0.0, 1.0))
    sky_frac = float(np.mean(geom_sky > 0.5))

    if not force and (conf < 0.28 or sky_frac < 0.18 or sky_frac > 0.92):
        return None, conf, None

    mid_band = (geom_sky > 0.01) & (geom_sky < 0.99)
    refined = geom_sky.copy()
    if abs(sky_med - fg_med) > 0.015:
        thresh = 0.5 * (sky_med + fg_med)
        span = max(0.015, abs(sky_med - fg_med) * 0.35)
        if sky_med > fg_med:
            lum_vote = 1.0 / (1.0 + np.exp(-np.clip((lum_s - thresh) / span, -12.0, 12.0)))
        else:
            lum_vote = 1.0 / (1.0 + np.exp(-np.clip((thresh - lum_s) / span, -12.0, 12.0)))
        refined[mid_band] = 0.20 * geom_sky[mid_band] + 0.80 * lum_vote[mid_band]

    # Edge-preserving Guided Filter matting so sky/foreground transitions hug tree & ridge edges with zero halos
    r_g = max(8.0, min(hs, ws) * 0.06)
    m_i = gaussian_blur_2d(lum_s, r_g)
    m_p = gaussian_blur_2d(refined, r_g)
    v_i = np.maximum(gaussian_blur_2d(lum_s * lum_s, r_g) - m_i * m_i, 0.0)
    cov_ip = gaussian_blur_2d(lum_s * refined, r_g) - m_i * m_p
    a_g = cov_ip / (v_i + 0.005)
    b_g = m_p - a_g * m_i
    refined = np.clip(gaussian_blur_2d(a_g, r_g) * lum_s + gaussian_blur_2d(b_g, r_g), 0.0, 1.0)
    # Soft band sitting just above the horizon (for light-pollution glow reduction)
    band_sigma = max(6.0, hs * 0.09)
    horizon_s = np.exp(-0.5 * ((dist - band_sigma * 0.55) / band_sigma) ** 2) * np.clip(refined * 1.3, 0.0, 1.0)
    return (
        np.clip(resample_2d_bilinear(refined, h, w), 0.0, 1.0),
        conf,
        np.clip(resample_2d_bilinear(horizon_s.astype(np.float32), h, w), 0.0, 1.0),
    )
