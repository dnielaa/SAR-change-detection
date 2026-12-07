#!/usr/bin/env python
# coding: utf-8

# # Data downloading and preprocessing
# 
# ## Product specification and radiometric representation
# 
# In this notebook, we are going to download the data that is going to be used for change detection. This data is distributed by ICEYE and it is SAR data (GRD) from Tenerife on the dates of 2026-02-11 and 2026-02-12. Even though we don't expect much change, it is enough for developing this project as we can see differences in the waves around the island. In real situations, this is not practical, but there are solutions for avoiding detecting changes away from land.
# 
# Unlike Single Look Complex (SLC) products, GRD products have already been detected, multi-looked during ground-segment processing, and projected onto an Earth ellipsoid model (more information about this particular data can be found at https://sar.iceye.com/latest/productspecification/introduction/). Consequently:
# 1. **No interferometric phase:** Only backscatter amplitude $A \ge 0$ is preserved (`coherence = None`).
# 2. **Quantization & Sentinel Values:** Pixel values are stored as unsigned 16-bit integers ($A \in \{0, 1, \dots, 65535\}$), where:
#    * $A = 0$ encodes **NoData** (outside the swath footprint).
#    * $A = A_{\max}$ ($65535$ for `uint16`) indicates **sensor saturation** caused by strong corner reflectors.
# 
# Firstly, we are going to implement a function for downloading the GRD products.

# In[1]:


"""ICEYE open-data GRD products for the Tenerife pair 8798324 (2026-02-11) / 8807573 (2026-02-12)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

_BASE = "https://iceye-open-data-catalog.s3.amazonaws.com/data/stacks/tenerife/"

PRODUCTS: dict[str, str] = {
    "amplitude_t1.tif": _BASE + "ICEYE_ETH0SV_20260211T021259Z_8798324_X53_SM/ICEYE_ETH0SV_20260211T021259Z_8798324_X53_SM_GRD.tif",
    "amplitude_t2.tif": _BASE + "ICEYE_ETH0SV_20260212T021302Z_8807573_X53_SM/ICEYE_ETH0SV_20260212T021302Z_8807573_X53_SM_GRD.tif",
}


def _remote_size(url: str, timeout: float = 60) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def _download(url: str, tmp: Path, expected: int, chunk: int = 16 << 20, timeout: float = 60) -> None:
    done = 0
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while block := r.read(chunk):
            f.write(block)
            done += len(block)
            print(f"\r      {done / expected:6.1%}", end="", flush=True)
    print()
    if done != expected:
        raise IOError(f"Incomplete download: {done} of {expected} bytes")


def download_products(dest: str | Path, products: dict[str, str] = PRODUCTS) -> dict[str, Path]:
    """Download both GRD products into ``dest`` (skipping complete files)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, url in products.items():
        path = dest / name
        size = _remote_size(url)
        if path.exists() and path.stat().st_size == size:
            print(f"[skip] {name} ({size / 1e9:.2f} GB already present)")
        else:
            print(f"[get ] {name} ({size / 1e9:.2f} GB) <- {url}")
            tmp = path.with_suffix(path.suffix + ".part")
            try:
                _download(url, tmp, size)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(path)
        out[name] = path
    return out


# Now that we can download the ICEYE products, we can move on to the next steps, where we make this very heavy data easier to work with.
# 
# ## 1.2 On-the-Fly Geometric Coregistration (`WarpedVRT`) & Preview Reading
# 
# Because $t_1$ and $t_2$ are independent GRD acquisitions, their raster grids do not share identical pixel dimensions $(H, W)$ or sub-pixel origin offsets. Comparing unaligned pixels directly would introduce false change detections along high-contrast edges (buildings, coastlines, terrain ridges).
# 
# Instead of duplicating a multi-gigabyte reprojected GeoTIFF on disk, `_open_aligned_pair` wraps `amplitude_t2.tif` in a GDAL **`WarpedVRT`** (Virtual Raster) configured with the exact Coordinate Reference System ($\text{CRS}_1$), affine geotransform ($T_1$), and dimensions $(W_1, H_1)$ of `amplitude_t1.tif`.
# 
# ### Coordinate Mapping & Bilinear Resampling
# For any target pixel centre $(c+\tfrac12, r+\tfrac12)$ in the $t_1$ grid, the virtual raster maps its coordinates into the $t_2$ pixel space. If both rasters share the same CRS, this is the affine composition
# 
# $$\begin{pmatrix} c' \\ r' \\ 1 \end{pmatrix} = T_2^{-1} \, T_1 \begin{pmatrix} c+\frac12 \\ r+\frac12 \\ 1 \end{pmatrix}$$
# 
# (otherwise a CRS reprojection is inserted between $T_1$ and $T_2^{-1}$). Since $(c', r')$ is generally not an integer, $A_2^{\text{aligned}}$ is obtained by bilinear interpolation of the four nearest pixel centres, with $\Delta r = (r'-\tfrac12) - \lfloor r'-\tfrac12 \rfloor$ (and likewise $\Delta c$).
# 
# **Caveats.** `src_nodata=0` is set so that NoData pixels are excluded from the interpolation kernel. Bilinear interpolation smooths the speckle of $t_2$ but not of $t_1$, and the GRD is only projected on an ellipsoid (no DEM/terrain correction), so residual parallax errors remain over relief.
# 
# ### Decimated Crop Reading (`read_aligned_pair_preview`) & `Scene` Container
# * **`Scene` dataclass:** Bundles the preprocessed 2D arrays (`amp1`, `amp2`), `coherence=None`, the multilook `factor`, the original `full_shape`, and `saturated_fraction`.
# * **`read_aligned_pair_preview`:** Reads a sub-window `(a1, a2)` of both aligned rasters downsampled on the fly via GDAL's `out_shape` parameter so its longest side equals `max_side` ($s = \max(W_{\text{win}}, H_{\text{win}}) / \text{max\_side}$). This enables fast visualization of full-resolution cluster zooms without loading full scenes into RAM.

# In[8]:


from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


@dataclass
class Scene:
    amp1: np.ndarray               # multilooked amplitude t1 (NaN = no data)
    amp2: np.ndarray               # multilooked amplitude t2 aligned to t1
    coherence: np.ndarray | None   # always None for GRD products
    factor: int
    full_shape: tuple[int, int]    # (H, W) of the FULL t1 raster, even if a window was read
    saturated_fraction: float


def _open_aligned_pair(data_dir: str | Path):
    """Open amplitude_t1.tif and wrap amplitude_t2.tif in a WarpedVRT matching t1's grid."""
    data_dir = Path(data_dir)
    d1 = rasterio.open(data_dir / "amplitude_t1.tif")
    try:
        raw_d2 = rasterio.open(data_dir / "amplitude_t2.tif")
    except Exception:
        d1.close()
        raise
    try:
        d2 = WarpedVRT(
            raw_d2,
            crs=d1.crs,
            transform=d1.transform,
            width=d1.width,
            height=d1.height,
            resampling=Resampling.bilinear,
            src_nodata=0,   # A = 0 is NoData: keep it out of the interpolation kernel
            nodata=0,       # and write 0 outside t2's footprint
        )
    except Exception:
        raw_d2.close()
        d1.close()
        raise
    return d1, raw_d2, d2


def read_aligned_pair_preview(
    data_dir: str | Path,
    max_side: int = 900,
    window: Window | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimated read of aligned (amp1, amp2) for cluster zooms (area-averaged, never upsampled)."""
    d1, raw_d2, d2 = _open_aligned_pair(data_dir)
    try:
        win = window or Window(0, 0, d1.width, d1.height)
        scale = max(1.0, max(win.width, win.height) / max_side)
        out_shape = (max(1, round(win.height / scale)), max(1, round(win.width / scale)))
        a1 = d1.read(1, window=win, out_shape=out_shape, resampling=Resampling.average)
        a2 = d2.read(1, window=win, out_shape=out_shape, resampling=Resampling.average)
        return a1, a2
    finally:
        d2.close()
        raw_d2.close()
        d1.close()


# ## 1.3 Speckle Reduction via Intensity *Multilooking* (`multilook`)
# 
# Coherent SAR imaging suffers from multiplicative **speckle noise** modeled by Goodman's fully developed speckle model:
# 
# $$I(u, v) = R(u, v) \cdot n(u, v)$$
# 
# where $R(u, v)$ is the true terrain radar cross-section and $n(u, v)$ follows a Gamma distribution with unit mean and variance $1/L$ (where $L$ is the equivalent number of looks).
# 
# ### Why Average Intensity ($A^2$) Instead of Linear Amplitude ($A$)?
# Backscattered electromagnetic power is proportional to **intensity** $I = A^2$, not linear amplitude $A$. Averaging linear amplitudes directly introduces a negative radiometric bias (since $\mathbb{E}[\sqrt{I}] < \sqrt{\mathbb{E}[I]}$ by Jensen's inequality).
# 
# For a spatial block $B_{i,j}$ of size $f \times f$ (with $f = \text{factor}$), `multilook` averages squared amplitudes over the valid mask $V = \{ (u,v) : A_1(u,v) > 0 \land A_2(u,v) > 0 \}$ and then takes the square root:
# 
# $$A_{\text{ml}}(i, j) = \sqrt{\frac{\sum_{(u,v) \in B_{i,j}} \mathbb{I}_V(u, v)\, A(u, v)^2}{\sum_{(u,v) \in B_{i,j}} \mathbb{I}_V(u, v)}}$$
# 
# ### Implementation Edge Cases
# * **Full-resolution bypass (`factor == 1`):** Skips block reshaping, casts directly to `float32`, and sets invalid pixels to `NaN`.
# * **Trailing edge truncation:** Dimensions are cropped to exact multiples of $f$ ($\lfloor H/f \rfloor f \times \lfloor W/f \rfloor f$) so incomplete border blocks are discarded cleanly.
# * **Variance reduction:** averaging $N=f^2$ pixels reduces speckle variance by up to $N$ (e.g. $16\times$ for $f=4$). The real gain is lower because GRD pixels are oversampled and therefore correlated.
# * **Edge blocks:** blocks with fewer than `min_valid_fraction` valid pixels are set to NaN.

# In[6]:


def multilook(
    amplitude: np.ndarray,
    factor: int,
    valid: np.ndarray | None = None,
    min_valid_fraction: float = 0.5,
) -> np.ndarray:
    """Average intensities (A^2) over factor x factor blocks and return amplitude.

    Pixels with A <= 0 or non-finite are treated as no data (unless `valid` is given).
    Output blocks with fewer than `min_valid_fraction` valid pixels are NaN.
    """
    if valid is None:
        valid = (amplitude > 0) & np.isfinite(amplitude)

    if factor == 1:
        out = amplitude.astype(np.float32)
        out[~valid] = np.nan
        return out

    h, w = amplitude.shape
    h2, w2 = h // factor, w // factor
    a = amplitude[: h2 * factor, : w2 * factor].astype(np.float32)
    valid = valid[: h2 * factor, : w2 * factor]
    intensity = np.where(valid, a * a, np.float32(0.0))

    s = intensity.reshape(h2, factor, w2, factor).sum(axis=(1, 3), dtype=np.float64)
    n = valid.reshape(h2, factor, w2, factor).sum(axis=(1, 3))

    out = np.full((h2, w2), np.nan, dtype=np.float32)
    ok = (n > 0) & (n >= min_valid_fraction * factor * factor)
    out[ok] = np.sqrt(s[ok] / n[ok])
    return out


# ## 1.4 Memory-Bounded Strip Processing & GeoTIFF Export
# 
# Full-resolution ICEYE scenes contain $\sim 675\text{ megapixels}$. Loading both scenes simultaneously in `float32` would require over $5\text{ GB}$ of RAM before any filtering begins.
# 
# ### Strip Alignment Constraint (`_strips`) & Streaming (`load_scene`)
# `_strips` partitions the scene height $H$ into horizontal windows of height $\Delta r_{\text{strip}}$ (default `2048` rows). Both the strip step and the usable height are snapped to exact multiples of the multilook factor $f$:
# 
# $$\text{step} = \max\!\left(f,\; \left\lfloor \frac{\text{rows}}{f} \right\rfloor f \right), \qquad H_{\text{usable}} = \left\lfloor \frac{H}{f} \right\rfloor f$$
# 
# Inside `load_scene`, each strip is read sequentially:
# 1. **Validity & Saturation Accounting:** Builds the joint valid mask (`a1 > 0`, `a2 > 0`, and finite) and counts saturated pixels where either acquisition hits the sensor ceiling (`np.iinfo(dtype).max` for integer rasters, or `np.inf` for floating-point rasters), yielding `saturated_fraction = n_sat / max(n_valid, 1)`.
# 2. **Multilooking & Assembly:** Applies `multilook` to both strips and vertically concatenates all processed chunks via `np.vstack`.
# 
# ### Georeferenced GeoTIFF Export (`write_raster`)
# When exporting multilooked maps (`change_map.tif`, `asymmetry.tif`), `write_raster` preserves the original $\text{CRS}$ from `ref_tif` (`amplitude_t1.tif`) and updates its affine transform $T_{\text{orig}}$ by composing a window offset translation $(c_0, r_0)$ with a pixel-size scaling factor $f$:
# 
# $$T_{\text{out}} = T_{\text{orig}} \cdot \begin{pmatrix} 1 & 0 & c_0 \\ 0 & 1 & r_0 \\ 0 & 0 & 1 \end{pmatrix} \cdot \begin{pmatrix} f & 0 & 0 \\ 0 & f & 0 \\ 0 & 0 & 1 \end{pmatrix}$$
# 
# The output raster is written with `nodata` metadata, lossless **`deflate` compression**, and internal **`tiled=True`** storage for fast spatial querying in GIS software (e.g., QGIS).

# In[10]:


from rasterio.transform import Affine


def _strips(height: int, factor: int, rows: int):
    step = max(factor, (rows // factor) * factor)
    usable = (height // factor) * factor
    for r0 in range(0, usable, step):
        yield r0, min(step, usable - r0)


def load_scene(
    data_dir: str | Path,
    factor: int = 4,
    strip_rows: int = 2048,
    window: Window | None = None,
) -> Scene:
    """Read both GRD amplitudes strip by strip, warping t2 onto t1's grid."""
    d1, raw_d2, d2 = _open_aligned_pair(data_dir)
    try:
        full_shape = (d1.height, d1.width)
        win = window or Window(0, 0, d1.width, d1.height)
        h, w = int(win.height), int(win.width)
        a1_parts, a2_parts = [], []
        n_valid = n_sat = 0

        # Saturation: exact for t1; approximate for t2, because bilinear resampling
        # blends saturated pixels with their neighbours (values rarely stay at the max).
        is_int = np.issubdtype(np.dtype(d1.dtypes[0]), np.integer)
        sat_val = np.iinfo(d1.dtypes[0]).max if is_int else None

        for r0, nr in _strips(h, factor, strip_rows):
            sw = Window(win.col_off, win.row_off + r0, w, nr)
            a1 = d1.read(1, window=sw)
            a2 = d2.read(1, window=sw)
            valid = (a1 > 0) & (a2 > 0) & np.isfinite(a1) & np.isfinite(a2)
            n_valid += int(valid.sum())
            if sat_val is not None:
                n_sat += int((valid & ((a1 >= sat_val) | (a2 >= sat_val))).sum())
            a1_parts.append(multilook(a1, factor, valid))
            a2_parts.append(multilook(a2, factor, valid))
    finally:
        d2.close()
        raw_d2.close()
        d1.close()

    return Scene(
        amp1=np.vstack(a1_parts),
        amp2=np.vstack(a2_parts),
        coherence=None,
        factor=factor,
        full_shape=full_shape,
        saturated_fraction=n_sat / max(n_valid, 1),
    )


def write_raster(
    path: str | Path,
    arr: np.ndarray,
    factor: int,
    ref_tif: str | Path,
    col_off: int = 0,
    row_off: int = 0,
    nodata=None,
) -> None:
    """Write a georeferenced GeoTIFF preserving CRS and scaled transform from ref_tif."""
    with rasterio.open(ref_tif) as ref:
        base_tf = ref.transform * Affine.translation(col_off, row_off)
        scaled_tf = base_tf * Affine.scale(factor, factor)
        crs = ref.crs

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=arr.shape[1],
        height=arr.shape[0],
        count=1,
        dtype=arr.dtype,
        crs=crs,
        transform=scaled_tf,
        nodata=nodata,
        compress="deflate",
        tiled=True,
    ) as ds:
        ds.write(arr, 1)


# In[ ]:




