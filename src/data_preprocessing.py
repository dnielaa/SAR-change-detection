#!/usr/bin/env python
# coding: utf-8

# # Data downloading and preprocessing
# 
# ## Product specification and radiometric representation
# 
# In this notebook, we download and preprocess the SAR data used for change detection. The dataset consists of two **Sentinel-1 Interferometric Wide Swath Ground Range Detected High-Resolution (`IW GRD-HD`)** scenes distributed by NASA's Alaska Satellite Facility (ASF) over a seaport area (Port of Valencia), acquired 6 days apart under identical orbital geometry:
# * **Date 1 ($t_1$):** `2026-10-17` — Sentinel-1D (`S1D_IW_GRDH_1SDV_20261017T060118_20261017T060143_005051_0098CF_2B1E`)
# * **Date 2 ($t_2$):** `2026-10-23` — Sentinel-1C (`S1C_IW_GRDH_1SDV_20261023T060104_20261023T060129_010008_013F7A_8220`)
# 
# Unlike steep volcanic relief—where ellipsoid-projected GRD products suffer from terrain parallax (*foreshortening*)—a seaport sits flat at sea level and contains strong metallic reflectors (vessels, gantry cranes, shipping containers) that yield crisp, real-world structural and maritime changes.
# 
# Unlike Single Look Complex (SLC) products, `IW GRD-HD` products have already been detected, multi-looked during ground-segment processing to a $10\text{ m} \times 10\text{ m}$ pixel spacing, and projected onto an Earth ellipsoid model. Consequently:
# 1. **No interferometric phase:** Only backscatter amplitude $A \ge 0$ is preserved (`coherence = None`).
# 2. **Polarization selection (`VV`):** Dual-polarization `1SDV` archives contain both `VV` and `VH` GeoTIFFs inside `.SAFE/measurement/`. Co-polarized `VV` is extracted by default because it maximizes contrast between dark calm water and metallic ship hulls or port infrastructure.
# 3. **Quantization & Sentinel Values:** Pixel values are stored as unsigned 16-bit integers ($A \in \{0, 1, \dots, 65535\}$), where:
#    * $A = 0$ encodes **NoData** (outside the swath footprint).
#    * $A = A_{\max}$ ($65535$ for `uint16`) indicates **sensor saturation** caused by strong corner reflectors.
# 
# ### ASF Archive Download & Polarization Extraction (`download_products`)
# Because the `.iso.xml` links point to metadata descriptors, `PRODUCTS` targets the corresponding `.zip` data packages under `/GRD_HD/` on ASF Datapool. `download_products` authenticates via `EARTHDATA_TOKEN` (preserving the Bearer header across OAuth `302` redirects via `_EarthdataRedirectHandler`, or reusing manually downloaded `.zip` archives placed in `data/raw/`), streams missing files into atomic `.part` buffers ($16\text{ MB}$ chunks), and extracts the selected polarization GeoTIFF (`*-vv-*.tiff`) into `amplitude_t1.tif` and `amplitude_t2.tif`.

# In[1]:


"""NASA ASF Sentinel-1 IW GRD-HD products for the seaport pair (2026-10-17 / 2026-10-23)."""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

PRODUCTS: dict[str, str] = {
    "amplitude_t1.tif": (
        "https://datapool.asf.alaska.edu/GRD_HD/SD/"
        "S1D_IW_GRDH_1SDV_20261017T060118_20261017T060143_005051_0098CF_2B1E.zip"
    ),
    "amplitude_t2.tif": (
        "https://datapool.asf.alaska.edu/GRD_HD/SC/"
        "S1C_IW_GRDH_1SDV_20261023T060104_20261023T060129_010008_013F7A_8220.zip"
    ),
}


class _EarthdataRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve Earthdata Bearer authorization header across 302 OAuth redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and "Authorization" in req.headers:
            new_req.add_unredirected_header("Authorization", req.headers["Authorization"])
        return new_req


def _asf_opener() -> urllib.request.OpenerDirector:
    """Create an HTTP opener supporting NASA Earthdata Bearer token authentication."""
    token = os.environ.get("EARTHDATA_TOKEN", "").strip()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(),
        _EarthdataRedirectHandler(),
    )
    if token:
        opener.addheaders = [("Authorization", f"Bearer {token}")]
    return opener


def download_products(
    dest: str | Path,
    products: dict[str, str] = PRODUCTS,
    polarization: str = "vv",
) -> dict[str, Path]:
    """Download Sentinel-1 GRD-HD ZIP archives into ``dest`` and extract the chosen polarization GeoTIFF."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    opener = _asf_opener()
    pol = polarization.lower()
    out: dict[str, Path] = {}

    for tif_name, url in products.items():
        tif_path = dest / tif_name
        if tif_path.exists() and tif_path.stat().st_size > 0:
            print(f"[skip] {tif_name} ({tif_path.stat().st_size / 1e9:.2f} GB already extracted)")
            out[tif_name] = tif_path
            continue

        zip_path = dest / Path(url).name
        if not zip_path.exists():
            print(f"[get ] {zip_path.name} <- {url}")
            tmp = zip_path.with_suffix(".zip.part")
            try:
                with opener.open(url) as r, open(tmp, "wb") as f:
                    if "text/html" in r.headers.get("Content-Type", ""):
                        raise RuntimeError(
                            "NASA Earthdata authentication required. Set EARTHDATA_TOKEN or place "
                            "the downloaded .zip archives inside data/raw/."
                        )
                    shutil.copyfileobj(r, f, length=16 << 20)
                tmp.replace(zip_path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise

        print(f"[unzip] Extracting {pol.upper()} band from {zip_path.name} -> {tif_name}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            matches = [
                m for m in zf.namelist()
                if "/measurement/" in m and f"-{pol}-" in Path(m).name.lower() and m.lower().endswith(".tiff")
            ]
            if not matches:
                raise FileNotFoundError(f"No {pol.upper()} GeoTIFF found inside {zip_path.name}")
            tmp_tif = tif_path.with_suffix(".tif.part")
            with zf.open(matches[0]) as src_f, open(tmp_tif, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=16 << 20)
            tmp_tif.replace(tif_path)

        out[tif_name] = tif_path
    return out


# ## 1.2 GCP-Based Geometric Coregistration (`Thin Plate Spline`) & Geographic Cropping
# 
# Unlike affine-georeferenced GeoTIFFs—which carry an explicit affine geotransform $T_1$ in their header—**Sentinel-1 `IW GRD` rasters store georeferencing as a grid of 210 Ground Control Points (GCPs)** (`ds.gcps`), leaving `ds.crs = None` and `ds.transform = Affine.identity()`. Furthermore, $t_1$ and $t_2$ are independent acquisitions whose raw sensor pixel grids do not share identical dimensions $(H, W)$ or sub-pixel origin offsets.
# 
# Instead of duplicating multi-gigabyte reprojected GeoTIFFs on disk, `_grid_spec` computes a common geocoded target grid $(\text{CRS}_{\text{dst}}, T_{\text{dst}}, W_{\text{dst}}, H_{\text{dst}})$ from `amplitude_t1.tif`'s GCPs via `calculate_default_transform`, and `_read_warped_window` warps any requested `Window` from **both** `amplitude_t1.tif` and `amplitude_t2.tif` directly onto that shared target grid using `rasterio.warp.reproject` with **Thin Plate Spline (`METHOD="TPS"`)** interpolation over each image's GCPs.
# 
# ### Coordinate Mapping & Bilinear Resampling
# For any target pixel centre $(c+\tfrac12, r+\tfrac12)$ in the geocoded window transform $T_{\text{win}}$, the Thin Plate Spline model $G_k^{-1}$ maps its geographic coordinates into the raw sensor pixel space $(c', r')$:
# 
# $$\begin{pmatrix} c' \\ r' \end{pmatrix} = G_k^{-1}\!\left( T_{\text{win}} \begin{pmatrix} c+\frac12 \\ r+\frac12 \\ 1 \end{pmatrix} \\right), \qquad k \in \{1, 2\}$$
# 
# Since $(c', r')$ is generally non-integer, $A_k^{\text{aligned}}$ is evaluated by bilinear interpolation of the four nearest pixel centres, with $\Delta r = (r'-\tfrac12) - \lfloor r'-\tfrac12 \rfloor$ and $\Delta c = (c'-\tfrac12) - \lfloor c'-\tfrac12 \rfloor$. `src_nodata=0` ensures NoData pixels are excluded from the interpolation kernel.
# 
# ### Geographic Bounding-Box Conversion, Preview Reading & `Scene` Container
# * **`Scene` dataclass:** Bundles the preprocessed 2D arrays (`amp1`, `amp2`), `coherence=None`, the multilook `factor`, the full geocoded `full_shape`, and `saturated_fraction`.
# * **`bbox_to_window`:** Converts geographic coordinates `(lon_min, lat_min, lon_max, lat_max)` in `EPSG:4326` into a full-resolution pixel `Window` on the geocoded grid (`transform_bounds` + `from_bounds`), allowing automatic cropping of a specific seaport without manually computing pixel offsets.
# * **`read_aligned_pair_preview`:** Reads a sub-window `(a1, a2)` of both aligned rasters resampled on the fly to `out_shape` so its longest side equals `max_side` ($s = \max(1, \max(W_{\text{win}}, H_{\text{win}}) / \text{max\_side})$), enabling fast cluster zoom plots without loading full scenes into RAM.

# In[8]:


@dataclass
class Scene:
    amp1: np.ndarray               # multilooked amplitude t1 (NaN = no data)
    amp2: np.ndarray               # multilooked amplitude t2 aligned to t1
    coherence: np.ndarray | None   # always None for GRD products
    factor: int
    full_shape: tuple[int, int]    # (H, W) of the FULL geocoded t1 grid, even if a window was read
    saturated_fraction: float


def _grid_spec(ds: rasterio.DatasetReader):
    """Return (dst_crs, dst_transform, dst_width, dst_height, gcps_or_none)."""
    if ds.gcps[0]:
        gcps, gcp_crs = ds.gcps
        dst_crs = gcp_crs or "EPSG:4326"
        dst_transform, dst_width, dst_height = calculate_default_transform(
            dst_crs, dst_crs, ds.width, ds.height, gcps=gcps
        )
        return dst_crs, dst_transform, dst_width, dst_height, gcps
    return ds.crs, ds.transform, ds.width, ds.height, None


def _read_warped_window(
    ds: rasterio.DatasetReader,
    dst_crs,
    dst_transform: Affine,
    win: Window,
    out_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Warp a window from a GCP- or affine-georeferenced dataset onto the target geocoded grid."""
    win_tf = rasterio.windows.transform(win, dst_transform)
    h, w = out_shape if out_shape is not None else (int(win.height), int(win.width))
    if out_shape is not None:
        win_tf = win_tf * Affine.scale(win.width / w, win.height / h)

    dst = np.zeros((h, w), dtype=np.float32)
    gcps, gcp_crs = ds.gcps
    if gcps:
        reproject(
            source=rasterio.band(ds, 1),
            destination=dst,
            gcps=gcps,
            src_crs=gcp_crs or dst_crs,
            dst_transform=win_tf,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=0,
            dst_nodata=0,
            warp_extras={"METHOD": "TPS"},
        )
    else:
        reproject(
            source=rasterio.band(ds, 1),
            destination=dst,
            src_transform=ds.transform,
            src_crs=ds.crs,
            dst_transform=win_tf,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            src_nodata=0,
            dst_nodata=0,
        )
    return dst


def bbox_to_window(
    data_dir: str | Path,
    bbox: tuple[float, float, float, float],
    bbox_crs: str = "EPSG:4326",
) -> Window:
    """Convert geographic (lon_min, lat_min, lon_max, lat_max) to a full-res pixel Window."""
    with rasterio.open(Path(data_dir) / "amplitude_t1.tif") as d1:
        dst_crs, dst_transform, dst_width, dst_height, _ = _grid_spec(d1)
        left, bottom, right, top = transform_bounds(bbox_crs, dst_crs, *bbox)
        win = from_bounds(left, bottom, right, top, dst_transform).round_offsets().round_lengths()
        return win.intersection(Window(0, 0, dst_width, dst_height))


def read_aligned_pair_preview(
    data_dir: str | Path,
    max_side: int = 900,
    window: Window | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimated read of aligned (amp1, amp2) for cluster zooms (never upsampled)."""
    data_dir = Path(data_dir)
    with rasterio.open(data_dir / "amplitude_t1.tif") as d1, rasterio.open(data_dir / "amplitude_t2.tif") as d2:
        dst_crs, dst_transform, dst_width, dst_height, _ = _grid_spec(d1)
        win = window or Window(0, 0, dst_width, dst_height)
        scale = max(1.0, max(win.width, win.height) / max_side)
        out_shape = (max(1, round(win.height / scale)), max(1, round(win.width / scale)))
        a1 = _read_warped_window(d1, dst_crs, dst_transform, win, out_shape=out_shape)
        a2 = _read_warped_window(d2, dst_crs, dst_transform, win, out_shape=out_shape)
        return a1, a2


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
# * **Full-resolution bypass (`factor == 1`):** Recommended when cropping a seaport at Sentinel-1's native $10\text{ m}$ pixel spacing; skips block reshaping, casts directly to `float32`, and sets invalid pixels to `NaN`.
# * **Trailing edge truncation:** Dimensions are cropped to exact multiples of $f$ ($\lfloor H/f \rfloor f \times \lfloor W/f \rfloor f$) so incomplete border blocks are discarded cleanly.
# * **Variance reduction:** Averaging $N=f^2$ pixels reduces speckle variance by up to $N$ (e.g. $4\times$ for $f=2$). The real gain is lower because `GRD-HD` pixels ($10\text{ m}$ spacing vs. $\sim 20\text{ m}$ resolution) are oversampled and therefore correlated.
# * **Edge blocks:** Blocks with fewer than `min_valid_fraction` (default $0.5$) valid pixels are set to `NaN`.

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
# Full-resolution Sentinel-1 `IW GRD-HD` scenes contain $\sim 400\text{ megapixels}$ ($\approx 26\,000 \times 16\,600\text{ px}$). Loading both geocoded rasters simultaneously in `float32` would require several gigabytes of RAM before any filtering begins.
# 
# ### Strip Alignment Constraint (`_strips`) & Streaming (`load_scene`)
# `_strips` partitions the target window height $H$ into horizontal strips of height $\Delta r_{\text{strip}}$ (default `2048` rows). Both the strip step and the usable height are snapped to exact multiples of the multilook factor $f$ (default `2` for Sentinel-1):
# 
# $$\text{step} = \max\!\left(f,\; \left\lfloor \frac{\text{rows}}{f} \right\rfloor f \right), \qquad H_{\text{usable}} = \left\lfloor \frac{H}{f} \right\rfloor f$$
# 
# Inside `load_scene`, an optional geographic `bbox` is first resolved via `bbox_to_window` if `window` is not explicitly provided. Each strip is then warped sequentially onto the shared geocoded grid via `_read_warped_window`:
# 1. **Validity & Saturation Accounting:** Builds the joint valid mask (`a1 > 0`, `a2 > 0`, and finite) and counts saturated pixels where either acquisition hits the sensor ceiling (`np.iinfo(dtype).max` for integer rasters), yielding `saturated_fraction = n_sat / max(n_valid, 1)`.
# 2. **Multilooking & Assembly:** Applies `multilook` to both strips and vertically concatenates all processed chunks via `np.vstack`.
# 
# ### Georeferenced GeoTIFF Export (`write_raster`)
# When exporting multilooked maps (`change_map.tif`, `asymmetry.tif`), `write_raster` retrieves the geocoded $\text{CRS}$ and affine transform $T_{\text{orig}}$ from `_grid_spec` and updates $T_{\text{orig}}$ by composing a window offset translation $(c_0, r_0)$ with a pixel-size scaling factor $f$:
# 
# $$T_{\text{out}} = T_{\text{orig}} \cdot \begin{pmatrix} 1 & 0 & c_0 \\ 0 & 1 & r_0 \\ 0 & 0 & 1 \end{pmatrix} \cdot \begin{pmatrix} f & 0 & 0 \\ 0 & f & 0 \\ 0 & 0 & 1 \end{pmatrix}$$
# 
# The output raster is written with `nodata` metadata, lossless **`deflate` compression**, and internal **`tiled=True`** storage for fast spatial querying in GIS software (e.g., QGIS).

# In[10]:


def _strips(height: int, factor: int, rows: int = 2048):
    step = max(factor, (rows // factor) * factor)
    usable = (height // factor) * factor
    for r0 in range(0, usable, step):
        yield r0, min(step, usable - r0)


def load_scene(
    data_dir: str | Path,
    factor: int = 2,
    strip_rows: int = 2048,
    window: Window | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> Scene:
    """Read both Sentinel-1 GRD amplitudes strip by strip, coregistering via GCPs."""
    if bbox is not None and window is None:
        window = bbox_to_window(data_dir, bbox)

    data_dir = Path(data_dir)
    with rasterio.open(data_dir / "amplitude_t1.tif") as d1, rasterio.open(data_dir / "amplitude_t2.tif") as d2:
        dst_crs, dst_transform, dst_width, dst_height, _ = _grid_spec(d1)
        full_shape = (dst_height, dst_width)
        win = window or Window(0, 0, dst_width, dst_height)
        h, w = int(win.height), int(win.width)
        a1_parts, a2_parts = [], []
        n_valid = n_sat = 0

        is_int = np.issubdtype(np.dtype(d1.dtypes[0]), np.integer)
        sat_val = np.iinfo(d1.dtypes[0]).max if is_int else None

        for r0, nr in _strips(h, factor, strip_rows):
            sw = Window(win.col_off, win.row_off + r0, w, nr)
            a1 = _read_warped_window(d1, dst_crs, dst_transform, sw)
            a2 = _read_warped_window(d2, dst_crs, dst_transform, sw)
            valid = (a1 > 0) & (a2 > 0) & np.isfinite(a1) & np.isfinite(a2)
            n_valid += int(valid.sum())
            if sat_val is not None:
                n_sat += int((valid & ((a1 >= sat_val) | (a2 >= sat_val))).sum())
            a1_parts.append(multilook(a1, factor, valid))
            a2_parts.append(multilook(a2, factor, valid))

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
    """Write a georeferenced GeoTIFF preserving the geocoded CRS and scaled transform."""
    with rasterio.open(ref_tif) as ref:
        crs, orig_tf, _, _, _ = _grid_spec(ref)
        base_tf = orig_tf * Affine.translation(col_off, row_off)
        scaled_tf = base_tf * Affine.scale(factor, factor)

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




