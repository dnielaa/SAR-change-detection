# SAR Change Detection on ICEYE GRD Imagery

An end-to-end, memory-bounded Synthetic Aperture Radar (SAR) change detection pipeline designed for high-resolution **ICEYE Ground Range Detected (GRD)** amplitude pairs. Demonstrated on a 24-hour repeat-pass X-band acquisition pair over **Tenerife, Canary Islands** (`2026-02-11` and `2026-02-12`), the project combines geospatial coregistration, intensity multilooking, regional radiometric normalization, local intensity asymmetry (Ni et al., *IEEE TGRS*, 2022), and a Lookup-Table (LUT) accelerated Isolation Forest to process ~675-megapixel scenes in seconds.

## Table of Contents

1. [Project Purpose & Scope](#1-project-purpose--scope)
2. [Dataset Specification (Tenerife Pair)](#2-dataset-specification-tenerife-pair)
3. [Change Detection Pipeline Stages](#3-change-detection-pipeline-stages)
   * [Stage 1: Data Acquisition & Integrity Verification](#stage-1-data-acquisition--integrity-verification)
   * [Stage 2: On-the-Fly Geometric Coregistration & Strip Streaming](#stage-2-on-the-fly-geometric-coregistration--strip-streaming)
   * [Stage 3: Speckle Reduction via Intensity Multilooking](#stage-3-speckle-reduction-via-intensity-multilooking)
   * [Stage 4: Regional Radiometric Normalization](#stage-4-regional-radiometric-normalization)
   * [Stage 5: Local Intensity Asymmetry Ratio](#stage-5-local-intensity-asymmetry-ratio)
   * [Stage 6: Anomaly Detection (LUT Isolation Forest) & Classification](#stage-6-anomaly-detection-lut-isolation-forest--classification)
   * [Stage 7: Cluster Extraction & Visualization](#stage-7-cluster-extraction--visualization)
4. [Findings on the Tenerife SAR Dataset](#4-findings-on-the-tenerife-sar-dataset)
5. [Repository Architecture & Usage](#5-repository-architecture--usage)

## 1. Project Purpose & Scope

Unlike optical sensors, SAR satellites actively illuminate the Earth with microwave pulses, enabling all-weather, day-and-night monitoring. However, detecting surface changes in standalone GRD products introduces three fundamental challenges:

1. **Multiplicative Speckle Noise:** Coherent radar backscatter exhibits granular interference ($I = R \cdot n$), making simple image differencing ($I_2 - I_1$) unreliable in bright terrain.
2. **Absence of Interferometric Phase:** Unlike Single Look Complex (SLC) products, GRD products retain only detected backscatter amplitude ($A \ge 0$), precluding coherence-based water masking or coherent change detection.
3. **Massive Data Volume:** Full-resolution ICEYE StripMap scenes contain $\sim 675\text{ megapixels}$ ($\sim 1.5\text{ GB}$ per pair), requiring out-of-core strip processing and sub-linear anomaly scoring.

This repository provides both interactive documentation and a production CLI pipeline out of the box:

* **`notebooks/`**: Pedagogical Jupyter notebooks (`01_data_preprocessing.ipynb` and `02_change_detection.ipynb`) deriving every equation alongside the implementation.
* **`src/`**: Clean, importable Python library modules (`data_preprocessing.py` and `change_detection.py`) included directly in the repository.
* **`main.py`**: A root-level CLI pipeline capable of downloading, coregistering, analyzing, and exporting georeferenced change maps in a single command.

## 2. Dataset Specification (Tenerife Pair)

The pipeline uses two open-data X-band StripMap (`SM`) GRD scenes acquired 24 hours apart over Tenerife:

| Role | Acquisition Timestamp (UTC) | Scene ID | Product File | Quantization & Sentinel Values |
| :--- | :--- | :--- | :--- | :--- |
| **Primary ($t_1$)** | `2026-02-11T02:12:59Z` | `8798324` | `amplitude_t1.tif` | `uint16` ($0 = \text{NoData}$, $65535 = \text{Saturation}$) |
| **Secondary ($t_2$)** | `2026-02-12T02:13:02Z` | `8807573` | `amplitude_t2.tif` | `uint16` ($0 = \text{NoData}$, $65535 = \text{Saturation}$) |

Because GRD products are detected, multi-looked during ground-segment processing, and projected onto a smooth Earth ellipsoid (without DEM terrain correction), only linear backscatter amplitude $A \ge 0$ is available (`coherence = None`).

## 3. Change Detection Pipeline Stages

### Stage 1: Data Acquisition & Integrity Verification

* **Notebook:** `notebooks/01_data_preprocessing.ipynb` (Section 1.1) | **Module:** `src/data_preprocessing.py` (`download_products`)
* **Mechanism:** Queries remote byte sizes via HTTP `HEAD` requests (`Content-Length`), streams missing GeoTIFFs in $16\text{ MB}$ chunks into temporary `.part` files, and atomically renames them upon verified completion so interrupted downloads never corrupt the local cache.

### Stage 2: On-the-Fly Geometric Coregistration & Strip Streaming

* **Notebook:** `notebooks/01_data_preprocessing.ipynb` (Sections 1.2 & 1.4) | **Module:** `src/data_preprocessing.py` (`_open_aligned_pair`, `_strips`, `load_scene`)
* **Mechanism:** Independent GRD acquisitions differ slightly in pixel dimensions and sub-pixel origin offsets. Rather than writing multi-gigabyte reprojected copies to disk, `amplitude_t2.tif` is wrapped in a GDAL **`WarpedVRT`** matching the exact Coordinate Reference System ($\text{CRS}_1$), affine geotransform ($T_1$), and dimensions $(W_1, H_1)$ of `amplitude_t1.tif` via bilinear resampling (`src_nodata=0`):

$$\begin{pmatrix} c' \\ r' \\ 1 \end{pmatrix} = T_2^{-1} \, T_1 \begin{pmatrix} c + \tfrac{1}{2} \\ r + \tfrac{1}{2} \\ 1 \end{pmatrix}$$

* **Memory Bounding:** The scene height $H$ is streamed in horizontal strips snapped to exact multiples of the multilook factor $f$ ($\text{step} = \lfloor \text{rows} / f \rfloor f$), keeping peak RAM usage low while preventing block fragmentation across strip boundaries.

### Stage 3: Speckle Reduction via Intensity Multilooking

* **Notebook:** `notebooks/01_data_preprocessing.ipynb` (Section 1.3) | **Module:** `src/data_preprocessing.py` (`multilook`)
* **Mathematical Formulation:** Electromagnetic backscattered power is proportional to **intensity** $I = A^2$ rather than linear amplitude $A$ (averaging linear amplitudes directly introduces a negative radiometric bias by Jensen's inequality). Over each valid $f \times f$ block $B_{i,j}$ (default $f = 4$, reducing speckle variance by up to $16\times$):

$$A_{\text{ml}}(i, j) = \sqrt{\frac{\sum_{(u,v) \in B_{i,j}} \mathbb{I}_V(u, v)\, A(u, v)^2}{\sum_{(u,v) \in B_{i,j}} \mathbb{I}_V(u, v)}}$$

Blocks with fewer than `min_valid_fraction` ($50\%$) valid pixels are masked as `NaN`.

### Stage 4: Regional Radiometric Normalization

* **Notebook:** `notebooks/02_change_detection.ipynb` (Section 2.1) | **Module:** `src/change_detection.py` (`normalize_radiometry`, `_nan_uniform`)
* **Mathematical Formulation:** Sensor calibration drift, atmospheric attenuation, and regional soil-moisture or ocean-roughness changes introduce large-scale multiplicative intensity offsets ($I_2 = G(r, c) \cdot I_1$) between dates. Transforming to the logarithmic domain converts multiplicative gain into an additive offset:

$$\Delta L(r, c) = \ln\!\left(\frac{I_2(r, c)}{I_1(r, c)}\right) = 2\big(\ln A_2(r, c) - \ln A_1(r, c)\big)$$

A mask-aware boxcar low-pass filter (`_nan_uniform`) of width $W_{\text{rad}} = \lfloor 600 / f \rfloor = 150$ multilooked pixels estimates the smooth regional gain trend $\widehat{T}(r, c)$ and removes it from $A_2$:

$$A_2^{\text{norm}}(r, c) = A_2(r, c) \cdot \exp\!\left(-\frac{\widehat{T}(r, c)}{2}\right)$$

Regional variations much wider than $W_{\text{rad}}$ are suppressed, while compact local changes (buildings, vehicles, vessels) remain intact.

### Stage 5: Local Intensity Asymmetry Ratio

* **Notebook:** `notebooks/02_change_detection.ipynb` (Section 2.2) | **Module:** `src/change_detection.py` (`compute_filtered_magnitude`, `generate_asym`, `asymmetry`)
* **Mathematical Formulation:** Following Ni et al. (*IEEE TGRS*, 2022), local mean intensities $\bar{I}_1$ and $\bar{I}_2$ are computed over a $3 \times 3$ boxcar window on the jointly valid mask $\Omega_{\text{pair}}$. The **asymmetry ratio** $\Psi \in [0, 1]$ is defined as the ratio of their geometric mean to their arithmetic mean:

$$\Psi(r, c) = \frac{\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\tfrac{1}{2}\big(\bar{I}_1(r, c) + \bar{I}_2(r, c)\big)} = \frac{2\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\bar{I}_1(r, c) + \bar{I}_2(r, c)}$$

* **Unchanged terrain ($\bar{I}_1 \approx \bar{I}_2$):** $\Psi \to 1$.
* **Strong change ($\bar{I}_2 / \bar{I}_1 \to 0$ or $\infty$):** $\Psi \to 0$ symmetrically for both appearances and disappearances.

### Stage 6: Anomaly Detection (LUT Isolation Forest) & Classification

* **Notebook:** `notebooks/02_change_detection.ipynb` (Sections 2.3 & 2.4) | **Module:** `src/change_detection.py` (`isolation_forest_mask`, `remove_small_objects`, `signed_change_map`, `detect`)
* **1-D Lookup-Table Acceleration:** Because $\Psi(r, c)$ is a scalar per pixel, `isolation_forest_mask` fits an `IsolationForest` (`contamination=0.02`) on a random subsample of `200,000` valid pixels, evaluates `predict() == -1` once across a uniform grid of $L = 2^{16} = 65\,536$ values spanning $[\Psi_{\min}, \Psi_{\max}]$, and maps every pixel in the scene via vectorized $\mathcal{O}(1)$ index lookup.
* **Filtering & Directional Labeling:**
  1. Intersects anomalies with the lower tail $\Psi < \text{median}(\Psi_\Omega)$ so only low-asymmetry pixels are kept.
  2. Discards 8-connected components smaller than `min_size = 6` multilooked pixels ($96$ full-resolution pixels) to eliminate residual speckle spikes.
  3. Compares locally filtered intensities $\tilde{I}_1, \tilde{I}_2$ to classify each change pixel into:
     * **`+1` (`APPEARANCE`):** $\tilde{I}_2 > \tilde{I}_1$ (new scatterer / increased backscatter).
     * **`-1` (`DISAPPEARANCE`):** $\tilde{I}_2 \le \tilde{I}_1$ (removed scatterer / decreased backscatter).
     * **`0` (`NO_CHANGE`):** Unchanged terrain (`-128` outside valid overlap).

### Stage 7: Cluster Extraction & Visualization

* **Modules:** `src/change_detection.py` (`top_clusters`), `src/data_preprocessing.py` (`write_raster`), `main.py`
* **Outputs:**
  * `change_map.tif` & `asymmetry.tif`: Deflate-compressed, tiled GeoTIFFs with scaled affine transforms ($T_{\text{out}} = T_{\text{orig}} \cdot \text{Translate}(c_0, r_0) \cdot \text{Scale}(f, f)$) ready for GIS software.
  * `stats.json`: Global metrics and bounding boxes (scaled back to full-resolution coordinates) for the 20 largest connected change clusters.
  * `diagnostics.png`, `overview.png`, & `top_changes.png`: Asymmetry histogram, false-color RGB composite ($R = t_1$, $G = B = t_2$), scene-wide change overlay, and full-resolution crop zooms around top clusters.

## 4. Findings on the Tenerife SAR Dataset

Running the pipeline across the Tenerife pair (`2026-02-11` vs. `2026-02-12`) reveals three distinct physical behaviors:

1. **Global Radiometric Offset Successfully Removed:**
   The scene-wide median intensity ratio (`radiometric_median_gain_t2_over_t1`) is $\approx 0.31$ (a $\sim -5.1\text{ dB}$ shift between acquisitions). Regional normalization centers the asymmetry distribution sharply at $\Psi \approx 1.000$, preventing calibration or atmospheric shifts from flooding the change map.

2. **Ocean Wave Suppression:**
   Although the false-color RGB composite shows broad red and cyan patterns across the surrounding Atlantic Ocean due to changing sea state and wind between dates, these variations occur over spatial scales wider than `radiometric_window = 600` pixels and are largely absorbed before anomaly scoring.

3. **Real Anthropogenic Changes vs. Topographic Parallax (Foreshortening):**
   * **Genuine Urban/Industrial Changes (e.g., Cluster `#10561`):** Over flat urban and industrial zones, the detector isolates compact, rectangular appearance/disappearance clusters corresponding to real 24-hour operational changes (containers, heavy vehicles, or temporary structures).
   * **Terrain Parallax along Volcanic Ridges (e.g., Clusters `#7246`, `#13812`, `#1054`):** Because GRD products are projected onto a smooth ellipsoid rather than a Digital Elevation Model (DEM), slight orbital/incidence-angle differences between passes cause sub-pixel to multi-pixel **foreshortening shifts** along Tenerife's steep volcanic ridges and *barrancos*. These appear as paired parallel blue/orange fringes along mountain crests. *(For operational mountainous monitoring, applying Range-Doppler Terrain Correction with a DEM such as Copernicus GLO-30 or masking slopes $> 15^\circ$ eliminates these geometric false positives.)*

## 5. Repository Architecture & Usage

### Directory Layout

```text
SAR-change-detection/
├── data/
│   └── raw/                        # Downloaded ICEYE GRD GeoTIFFs (git-ignored)
├── notebooks/
│   ├── 01_data_preprocessing.ipynb # Mathematical derivations & walkthrough for Stages 1–3
│   └── 02_change_detection.ipynb   # Mathematical derivations & walkthrough for Stages 4–7
├── outputs/                        # Generated GeoTIFFs, stats.json, and PNG figures
├── src/
│   ├── __init__.py                 # Package public exports
│   ├── data_preprocessing.py       # Preprocessing & geospatial I/O module
│   └── change_detection.py         # Radiometric normalization, asymmetry & IF detector
├── main.py                         # End-to-end CLI execution and visualization script
└── README.md
```

### Installation

```bash
pip install numpy scipy scikit-learn rasterio matplotlib
```

### Running the Pipeline (`main.py`)

Run all commands from the project root directory (`SAR-change-detection/`):

* **Quick inland test window (runs in ~3 seconds once data is downloaded):**
  ```bash
  python main.py --window 15000 10000 4000 4000 --out outputs/test
  ```

* **Full Tenerife scene (downloads data automatically if not present):**
  ```bash
  python main.py --out outputs/full
  ```

* **Full Tenerife scene (reusing already downloaded GeoTIFFs):**
  ```bash
  python main.py --skip-download --out outputs/full
  ```

* **Customizing detection parameters:**
  ```bash
  python main.py --skip-download --multilook 4 --filter-size 3 3 --contamination 0.02 --min-size 6 --radiometric-window 600 --out outputs/full
  ```