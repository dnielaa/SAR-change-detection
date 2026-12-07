# SAR Change Detection Pipeline

End-to-end geospatial and statistical pipeline for detecting surface and maritime changes in multi-temporal **Synthetic Aperture Radar (SAR) Ground Range Detected (`GRD`)** imagery.

Designed with a **pedagogical, step-by-step architecture**, the repository pairs self-contained, production-ready Python modules (`src/`) with fully documented Jupyter Notebooks (`notebooks/`) where every preprocessing, signal-processing, and machine-learning stage is derived mathematically and explained in detail to foster hands-on learning.

---

## Real-World Applications

1. **Maritime Traffic & Port Infrastructure Monitoring (Port of Valencia Case Study):**
   Because metallic ship hulls, gantry cranes, and shipping containers act as strong corner reflectors against calm sea water in C-band `VV` polarization, this pipeline detects vessel arrivals, departures, and cargo movements regardless of cloud cover or daylight.
2. **Natural Disaster Impact Assessment:**
   The same amplitude-asymmetry and radiometric normalization framework can be applied to pre- and post-event SAR acquisitions to map **flood inundation extents** (specular water reflection causing sharp backscatter drops), **landslides**, **volcanic activity**, and **structural damage** following earthquakes or severe storms.

---

## Case Study: Vessel & Cargo Activity at the Port of Valencia

To demonstrate the pipeline on flat coastal infrastructure free of steep topographic parallax (*foreshortening*), we analyze a 6-day pair over the **Port of Valencia, Spain** (`POLYGON((-0.3207 39.4233, -0.2917 39.4233, -0.2917 39.4641, -0.3207 39.4641, -0.3207 39.4233))`) at native $10\text{ m/px}$ resolution (`--multilook 1`):

* **Data Source:** **Copernicus Sentinel-1 Interferometric Wide Swath (`IW GRD-HD`, C-band, `VV` polarization)** obtained via **NASA's Alaska Satellite Facility (ASF) Datapool** (`datapool.asf.alaska.edu`).
* **Acquisition Pair (identical descending orbit at 06:01 UTC):**
  * **Pre-event ($t_1$):** `2026-10-17` — Sentinel-1D (`S1D_IW_GRDH_1SDV_20261017T060118_20261017T060143_005051_0098CF_2B1E`)
  * **Post-event ($t_2$):** `2026-10-23` — Sentinel-1C (`S1C_IW_GRDH_1SDV_20261023T060104_20261023T060129_010008_013F7A_8220`)

### Visual Results (`outputs/valencia_port/`)

> **Overview Composite & Change Map (`overview.png`):**  
> Top: False-color RGB composite ($R = t_1$, $G = B = t_2$), where **cyan** highlights newly arrived vessels/containers and **red** indicates departed vessels. Bottom: Discrete classification map overlaying **Appearances (`+1`, blue)** and **Disappearances (`-1`, orange)** onto the geometric mean amplitude.

![Port of Valencia Overview](outputs/valencia_port/overview.png)

> **Statistical Diagnostics (`diagnostics.png`):**  
> Left: Distribution of the local asymmetry ratio $\Psi \in [0, 1]$ tightly peaked near $\Psi \approx 1.0$ after regional radiometric normalization, with anomalous changes isolated in the lower tail. Right: Classified change map after morphological speckle filtering.

![Port of Valencia Diagnostics](outputs/valencia_port/diagnostics.png)

> **Top Detected Vessel & Terminal Clusters (`top_changes.png`):**  
> Full-resolution ($10\text{ m/px}$) zooms around the largest connected change clusters along the berths and container terminals.

![Port of Valencia Top Changes](outputs/valencia_port/top_changes.png)

---

## Repository Architecture

Both the pedagogical notebooks (`notebooks/`) and the modular Python package (`src/`) are included and ready to run:

```text
SAR-change-detection/
├── data/
│   └── raw/                          # Local Sentinel-1 .zip archives & extracted VV GeoTIFFs (git-ignored)
├── notebooks/
│   ├── 01_data_preprocessing.ipynb   # Theory & math: ASF ingestion, TPS GCP coregistration, multilooking
│   └── 02_change_detection.ipynb     # Theory & math: Radiometric normalization, asymmetry, Isolation Forest
├── outputs/
│   └── valencia_port/                # Georeferenced GeoTIFFs, stats.json, and PNG figures
├── src/
│   ├── __init__.py                   # Package exports
│   ├── data_preprocessing.py         # Data download, GCP Thin Plate Spline warping, intensity multilooking
│   └── change_detection.py           # Log-ratio normalization, Ni et al. asymmetry, LUT Isolation Forest
├── main.py                           # CLI entry point orchestrating the end-to-end pipeline
├── requirements.txt
└── README.md