#!/usr/bin/env python
# coding: utf-8

# # 2. Change Detection: Radiometric Normalization, Asymmetry & Isolation Forest
# 
# This notebook documents the self-contained statistical and algorithmic core (`detection.py` and `pipeline.py`) applied to the multilooked GRD amplitude pair `(amp1, amp2)` produced in `data_preprocessing.ipynb`.
# 
# ## 2.1 Spatial Filtering, Asymmetry Formulation & Radiometric Normalization
# 
# ### 1. Mask-Aware Boxcar Filtering (`_nan_uniform` & `compute_filtered_magnitude`)
# In SAR imagery, backscattered electromagnetic energy is proportional to **intensity** $I(r, c) = A(r, c)^2$ rather than linear amplitude $A(r, c)$. To suppress residual multiplicative speckle without allowing `NaN` borders or masked pixels to bleed into valid terrain, `_nan_uniform` evaluates a normalized boxcar filter of kernel size $W = (w_r, w_c)$ over a binary validity indicator $\mathbb{I}_V$:
# 
# $$\bar{X}(r, c) = \frac{\big(\mathbb{I}_V \cdot X\big) * K_W}{\mathbb{I}_V * K_W}$$
# 
# where $K_W$ is a uniform $w_r \times w_c$ boxcar kernel with nearest-border padding (`mode="nearest"`). Applying this operator to squared amplitudes $X = A^2$ in `compute_filtered_magnitude` yields the locally averaged intensity $\bar{I}(r, c)$.
# 
# ### 2. Local Intensity Asymmetry Ratio (`generate_asym`)
# To compare the two dates under multiplicative speckle noise, `generate_asym` computes the local **asymmetry ratio** $\Psi \in [0, 1]$ (Ni et al., *IEEE TGRS*, 2022) on the jointly valid mask $\Omega_{\text{pair}} = \{\text{isfinite}(A_1) \land \text{isfinite}(A_2)\}$. Using local mean intensities $\bar{I}_1$ and $\bar{I}_2$ computed over the exact same neighborhood support, $\Psi$ is defined as the ratio of their **geometric mean** to their **arithmetic mean**:
# 
# $$\Psi(r, c) = \frac{\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\tfrac{1}{2}\big(\bar{I}_1(r, c) + \bar{I}_2(r, c)\big)} = \frac{2\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\bar{I}_1(r, c) + \bar{I}_2(r, c)}$$
# 
# * **Boundary & Zero-Intensity Handling:** By the AM–GM inequality, $\Psi \in [0, 1]$, where $\Psi \to 1$ indicates unchanged terrain ($\bar{I}_1 \approx \bar{I}_2$) and $\Psi \to 0$ indicates strong change ($\bar{I}_2 / \bar{I}_1 \to 0$ or $\infty$). Where $\bar{I}_1 + \bar{I}_2 = 0$ (dark/zero-backscatter targets), $\Psi$ is set to $1.0$ to avoid $0/0$ division, and pixels outside $\Omega_{\text{pair}}$ are assigned `NaN`.
# 
# ### 3. Regional Radiometric Normalization (`normalize_radiometry`)
# Even when two SAR acquisitions share the same orbital geometry, large-scale radiometric offsets arise between $t_1$ and $t_2$ due to sensor calibration drift, atmospheric attenuation, or regional soil-moisture changes (e.g., sea-state / wind roughness variations across the port). Because SAR backscatter variations are multiplicative ($I_2 = G(r, c) \cdot I_1$, where $G$ is a smooth regional gain field), we work in the logarithmic domain where gain becomes additive:
# 
# $$\Delta L(r, c) = \ln\!\left(\frac{I_2(r, c)}{I_1(r, c)}\right) = \ln\!\left(\frac{A_2(r, c)^2}{A_1(r, c)^2}\right) = 2\big(\ln A_2(r, c) - \ln A_1(r, c)\big)$$
# 
# evaluated over the valid positive mask $\Omega = V \cap \{A_1 > 0 \land A_2 > 0\}$.
# 
# To separate slow regional variations from compact local changes (buildings, vehicles, vessels), `_nan_uniform` computes a wide low-pass trend $\widehat{T}(r, c)$ of width $W_{\text{rad}} = \lfloor \text{radiometric\_window} / f \rfloor$ (default $200 / 2 = 100$ multilooked pixels, corresponding to $2\text{ km}$ at Sentinel-1's $10\text{ m}$ pixel spacing), with non-finite entries defaulting to $0$, and removes the estimated intensity gain $e^{\widehat{T}}$ by scaling the amplitude by its square root, $e^{-\widehat{T}/2}$:
# 
# $$A_2^{\text{norm}}(r, c) = A_2(r, c) \cdot \exp\!\left(-\frac{\widehat{T}(r, c)}{2}\right)$$
# 
# * If `window <= 1` (e.g., when `radiometric_window = 0`), normalization is bypassed and `amp2` is returned unchanged.
# * `pipeline.py` records the scene-wide median intensity gain $\text{median}_\Omega\!\big((A_2 / A_2^{\text{norm}})^2\big)$ in `stats["radiometric_median_gain_t2_over_t1"]`.

# In[3]:


from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from sklearn.ensemble import IsolationForest

def _nan_uniform(x: np.ndarray, valid: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    num = ndimage.uniform_filter(np.where(valid, x, 0.0), size, mode="nearest")
    den = ndimage.uniform_filter(valid.astype(np.float64), size, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        # den is a float running-sum; treat ~0 as "no valid support" -> NaN
        return np.where(den > 1e-9, num / den, np.nan)


def compute_filtered_magnitude(amp: np.ndarray, filter_size: tuple[int, int] = (3, 3)) -> np.ndarray:
    """Compute locally averaged intensity I = mean(A^2) over filter_size, ignoring NaNs."""
    a = np.asarray(amp, dtype=np.float64)
    valid = np.isfinite(a)
    intensity = np.where(valid, a * a, 0.0)
    return _nan_uniform(intensity, valid, filter_size)


def generate_asym(
    filter_size: tuple[int, int],
    primary_amp: np.ndarray,
    secondary_amp: np.ndarray,
) -> np.ndarray:
    """Compute local asymmetry ratio: 2 * sqrt(I1 * I2) / (I1 + I2) in [0, 1]."""
    both_valid = np.isfinite(primary_amp) & np.isfinite(secondary_amp)
    i1 = compute_filtered_magnitude(np.where(both_valid, primary_amp, np.nan), filter_size)
    i2 = compute_filtered_magnitude(np.where(both_valid, secondary_amp, np.nan), filter_size)

    with np.errstate(invalid="ignore", divide="ignore"):
        denom = i1 + i2
        asym = np.where(denom > 0, (2.0 * np.sqrt(i1 * i2)) / denom, 1.0)

    asym[~both_valid] = np.nan
    return asym


def normalize_radiometry(amp1: np.ndarray, amp2: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Remove large-scale intensity differences between the two dates.

    The log intensity ratio is low-pass filtered over ``window`` pixels and
    divided out of ``amp2``, so a regional gain change (calibration,
    moisture, incidence) is not reported as change while compact changes
    much smaller than the window survive. Returns the corrected ``amp2``.
    """
    if window <= 1:
        return amp2
    ok = valid & np.isfinite(amp1) & np.isfinite(amp2) & (amp1 > 0) & (amp2 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.where(ok, 2.0 * (np.log(amp2) - np.log(amp1)), 0.0)
    trend = _nan_uniform(lr, ok, window)
    trend = np.where(np.isfinite(trend), trend, 0.0)
    return (amp2 * np.exp(-trend / 2.0)).astype(amp2.dtype)


# ## 2.2 Local Intensity Asymmetry Ratio (`asymmetry`)
# 
# To detect changes robustly under residual multiplicative speckle noise, the detector implements the local **asymmetry ratio** introduced by Ni et al. (*IEEE TGRS*, 2022) via `generate_asym`.
# 
# ### Geometric-to-Arithmetic Mean Ratio
# First, linear amplitudes are converted to intensities ($I_1 = A_1^2$, $I_2 = (A_2^{\text{norm}})^2$) and smoothed with a spatial filter of size `filter_size` (default $3 \times 3$) to obtain local mean intensities $\bar{I}_1$ and $\bar{I}_2$. At each pixel, the asymmetry feature $\Psi \in [0, 1]$ is defined as the ratio of their **geometric mean** to their **arithmetic mean**:
# 
# $$\Psi(r, c) = \frac{\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\tfrac{1}{2}\big(\bar{I}_1(r, c) + \bar{I}_2(r, c)\big)} = \frac{2\sqrt{\bar{I}_1(r, c)\, \bar{I}_2(r, c)}}{\bar{I}_1(r, c) + \bar{I}_2(r, c)}$$
# 
# ### Mathematical Properties
# 1. **Symmetry & Boundedness:** By the AM–GM inequality, $0 \le \Psi(r, c) \le 1$ everywhere, and $\Psi$ treats appearances ($\bar{I}_2 \gg \bar{I}_1$) and disappearances ($\bar{I}_1 \gg \bar{I}_2$) identically.
# 2. **Change Response:**
#    * **Unchanged terrain ($\bar{I}_1 \approx \bar{I}_2$):** $\Psi \to 1$.
#    * **Strong change ($\bar{I}_2 / \bar{I}_1 \to 0$ or $\infty$):** $\Psi \to 0$.
# 3. **Immutability & Mask Propagation:** Inputs are copied to `float64` before calling `generate_asym` so caller arrays are never mutated in place, and any `NaN` in either date propagates cleanly to `NaN` in $\Psi$.

# In[4]:


def asymmetry(amp1: np.ndarray, amp2: np.ndarray, filter_size=(3, 3)) -> np.ndarray:
    """Reference asymmetry term: geometric / arithmetic mean of filtered intensities.

    1 means identical local intensities, values towards 0 mean change.
    NaNs in either input are NaN in the output. Inputs are not modified.
    """
    return generate_asym(
        filter_size=tuple(filter_size),
        primary_amp=np.array(amp1, dtype=np.float64, copy=True),
        secondary_amp=np.array(amp2, dtype=np.float64, copy=True),
    )


# ## 2.3 Anomaly Detection via Lookup-Table Isolation Forest & Classification
# 
# ### 1. Subsampled Isolation Forest & 1-D Lookup Table (`isolation_forest_mask`)
# Rather than tuning a manual threshold on $\Psi$, an **Isolation Forest** isolates anomalous pixels using random axis-aligned splits, where shorter average path lengths $h(x)$ yield anomaly scores close to $1$ (`predict == -1`):
# 
# $$s(x, n) = 2^{-\frac{\mathbb{E}[h(x)]}{c(n)}}$$
# 
# Running `forest.predict()` across tens of millions of pixels would be computationally prohibitive. Because $\Psi(r, c) \in [0, 1]$ is a **one-dimensional scalar** per pixel, the decision function depends solely on that scalar value and can be accelerated to $\mathcal{O}(1)$ per pixel:
# 1. **Subsampled Fitting:** Draw a random subsample of `n_fit` valid pixels (`200,000` by default, without replacement) and fit `IsolationForest(contamination=0.02, n_jobs=-1)`.
# 2. **Lookup Table (LUT) Evaluation:** Evaluate `forest.predict(grid) == -1` once over a uniform grid of $L = 2^{16} = 65\,536$ points spanning $[\Psi_{\min}, \Psi_{\max}]$.
# 3. **Vectorized Quantization:** Map every valid pixel to its nearest LUT index in $\mathcal{O}(N)$ NumPy arithmetic:
# 
# $$\text{idx}(r, c) = \text{clip}\!\left(\left\lfloor \frac{\Psi(r, c) - \Psi_{\min}}{\max(\Psi_{\max} - \Psi_{\min}, 10^{-12})}(L - 1) \right\rceil,\; 0,\; L - 1\right)$$
# 
# ### 2. One-Sided Tail Selection & Morphological Filtering (`remove_small_objects`)
# * **Lower-tail filtering:** Because Isolation Forest flags extremes in *both* tails of a distribution, `detect` intersects the anomaly mask with $\Psi < \text{median}(\Psi_\Omega)$ so only low-asymmetry pixels (true changes) are retained.
# * **Connected-component cleanup:** `remove_small_objects` labels 8-connected components using a $3 \times 3$ structuring element (`ndimage.label`) and discards clusters smaller than `min_size` multilooked pixels (default $3$, corresponding to $3 \times 2^2 = 12$ full-resolution pixels at $10\text{ m}$ spacing).
# 
# ### 3. Directional Change Classification (`signed_change_map`)
# To distinguish new scatterers from removed scatterers without single-pixel speckle jitter, `signed_change_map` computes locally filtered intensities $\tilde{I}_1, \tilde{I}_2$ via `compute_filtered_magnitude` over `filter_size` (restricted to the jointly valid pixels, so invalid/`NaN` pixels are excluded from the average rather than counted as zero backscatter) and assigns:
# 
# $$M(r, c) = \begin{cases}
# +1 \; (\texttt{APPEARANCE}) & \text{if } (r, c) \in \text{change} \;\land\; \tilde{I}_2(r, c) > \tilde{I}_1(r, c) \\
# -1 \; (\texttt{DISAPPEARANCE}) & \text{if } (r, c) \in \text{change} \;\land\; \tilde{I}_2(r, c) \le \tilde{I}_1(r, c) \\
# \phantom{+}0 \; (\texttt{NO\_CHANGE}) & \text{otherwise}
# \end{cases}$$

# In[5]:


def isolation_forest_mask(
    feature: np.ndarray,
    valid: np.ndarray,
    contamination: float = 0.02,
    n_fit: int = 200_000,
    lut_size: int = 1 << 16,
    random_state: int = 0,
) -> tuple[np.ndarray, float]:
    """Flag anomalous pixels of a 1-D feature map with an Isolation Forest.

    The forest is fitted on ``n_fit`` random valid pixels. Since the input is
    a single scalar per pixel, the forest's decision is a function of that
    scalar only: it is evaluated once on ``lut_size`` points spanning the
    data range and looked up for every pixel.

    Returns the boolean anomaly mask and the fraction of valid pixels flagged.
    """
    values = feature[valid]
    if values.size == 0:
        return np.zeros(feature.shape, bool), 0.0
    rng = np.random.default_rng(random_state)
    sample = values if values.size <= n_fit else rng.choice(values, n_fit, replace=False)

    forest = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)
    forest.fit(sample.reshape(-1, 1))

    lo, hi = float(values.min()), float(values.max())
    grid = np.linspace(lo, hi, lut_size)
    is_anomaly = forest.predict(grid.reshape(-1, 1)) == -1

    idx = np.clip(np.rint((feature - lo) / max(hi - lo, 1e-12) * (lut_size - 1)), 0, lut_size - 1)
    idx = np.where(valid, idx, 0).astype(np.int64)
    mask = is_anomaly[idx] & valid
    return mask, float(mask.sum() / valid.sum())


def remove_small_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop 8-connected components of mask smaller than min_size pixels."""
    if min_size <= 1:
        return mask
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def signed_change_map(
    amp1: np.ndarray,
    amp2: np.ndarray,
    change: np.ndarray,
    filter_size=(3, 3),
) -> np.ndarray:
    """Turn a change mask into the reference -1 / 0 / +1 map.

    +1: backscatter increased (appearance), -1: decreased (disappearance),
    using the filtered intensities of both dates.
    """
    a1 = np.asarray(amp1, dtype=np.float64)
    a2 = np.asarray(amp2, dtype=np.float64)
    both = np.isfinite(a1) & np.isfinite(a2)   # same support as generate_asym
    a1 = np.where(both, a1, np.nan)
    a2 = np.where(both, a2, np.nan)
    i1 = compute_filtered_magnitude(a1, tuple(filter_size))
    i2 = compute_filtered_magnitude(a2, tuple(filter_size))
    out = np.zeros(change.shape, np.int8)
    out[change & (i2 > i1)] = 1
    out[change & (i2 <= i1)] = -1
    return out


# ## 2.4 End-to-End Pipeline Orchestration & Cluster Extraction (`pipeline.py`)
# 
# Because standalone GRD products contain only backscatter amplitude (`coherence = None`), `pipeline.py` operates in **amplitude-only mode** (`NODATA = -128`, `DISAPPEARANCE = -1`, `NO_CHANGE = 0`, `APPEARANCE = 1`) without coherence-based sea masking or `COHERENCE_LOSS`.
# 
# ### Pipeline Execution Sequence (`detect`)
# 1. **Valid Overlap Mask:** Defines the analysis mask $\Omega = \{ \text{isfinite}(A_1) \land \text{isfinite}(A_2) \}$ and raises a `ValueError` if the overlap is empty.
# 2. **Radiometric Normalization & Asymmetry:** Normalizes `amp2` to `amp1` over window $\lfloor W_{\text{rad}} / f \rfloor$, computes $\Psi(r, c)$, and refines $\Omega \leftarrow \Omega \cap \{\text{isfinite}(\Psi)\}$.
# 3. **Anomaly Detection & Map Assembly:** Runs `isolation_forest_mask`, keeps the lower tail ($\Psi < \text{median}(\Psi_\Omega)$), removes objects smaller than `min_size`, initializes `change_map` with `NODATA = -128` outside $\Omega$ and `NO_CHANGE = 0` inside $\Omega$, and writes `+1 / -1` labels via `signed_change_map`.
# 4. **Summary Metrics:** Records pixel counts and fractions (`class_pixels`, `class_fraction_of_analysed`) along with the raw Isolation Forest flagged fraction (`if_flagged_fraction_amplitude`).
# 
# ### Connected Cluster Extraction & Full-Resolution Bounding Boxes (`top_clusters`)
# `top_clusters` extracts the $n = 20$ largest 8-connected change components (`change_map` $\notin \{0, -128\}$) sorted by multilooked pixel count $N_{\text{ml}}$. For each cluster:
# * **Full-resolution area:** $N_{\text{full}} = N_{\text{ml}} \cdot f^2$.
# * **Dominant class & class mix:** Tallies pixel counts per class (`appearance` vs. `disappearance`) inside the component's slice.
# * **Full-resolution bounding box:** Scales multilooked slice bounds $[r_{\text{start}}, r_{\text{stop}}) \times [c_{\text{start}}, c_{\text{stop}})$ back to the original GRD pixel grid by multiplying by $f$, enabling `cluster_zooms` to crop full-resolution previews directly from disk:
# 
# $$\text{row}_0 = f \cdot r_{\text{start}}, \quad \text{row}_1 = f \cdot r_{\text{stop}}, \quad \text{col}_0 = f \cdot c_{\text{start}}, \quad \text{col}_1 = f \cdot c_{\text{stop}}$$

# In[6]:


NODATA = -128
DISAPPEARANCE = -1
NO_CHANGE = 0
APPEARANCE = 1

CLASS_NAMES = {
    DISAPPEARANCE: "disappearance",
    NO_CHANGE: "no_change",
    APPEARANCE: "appearance",
}


@dataclass
class Params:
    filter_size: tuple[int, int] = (3, 3)
    contamination: float = 0.015
    min_size: int = 3               # multilooked pixels (3 px @ 10-20 m = ~30-60 m vessel/structure)
    radiometric_window: int = 200   # full-res pixels (2 km at 10 m/px); 0 disables normalisation
    n_fit: int = 200_000
    random_state: int = 0


@dataclass
class Result:
    change_map: np.ndarray
    asym: np.ndarray
    analysis_mask: np.ndarray
    stats: dict = field(default_factory=dict)


def detect(scene, params: Params = Params()) -> Result:
    p = params
    area = np.isfinite(scene.amp1) & np.isfinite(scene.amp2)

    stats: dict = {
        "params": asdict(p),
        "multilook_factor": scene.factor,
        "full_shape": scene.full_shape,
        "saturated_fraction_full_res": scene.saturated_fraction,
    }
    if not area.any():
        raise ValueError("nothing to analyse: valid overlap between GRD scenes is empty")

    # Relative radiometric normalisation of date 2 to date 1
    amp1 = scene.amp1
    amp2 = normalize_radiometry(scene.amp1, scene.amp2, area, p.radiometric_window // scene.factor)
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.nanmedian((scene.amp2 / amp2)[area]) ** 2
    stats["radiometric_median_gain_t2_over_t1"] = float(gain)

    asym = asymmetry(amp1, amp2, p.filter_size)
    area &= np.isfinite(asym)
    stats["analysed_pixels"] = int(area.sum())

    # Amplitude change: asymmetry + Isolation Forest (low asymmetry tail only)
    amp_mask, amp_frac = isolation_forest_mask(asym, area, p.contamination, p.n_fit, random_state=p.random_state)
    amp_mask &= asym < np.median(asym[area])
    amp_mask = remove_small_objects(amp_mask, p.min_size)

    change_map = np.full(asym.shape, NODATA, np.int8)
    change_map[area] = NO_CHANGE
    signed = signed_change_map(amp1, amp2, amp_mask, p.filter_size)
    change_map[amp_mask] = signed[amp_mask]

    stats["if_flagged_fraction_amplitude"] = amp_frac
    counts = {CLASS_NAMES[k]: int((change_map == k).sum()) for k in CLASS_NAMES}
    stats["class_pixels"] = counts
    stats["class_fraction_of_analysed"] = {k: v / max(stats["analysed_pixels"], 1) for k, v in counts.items()}
    stats["clusters"] = top_clusters(change_map, scene.factor)
    return Result(change_map=change_map, asym=asym, analysis_mask=area, stats=stats)


def top_clusters(change_map: np.ndarray, factor: int, n: int = 20) -> list[dict]:
    """Largest connected change areas, with bounding boxes on the full-resolution grid."""
    changed = (change_map != NO_CHANGE) & (change_map != NODATA)
    labels, nlab = ndimage.label(changed, structure=np.ones((3, 3), bool))
    if nlab == 0:
        return []
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    order = np.argsort(sizes)[::-1][:n]
    slices = ndimage.find_objects(labels)
    out = []
    for lab in order:
        if sizes[lab] == 0:
            continue
        sl = slices[lab - 1]
        vals = change_map[sl][labels[sl] == lab]
        cls, cnt = np.unique(vals, return_counts=True)
        out.append({
            "id": int(lab),
            "pixels_multilooked": int(sizes[lab]),
            "pixels_full_res": int(sizes[lab]) * factor * factor,
            "dominant_class": CLASS_NAMES[int(cls[np.argmax(cnt)])],
            "class_mix": {CLASS_NAMES[int(c)]: int(k) for c, k in zip(cls, cnt)},
            "bbox_full_res": {
                "row0": sl[0].start * factor,
                "row1": sl[0].stop * factor,
                "col0": sl[1].start * factor,
                "col1": sl[1].stop * factor,
            },
        })
    return out

