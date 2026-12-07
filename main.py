"""End-to-end SAR change detection pipeline for Sentinel-1 GRD-HD pairs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.windows import Window

# Import functions implemented in 01_data_preprocessing.ipynb and 02_change_detection.ipynb
from src.data_preprocessing import (
    bbox_to_window,
    download_products,
    load_scene,
    read_aligned_pair_preview,
    write_raster,
)
from src.change_detection import (
    APPEARANCE,
    DISAPPEARANCE,
    NODATA,
    Params,
    detect,
)

CLASS_COLORS = {
    APPEARANCE: "#257de0",
    DISAPPEARANCE: "#f47230",
}
CLASS_LABELS = {
    APPEARANCE: "Appearance (backscatter ↑)",
    DISAPPEARANCE: "Disappearance (backscatter ↓)",
}
TEXT = "#191919"
TEXT2 = "#666666"


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------


def _stretch(x: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    v = x[np.isfinite(x) & (x > 0)]
    if v.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    a, b = np.percentile(v, [lo, hi])
    return np.clip((np.nan_to_num(x, nan=a) - a) / max(b - a, 1e-9), 0, 1)


def _decimate(x: np.ndarray, max_side: int) -> np.ndarray:
    step = max(1, int(np.ceil(max(x.shape) / max_side)))
    return x[::step, ::step]


def _max_decimate(mask_map: np.ndarray, max_side: int) -> np.ndarray:
    step = max(1, int(np.ceil(max(mask_map.shape) / max_side)))
    h, w = (mask_map.shape[0] // step) * step, (mask_map.shape[1] // step) * step
    blocks = mask_map[:h, :w].reshape(h // step, step, w // step, step)
    out = np.zeros((h // step, w // step), np.int8)
    for cls in (DISAPPEARANCE, APPEARANCE):
        out[(blocks == cls).any(axis=(1, 3))] = cls
    return out


def _overlay(gray: np.ndarray, cmap: np.ndarray) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=2) * 0.85
    for cls, color in CLASS_COLORS.items():
        rgb[cmap == cls] = matplotlib.colors.to_rgb(color)
    return rgb


def _legend(ax) -> None:
    handles = [Patch(facecolor=CLASS_COLORS[c], label=CLASS_LABELS[c]) for c in (APPEARANCE, DISAPPEARANCE)]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, labelcolor=TEXT)


def plot_diagnostics(result, out: Path, show: bool = False) -> None:
    """Plot asymmetry ratio distribution and discrete change map."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)

    valid_asym = result.asym[result.analysis_mask]
    axes[0].hist(valid_asym, bins=120, color="#4a6fa5", alpha=0.85, density=True)
    axes[0].axvline(np.median(valid_asym), color=TEXT, linestyle="--", label="Median asymmetry")
    axes[0].set_title("Asymmetry Ratio Distribution ($\\Psi$)", color=TEXT)
    axes[0].set_xlabel("$\\Psi$ (1 = unchanged, 0 = strong change)")
    axes[0].legend()

    disp = np.where(result.change_map == NODATA, 0, result.change_map)
    cmap = ListedColormap(["#f47230", "#e8e8e8", "#257de0"])  # -1: orange, 0: light gray, +1: blue
    axes[1].imshow(disp, cmap=cmap, vmin=-1, vmax=1)
    axes[1].set_title("Change Map (-1: Disappearance, 0: No Change, +1: Appearance)", color=TEXT)
    axes[1].axis("off")

    fig.savefig(out, dpi=120)
    if show:
        plt.show()
    plt.close(fig)


def plot_overview(scene, result, out: Path, max_side: int = 2400) -> None:
    """Save full-scene or cropped false-color RGB composite and change overlay."""
    a1 = _decimate(scene.amp1, max_side)
    a2 = _decimate(scene.amp2, max_side)
    cca = np.dstack([_stretch(a1), _stretch(a2), _stretch(a2)])
    gray = _stretch(np.sqrt(np.nan_to_num(a1) * np.nan_to_num(a2)))
    cmap = _max_decimate(result.change_map, max(gray.shape))
    cmap = cmap[: gray.shape[0], : gray.shape[1]]
    gray = gray[: cmap.shape[0], : cmap.shape[1]]

    fig, axes = plt.subplots(2, 1, figsize=(16, 11.2), constrained_layout=True)
    axes[0].imshow(cca)
    axes[0].set_title(
        "Sentinel-1 RGB composite (R = 2026-10-17 S1D, G/B = 2026-10-23 S1C): red = decrease, cyan = increase",
        color=TEXT,
        loc="left",
    )
    axes[1].imshow(_overlay(gray, cmap))
    axes[1].set_title("Change map (asymmetry + Isolation Forest)", color=TEXT, loc="left")
    _legend(axes[1])
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_cluster_zooms(
    data_dir: Path,
    result,
    out: Path,
    n: int = 6,
    pad: int = 100,
    max_side: int = 900,
    offset: tuple[int, int] = (0, 0),
) -> None:
    """Save high-resolution crops around the top-n largest detected change clusters."""
    clusters = result.stats.get("clusters", [])[:n]
    if not clusters:
        return
    factor = result.stats["multilook_factor"]
    fig, axes = plt.subplots(len(clusters), 3, figsize=(15, 4.6 * len(clusters)), constrained_layout=True, squeeze=False)
    row_off, col_off = offset
    max_h = result.change_map.shape[0] * factor
    max_w = result.change_map.shape[1] * factor

    for row, c in zip(axes, clusters):
        b = c["bbox_full_res"]
        r0, r1 = max(0, b["row0"] - pad), min(max_h, b["row1"] + pad)
        c0, c1 = max(0, b["col0"] - pad), min(max_w, b["col1"] + pad)
        win = Window(col_off + c0, row_off + r0, c1 - c0, r1 - r0)

        a1_sub, a2_sub = read_aligned_pair_preview(data_dir, max_side, win)
        s1, s2 = _stretch(a1_sub.astype(np.float32)), _stretch(a2_sub.astype(np.float32))
        cca = np.dstack([s1, s2, s2])
        gray = _stretch(np.sqrt(a1_sub.astype(np.float32) * a2_sub.astype(np.float32)))

        sr0, sr1 = r0 // factor, max(r0 // factor + 1, r1 // factor)
        sc0, sc1 = c0 // factor, max(c0 // factor + 1, c1 // factor)
        sub = result.change_map[sr0:sr1, sc0:sc1]
        ri = np.linspace(0, sub.shape[0] - 1, gray.shape[0]).astype(int)
        ci = np.linspace(0, sub.shape[1] - 1, gray.shape[1]).astype(int)

        row[0].imshow(s1, cmap="gray")
        row[0].set_title(f"#{c['id']} Sentinel-1 t1 (2026-10-17)", color=TEXT, loc="left", fontsize=9)
        row[1].imshow(cca)
        row[1].set_title(
            f"RGB Composite (rows {row_off + r0}-{row_off + r1}, cols {col_off + c0}-{col_off + c1})",
            color=TEXT,
            loc="left",
            fontsize=9,
        )
        row[2].imshow(_overlay(gray, sub[np.ix_(ri, ci)]))
        row[2].set_title(f"{c['dominant_class']} · {c['pixels_full_res']:,} px (full res)", color=TEXT2, loc="left", fontsize=9)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])

    _legend(axes[0, 2])
    fig.savefig(out, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main execution pipeline
# ---------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="End-to-end SAR change detection on Sentinel-1 GRD-HD pairs")
    ap.add_argument("--data", default="data/raw", help="directory for raw Sentinel-1 ZIP/GeoTIFF files")
    ap.add_argument("--out", default="outputs", help="directory for output GeoTIFFs, JSON, and figures")
    ap.add_argument("--polarization", default="vv", choices=["vv", "vh"], help="radar polarization band to extract")
    ap.add_argument("--skip-download", action="store_true", help="skip ASF download if files are already local")
    ap.add_argument("--multilook", type=int, default=2, help="multilooking block factor (1 = 10 m native)")
    ap.add_argument("--filter-size", type=int, nargs=2, default=(3, 3), metavar=("ROWS", "COLS"))
    ap.add_argument("--contamination", type=float, default=0.015)
    ap.add_argument("--min-size", type=int, default=3, help="minimum change cluster size in multilooked pixels")
    ap.add_argument("--radiometric-window", type=int, default=200, help="window in full-res pixels (0 disables)")
    ap.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("COL", "ROW", "WIDTH", "HEIGHT"),
        help="optional full-resolution pixel sub-window for fast testing",
    )
    ap.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
        help="optional geographic bounding box (EPSG:4326) to crop the seaport automatically",
    )
    ap.add_argument("--show", action="store_true", help="display diagnostic matplotlib window interactively")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.show:
        matplotlib.use("Agg")

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data acquisition & VV band extraction (01_data_preprocessing.ipynb - Cell 1)
    if not args.skip_download:
        t0 = time.time()
        download_products(data_dir, polarization=args.polarization)
        print(f"[1/4] Products verified/extracted in {time.time() - t0:.1f}s")

    # 2. Optional geographic bbox or pixel window, GCP coregistration & multilooking (Cells 2-4)
    if args.bbox is not None:
        win = bbox_to_window(data_dir, tuple(args.bbox))
        print(f"[info] Geographic bbox {args.bbox} -> pixel window {win}")
    elif args.window is not None:
        win = Window(*args.window)
    else:
        win = None

    col0, row0 = (int(win.col_off), int(win.row_off)) if win is not None else (0, 0)

    t0 = time.time()
    scene = load_scene(data_dir, factor=args.multilook, window=win)
    print(f"[2/4] Loaded & multilooked {scene.amp1.shape} (factor={args.multilook}) in {time.time() - t0:.1f}s")

    # 3. Radiometric normalization, asymmetry & Isolation Forest (02_change_detection.ipynb - Cells 1-4)
    params = Params(
        filter_size=tuple(args.filter_size),
        contamination=args.contamination,
        min_size=args.min_size,
        radiometric_window=args.radiometric_window,
    )
    t0 = time.time()
    result = detect(scene, params)
    result.stats["window_full_res"] = [col0, row0, int(win.width), int(win.height)] if win is not None else None
    result.stats["bbox_epsg4326"] = args.bbox
    print(f"[3/4] Change detection completed in {time.time() - t0:.1f}s")

    # 4. Export georeferenced rasters, stats, and figures
    t0 = time.time()
    ref_tif = data_dir / "amplitude_t1.tif"
    write_raster(out_dir / "change_map.tif", result.change_map, scene.factor, ref_tif, col0, row0, nodata=NODATA)
    write_raster(out_dir / "asymmetry.tif", result.asym.astype(np.float32), scene.factor, ref_tif, col0, row0)
    (out_dir / "stats.json").write_text(json.dumps(result.stats, indent=2, default=float))

    plot_diagnostics(result, out_dir / "diagnostics.png", show=args.show)
    plot_overview(scene, result, out_dir / "overview.png")
    plot_cluster_zooms(data_dir, result, out_dir / "top_changes.png", offset=(row0, col0))
    print(f"[4/4] Rasters, stats, and figures saved to '{out_dir}' in {time.time() - t0:.1f}s")

    summary = {
        k: result.stats[k]
        for k in ("analysed_pixels", "radiometric_median_gain_t2_over_t1", "class_pixels", "class_fraction_of_analysed")
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()