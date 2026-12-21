#!/usr/bin/env python3
"""Run every cartoonization method on a set of test images and measure it.

Cartoonization has no ground truth, so the evaluation measures the two
properties that define a cartoon, plus how much of the photo survives:

  colours    number of distinct colours (5 bits per channel) covering 95% of
             the pixels. Lower = stronger colour abstraction.
  flatness   total variation of the output divided by that of the input,
             measured away from the drawn outlines. Lower = flatter regions.
  line_pct   percentage of pixels that belong to a drawn outline.
  ssim       structural similarity between input and output (grayscale).
             Higher = scene structure is better preserved.
  time_ms    median runtime over several runs.

Usage:
    python evaluate.py                    # bundled test images -> results/
    python evaluate.py --images my_dir    # your own photos
"""
import argparse
import csv
import glob
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

import cartoonize as cz


def dominant_colours(img, coverage=0.95):
    """Distinct colours (5 bits/channel) needed to cover `coverage` of pixels."""
    q = (img >> 3).astype(np.int32)
    codes = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
    counts = np.sort(np.bincount(codes.ravel()))[::-1]
    cum = np.cumsum(counts) / codes.size
    return int(np.searchsorted(cum, coverage) + 1)


def line_mask(img, out):
    """Pixels drawn as outlines: near-black in the output but not in the
    input (regions that were already black in the photo are not lines)."""
    return (out.max(axis=2) < 30) & (img.max(axis=2) >= 60)


def total_variation(gray, keep):
    """Mean absolute gradient over the pixels where keep is True."""
    g = gray.astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return float((gx + gy)[keep].mean())


def measure(img, out):
    gi = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    go = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    lines = line_mask(img, out)
    keep = cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    return {
        "colours": dominant_colours(out),
        "flatness": total_variation(go, keep) / total_variation(gi, keep),
        "line_pct": 100.0 * lines.mean(),
        "ssim": structural_similarity(gi, go, data_range=255),
    }


def timed(fn, img, repeats=3):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(img)
        times.append((time.perf_counter() - t0) * 1000)
    return out, float(np.median(times))


def load_images(folder):
    if folder:
        paths = sorted(p for p in glob.glob(os.path.join(folder, "*"))
                       if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        imgs = {os.path.splitext(os.path.basename(p))[0]: cv2.imread(p) for p in paths}
        imgs = {k: v for k, v in imgs.items() if v is not None}
    else:
        from skimage import data
        imgs = {n: cv2.cvtColor(getattr(data, n)(), cv2.COLOR_RGB2BGR)
                for n in ("astronaut", "coffee", "chelsea")}
    out = {}
    for name, im in imgs.items():
        h, w = im.shape[:2]
        if max(h, w) > 768:
            s = 768 / max(h, w)
            im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        out[name] = im
    return out


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def compare_methods(images, outdir):
    rows = []
    n_m = len(cz.METHODS)
    fig, axes = plt.subplots(len(images), n_m + 1,
                             figsize=(3.2 * (n_m + 1), 3.0 * len(images)), squeeze=False)
    for r, (name, img) in enumerate(images.items()):
        orig = measure(img, img)
        rows.append({"image": name, "method": "original", **orig, "time_ms": 0.0})
        axes[r, 0].imshow(rgb(img))
        axes[r, 0].set_title("original" if r == 0 else "")
        for c, (mname, fn) in enumerate(cz.METHODS.items(), start=1):
            out, ms = timed(fn, img)
            cv2.imwrite(os.path.join(outdir, f"{name}_{mname}.png"), out)
            rows.append({"image": name, "method": mname, **measure(img, out), "time_ms": ms})
            axes[r, c].imshow(rgb(out))
            axes[r, c].set_title(mname if r == 0 else "")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_comparison.png"), dpi=130)
    plt.close(fig)
    return rows


def pipeline_stages(img, outdir):
    """Intermediate results of the classic pipeline, for the report."""
    smooth = cz.smooth_bilateral(img)
    edges = cz.edges_adaptive(img)
    final = cz.apply_edges(smooth, edges)
    stages = [("input", rgb(img)), ("bilateral x7", rgb(smooth)),
              ("adaptive-threshold lines", edges), ("combined", rgb(final))]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (title, im) in zip(axes, stages):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_pipeline.png"), dpi=130)
    plt.close(fig)


def edge_detectors(img, outdir):
    fig, axes = plt.subplots(1, len(cz.EDGE_DETECTORS), figsize=(4 * len(cz.EDGE_DETECTORS), 3.8))
    for ax, (name, fn) in zip(axes, cz.EDGE_DETECTORS.items()):
        ax.imshow(fn(img), cmap="gray")
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_edges.png"), dpi=130)
    plt.close(fig)


def ablations(images, outdir):
    """Effect of the two main parameters, averaged over the test images."""
    iters = [0, 1, 2, 3, 5, 7, 10, 14]
    ks = [2, 4, 6, 8, 12, 16, 24, 32]
    rows = []

    def avg(fn):
        ms = [measure(img, fn(img)) for img in images.values()]
        return {k: float(np.mean([m[k] for m in ms])) for k in ("colours", "flatness", "ssim")}

    it_res = []
    for n in iters:
        m = avg(lambda im, n=n: cz.smooth_bilateral(im, n_iter=n))
        it_res.append(m)
        rows.append({"param": "bilateral_iterations", "value": n, **m})
    k_res = []
    for k in ks:
        m = avg(lambda im, k=k: cz.quantize_kmeans(cz.smooth_bilateral(im, n_iter=4), k=k))
        k_res.append(m)
        rows.append({"param": "kmeans_k", "value": k, **m})

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, xs, res, xl in ((axes[0], iters, it_res, "bilateral iterations"),
                            (axes[1], ks, k_res, "k-means clusters k")):
        ax.plot(xs, [r["flatness"] for r in res], "o-", color="tab:blue", label="flatness (TV ratio)")
        ax.plot(xs, [r["ssim"] for r in res], "s-", color="tab:orange", label="SSIM to input")
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_ablation.png"), dpi=130)
    plt.close(fig)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def print_summary(rows):
    methods = ["original"] + list(cz.METHODS)
    print(f"\n{'method':<20}{'colours':>9}{'flatness':>10}{'line %':>8}{'SSIM':>7}{'ms':>8}")
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        mean = lambda k: np.mean([r[k] for r in sel])
        print(f"{m:<20}{mean('colours'):>9.0f}{mean('flatness'):>10.2f}"
              f"{mean('line_pct'):>8.1f}{mean('ssim'):>7.2f}{mean('time_ms'):>8.0f}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate the cartoonization methods.")
    ap.add_argument("--images", help="folder with test photos (default: bundled scikit-image photos)")
    ap.add_argument("--out", default="results", help="output folder")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    images = load_images(args.images)
    if not images:
        raise SystemExit("no images found")
    print("images:", ", ".join(f"{k} {v.shape[1]}x{v.shape[0]}" for k, v in images.items()))

    rows = compare_methods(images, args.out)
    write_csv(os.path.join(args.out, "metrics.csv"), rows)
    print_summary(rows)

    first = next(iter(images.values()))
    pipeline_stages(first, args.out)
    edge_detectors(first, args.out)
    write_csv(os.path.join(args.out, "ablation.csv"), ablations(images, args.out))
    print(f"\nfigures and tables written to {args.out}/")


if __name__ == "__main__":
    main()
