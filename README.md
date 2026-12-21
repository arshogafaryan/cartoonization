# Cartoonization of Images

Course project for *Mathematical Models of Image Processing* (YSU, 2026).
Converts photographs into cartoon-like images with classical image processing:
edge-preserving smoothing, colour quantization and edge detection.

## Contents

| File | Purpose |
|---|---|
| `cartoonize.py` | The methods, plus a command-line tool and a webcam demo |
| `evaluate.py` | Runs every method on test images, computes metrics, writes figures |
| `results/` | Output of `evaluate.py` (images, figures, CSV tables) |
| `report.pdf` | Project report |
| `REPORT.md` | Source of the report (Markdown) |
| `requirements.txt` | Python dependencies |

## Setup

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cartoonize one image

```bash
python cartoonize.py photo.jpg                          # writes cartoon.png
python cartoonize.py photo.jpg -m kmeans_canny -o out.png
```

Methods (`-m`):

| Name | Smoothing | Colours | Outlines |
|---|---|---|---|
| `bilateral_adaptive` (default) | 7 bilateral passes | not quantized | median blur + adaptive threshold |
| `kmeans_canny` | 4 bilateral passes | k-means in Lab, k = 8 | Canny |
| `meanshift_dog` | mean-shift filtering | uniform, 8 levels per channel | difference of Gaussians |
| `stylization` | OpenCV `cv2.stylization` (baseline for comparison) | | |

Images larger than 1024 px on the longer side are downscaled first
(`--max-side` changes the limit).

## Live demo

```bash
python cartoonize.py --webcam
```

Shows the camera frame and its cartoon side by side. Press `m` to switch
method and `q` to quit.

## Reproduce the results in the report

```bash
python evaluate.py
```

Uses three photographs bundled with scikit-image (`astronaut`, `coffee`,
`chelsea`), so nothing has to be downloaded. It takes about 10 seconds on an
Apple M2 and writes to `results/`:

- `<image>_<method>.png`: every output image
- `fig_comparison.png`: all methods on all images
- `fig_pipeline.png`: intermediate stages of the default method
- `fig_edges.png`: the three edge detectors
- `fig_ablation.png`: effect of bilateral iterations and of k
- `metrics.csv`, `ablation.csv`: the numbers behind the tables

To evaluate on your own photos:

```bash
python evaluate.py --images path/to/folder --out my_results
```

All metrics except runtime are deterministic. Runtime depends on the machine.

## Rebuild the report

`report.pdf` is generated from `REPORT.md` with [pandoc](https://pandoc.org)
and [Typst](https://typst.app):

```bash
printf 'margin:\n  x: 2.2cm\n  y: 2.2cm\npapersize: a4\nfontsize: 11pt\n' > pdf.yaml
pandoc REPORT.md -o report.pdf --pdf-engine=typst --metadata-file=pdf.yaml
```

## Sources

- OpenCV (`cv2.bilateralFilter`, `cv2.pyrMeanShiftFiltering`, `cv2.Canny`,
  `cv2.kmeans`, `cv2.adaptiveThreshold`, `cv2.stylization`): https://opencv.org
- scikit-image (test images, SSIM): https://scikit-image.org
- `cv2.stylization` implements Gastal and Oliveira, "Domain Transform for
  Edge-Aware Image and Video Processing", SIGGRAPH 2011. It is used unchanged
  as a baseline.

Full references are in the report.
