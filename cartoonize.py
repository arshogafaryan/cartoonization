#!/usr/bin/env python3
"""Image cartoonization with classical image processing.

A cartoon image has two properties a photo lacks:
  1. flat colour regions (little texture, few distinct colours), and
  2. dark outlines along object boundaries.

Each method below produces (1) with an edge-preserving smoothing step and/or
colour quantization, and (2) with an edge detector, then combines the two.

Usage:
    python cartoonize.py photo.jpg                       # default method
    python cartoonize.py photo.jpg -m kmeans_canny -o out.png
    python cartoonize.py --webcam                        # live demo, q to quit
"""
import argparse
import sys

import cv2
import numpy as np


def smooth_bilateral(img, n_iter=7, d=9, sigma_color=20, sigma_space=7, scale=2):
    """Repeated small bilateral filters on a downsampled image.

    Many cheap passes approximate one large bilateral filter at a fraction of
    the cost, and every pass flattens texture further while the range kernel
    (sigma_color) stops the averaging at strong intensity edges.
    """
    h, w = img.shape[:2]
    small = img
    if scale > 1:
        small = cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    for _ in range(n_iter):
        small = cv2.bilateralFilter(small, d, sigma_color, sigma_space)
    if scale > 1:
        small = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return small


def smooth_meanshift(img, spatial_radius=12, color_radius=28):
    """Mean-shift filtering: every pixel moves to the mode of its local
    colour/space neighbourhood, which yields a piecewise-constant image."""
    return cv2.pyrMeanShiftFiltering(img, spatial_radius, color_radius, maxLevel=1)


def quantize_kmeans(img, k=8, seed=0):
    """Cluster pixel colours in CIE Lab with k-means and paint every pixel
    with its cluster centre. Lab is used because Euclidean distance there is
    closer to perceived colour difference than in BGR."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    samples = lab.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    quant = np.clip(np.rint(centers), 0, 255).astype(np.uint8)[labels.ravel()].reshape(lab.shape)
    return cv2.cvtColor(quant, cv2.COLOR_LAB2BGR)


def quantize_uniform(img, levels=8):
    """Uniform quantization: an intensity transformation (staircase function)
    applied per channel through a lookup table."""
    step = 256 // levels
    lut = (np.arange(256) // step * step + step // 2).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def edges_adaptive(img, blur_ksize=7, block_size=9, c=4):
    """Median blur (removes texture and noise, keeps edges), then adaptive
    thresholding: a pixel becomes a line if it is darker than its local mean
    by more than c. Gives thick, sketch-like lines."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, blur_ksize)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, block_size, c)


def edges_canny(img, low=60, high=150, thickness=2):
    """Canny on a Gaussian-blurred image, dilated to a visible line width.
    Gives thin, clean, connected contours."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.4)
    e = cv2.Canny(gray, low, high)
    if thickness > 1:
        e = cv2.dilate(e, np.ones((thickness, thickness), np.uint8))
    return cv2.bitwise_not(e)


def edges_dog(img, sigma=1.0, k=1.6, tau=0.98, eps=-1.0):
    """Difference of Gaussians (an approximation of the Laplacian of
    Gaussian), thresholded. Lines appear where the DoG response is negative
    enough, i.e. on the dark side of an edge."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma * k)
    dog = g1 - tau * g2
    mask = np.where(dog < eps, 0, 255).astype(np.uint8)
    return cv2.medianBlur(mask, 3)


EDGE_DETECTORS = {"adaptive": edges_adaptive, "canny": edges_canny, "dog": edges_dog}


def apply_edges(color, edge_mask):
    """Draw black outlines on the colour image (mask: 0 = line)."""
    return cv2.bitwise_and(color, color, mask=edge_mask)


def cartoon_bilateral_adaptive(img, n_iter=7, block_size=9, c=4):
    """Classic pipeline: iterated bilateral filter + adaptive-threshold lines."""
    color = smooth_bilateral(img, n_iter=n_iter)
    return apply_edges(color, edges_adaptive(img, block_size=block_size, c=c))


def cartoon_kmeans_canny(img, k=8, n_iter=4):
    """Bilateral smoothing, k-means colour quantization in Lab, Canny lines."""
    color = smooth_bilateral(img, n_iter=n_iter)
    color = quantize_kmeans(color, k=k)
    return apply_edges(color, edges_canny(img))


def cartoon_meanshift_dog(img, levels=8):
    """Mean-shift smoothing, uniform quantization, DoG lines."""
    color = smooth_meanshift(img)
    color = quantize_uniform(color, levels=levels)
    return apply_edges(color, edges_dog(img))


def cartoon_stylization(img):
    """Baseline: OpenCV's built-in stylization (Gastal & Oliveira, 2011,
    domain-transform edge-aware filtering). Used for comparison only."""
    return cv2.stylization(img, sigma_s=60, sigma_r=0.45)


METHODS = {
    "bilateral_adaptive": cartoon_bilateral_adaptive,
    "kmeans_canny": cartoon_kmeans_canny,
    "meanshift_dog": cartoon_meanshift_dog,
    "stylization": cartoon_stylization,
}


def cartoonize(img, method="bilateral_adaptive", **params):
    """Cartoonize a BGR uint8 image with one of METHODS."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    return METHODS[method](img, **params)


def run_webcam(method):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("could not open the webcam")
    names = list(METHODS)
    idx = names.index(method)
    print("keys: q = quit, m = next method")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (640, 480))
        out = cartoonize(frame, names[idx])
        cv2.putText(out, names[idx], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("original | cartoon", np.hstack([frame, out]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            idx = (idx + 1) % len(names)
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Cartoonize an image.")
    ap.add_argument("input", nargs="?", help="input image path")
    ap.add_argument("-o", "--output", default="cartoon.png", help="output image path")
    ap.add_argument("-m", "--method", default="bilateral_adaptive", choices=list(METHODS))
    ap.add_argument("--max-side", type=int, default=1024,
                    help="downscale larger inputs so the longer side is this many pixels")
    ap.add_argument("--webcam", action="store_true", help="live webcam demo")
    args = ap.parse_args()

    if args.webcam:
        run_webcam(args.method)
        return
    if not args.input:
        ap.error("give an input image or --webcam")

    img = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"could not read {args.input}")
    h, w = img.shape[:2]
    if max(h, w) > args.max_side:
        s = args.max_side / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    out = cartoonize(img, args.method)
    cv2.imwrite(args.output, out)
    print(f"{args.method}: wrote {args.output}")


if __name__ == "__main__":
    main()
