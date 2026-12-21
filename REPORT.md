---
title: "Cartoonization of Images with Classical Image Processing"
author: "Arshaluys Gafaryan, Mathematical Models of Image Processing, YSU, 2026"
geometry: margin=2.2cm
fontsize: 11pt
colorlinks: true
---

# 1. Problem

The task is to convert a photograph into an image that looks like a cartoon.
A cartoon differs from a photograph in two measurable ways:

1. **Flat colour regions.** Texture and gradual shading are replaced by areas
   of nearly constant colour, and the image uses few distinct colours.
2. **Dark outlines.** Object boundaries are marked with lines.

The transformation therefore needs a smoothing step that removes texture but
keeps boundaries sharp, optionally a reduction of the colour palette, and an
edge detector whose output is drawn on top. An ordinary low-pass filter does
not work for the first step, because it blurs the boundaries together with the
texture. This project implements three such pipelines from the methods covered
in the course (intensity transformations, spatial filtering, colour spaces),
compares them with an existing implementation, and measures the result.

# 2. Method

All methods follow the same structure: *colour image* AND *edge mask*.

## 2.1 Edge-preserving smoothing

**Bilateral filter** [1]. The output at pixel $p$ is a weighted mean of its
neighbours $q$, where the weight is a product of a spatial Gaussian and a range
Gaussian:

$$ I'(p) = \frac{1}{W_p} \sum_{q \in N(p)} G_{\sigma_s}(\lVert p-q \rVert)\; G_{\sigma_r}(\lvert I(p)-I(q) \rvert)\; I(q) $$

A neighbour on the other side of an edge has a very different intensity, so
its range weight is close to zero and it does not contribute. Inside a region
the filter behaves like a Gaussian blur. One large bilateral filter is slow, so
the image is downsampled by 2 and a small filter ($d = 9$, $\sigma_r = 20$,
$\sigma_s = 7$) is applied several times, then the result is upsampled.

**Mean-shift filtering** [2]. Each pixel is treated as a point in the joint
space-colour domain and moved iteratively to the local density maximum. Pixels
that converge to the same mode receive the same colour, which gives a
piecewise-constant image.

## 2.2 Colour quantization

**k-means in CIE Lab.** Pixel colours are clustered into $k$ groups and every
pixel is replaced by its cluster centre. Lab is used instead of RGB because
Euclidean distance in Lab is closer to perceived colour difference.

**Uniform quantization.** Each channel is mapped through a staircase intensity
transformation with 8 levels, implemented as a lookup table. It is much
cheaper than k-means but ignores the colour distribution of the image.

## 2.3 Outlines

- **Adaptive threshold.** The grayscale image is median filtered (7×7) and
  each pixel is compared with the mean of its 9×9 neighbourhood. Pixels darker
  than the local mean by more than a constant become lines.
- **Canny** [3]. Gaussian smoothing, gradient magnitude, non-maximum
  suppression and hysteresis thresholding. The one-pixel result is dilated to
  a visible width.
- **Difference of Gaussians (DoG).** $D = G_\sigma * I - \tau\, G_{k\sigma} * I$
  with $k = 1.6$ approximates the Laplacian of Gaussian. Pixels where $D$ is
  below a threshold become lines. This is the edge detector used in the
  real-time video abstraction pipeline of Winnemöller et al. [4].

## 2.4 Compared methods

| Method | Smoothing | Colours | Outlines |
|---|---|---|---|
| `bilateral_adaptive` | bilateral ×7 | not quantized | adaptive threshold |
| `kmeans_canny` | bilateral ×4 | k-means, $k = 8$ | Canny |
| `meanshift_dog` | mean shift | uniform, 8 levels | DoG |
| `stylization` (baseline) | `cv2.stylization` [5] | unchanged | none drawn |

![Stages of `bilateral_adaptive`: input, smoothed image, line mask, result.](results/fig_pipeline.png){ width=100% }

# 3. Evaluation

Cartoonization has no ground truth, so the evaluation measures the two
properties from Section 1 and how much of the scene survives:

- **Colours:** number of distinct colours (5 bits per channel) needed to cover
  95% of the pixels. Lower means stronger colour abstraction.
- **Flatness:** mean absolute Sobel gradient of the output divided by that of
  the input, measured away from the drawn lines. Lower means flatter regions.
- **Line %:** share of pixels that are near-black in the output but were not
  in the input.
- **SSIM** [6] between input and output in grayscale. Higher means the scene
  structure is better preserved.
- **Runtime:** median of three runs.

The test set is three photographs bundled with scikit-image [7]: a portrait
(`astronaut`, 512×512), a still life with a textured background (`coffee`,
600×400) and a close-up with fine fur texture (`chelsea`, 451×300). The whole
evaluation is reproduced with `python evaluate.py`.

# 4. Results

The table gives the mean over the three images. Runtime was measured on an Apple M2.

| Method | Colours | Flatness | Line % | SSIM | Runtime, ms |
|---|---:|---:|---:|---:|---:|
| original | 758 | 1.00 | 0.0 | 1.00 | |
| `bilateral_adaptive` | 337 | 0.42 | 12.3 | 0.59 | 11 |
| `kmeans_canny` | 8 | 0.32 | 8.1 | 0.52 | 87 |
| `meanshift_dog` | 27 | 0.55 | 6.9 | 0.65 | 371 |
| `stylization` (baseline) | 410 | 0.83 | 8.3 | 0.45 | 65 |

![All methods on the three test images.](results/fig_comparison.png){ width=100% }

**Colour abstraction.** `kmeans_canny` is the only method that produces a real
cartoon palette: 8 colours instead of 758, and the flattest regions (0.32).
`bilateral_adaptive` smooths texture but keeps gradual shading, so it still
uses 337 colours. The OpenCV baseline barely flattens the image (0.83) and
reads as a watercolour painting, not a cartoon. It draws no outlines, so
its 8.3% line pixels are not lines: the line measure counts every pixel that
becomes near-black, and the baseline darkens shadows and dark details.

**Outlines.** The adaptive threshold draws the most lines (12.3%) and reacts
to texture: wood grain in `coffee` and fur in `chelsea` become scattered black
specks. Canny gives thin, connected contours and ignores most texture, but it
misses low-contrast boundaries such as most of the shuttle model in
`astronaut`. DoG lies between the two.

**Structure preservation.** `meanshift_dog` keeps the most structure (SSIM
0.65) but its uniform quantization produces false contours: the smooth
background of `astronaut` and `chelsea` breaks into pastel patches. This is the
false-contouring effect of too few intensity levels in smooth areas. k-means
avoids most of it because it places colour levels where the pixels are.

**Speed.** `bilateral_adaptive` is by far the fastest method (11 ms per image,
about 90 frames per second), which makes it the natural choice for live video.
`kmeans_canny` and the baseline reach roughly 11 and 15 frames per second, and
mean shift is about 33 times slower than `bilateral_adaptive`.

![Effect of the two main parameters, averaged over the test images.](results/fig_ablation.png){ width=85% }

**Parameters.** Flatness improves quickly over the first five bilateral
iterations (0.72 to 0.53) and by only 0.04 over the next nine, so 5 to 7
iterations are enough. The value at 0 iterations is not 1.0 because the
image is still downsampled by 2 and upsampled again, which already blurs it.
For k-means, SSIM rises with $k$ while flatness
saturates at about $k = 12$. Values of $k$ between 6 and 12 give a cartoon
look, and at $k = 2$ objects merge into the background.

# 5. Discussion and limitations

- No method is best on every image. `kmeans_canny` gives the most cartoon-like
  result on images with large uniform objects, and `bilateral_adaptive` is the
  practical choice when speed matters.
- All parameters are fixed. Canny thresholds and the adaptive-threshold
  constant should depend on image contrast and resolution.
- Textured regions are the main failure case, because texture produces false
  outlines. Detecting edges on the smoothed image instead of the input would
  reduce this.
- The metrics describe cartoon properties but not visual quality. A user study
  would be needed to rank the methods by preference.
- Learning-based methods such as CartoonGAN [8] learn the style of a specific
  artist from data and handle faces better, at the cost of training data and a
  GPU. They were not evaluated here.

# 6. Code and sources

The project is written in Python with OpenCV, NumPy, scikit-image and
Matplotlib. The filters, k-means, Canny and SSIM are library functions. The
pipelines, parameters, metrics and experiments are in `cartoonize.py` and
`evaluate.py`. `cv2.stylization` is an existing implementation of [5] and is
used without changes.

# References

1. C. Tomasi, R. Manduchi. Bilateral filtering for gray and color images. ICCV, 1998.
2. D. Comaniciu, P. Meer. Mean shift: a robust approach toward feature space analysis. IEEE TPAMI 24(5), 2002.
3. J. Canny. A computational approach to edge detection. IEEE TPAMI 8(6), 1986.
4. H. Winnemöller, S. Olsen, B. Gooch. Real-time video abstraction. ACM SIGGRAPH, 2006.
5. E. Gastal, M. Oliveira. Domain transform for edge-aware image and video processing. ACM SIGGRAPH, 2011.
6. Z. Wang, A. Bovik, H. Sheikh, E. Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE TIP 13(4), 2004.
7. S. van der Walt et al. scikit-image: image processing in Python. PeerJ 2:e453, 2014.
8. Y. Chen, Y.-K. Lai, Y.-J. Liu. CartoonGAN: generative adversarial networks for photo cartoonization. CVPR, 2018.
9. R. Gonzalez, R. Woods. Digital Image Processing, 4th ed. Pearson, 2018.
10. G. Bradski. The OpenCV library. Dr. Dobb's Journal of Software Tools, 2000.
