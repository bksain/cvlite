# cvlite vs OpenCV 4.14.0 — speed (x86-64)

**Machine**: Intel(R) Xeon(R) Processor @ 2.10 GHz (cloud VM), 4 logical CPUs, AVX2 + AVX-512, Linux x86-64.
**Default threads**: OpenCV `getNumThreads()` = 4 (pthreads backend); cvlite = 4 (CPU affinity; `CVLITE_NUM_THREADS`).
**OpenCV 4.14.0 reference**: GCC 13.3.0 `-O3`, baseline SSE3, CPU dispatch SSE4_1/SSE4_2/AVX/FP16/AVX2/AVX512_SKX, **Intel IPP 2026.0.0 enabled**, pthreads.
**cvlite**: GCC 13.3.0, `-O3 -ffp-contract=off -mavx2 -mfma` (Release), scalar C++17 — no SIMD intrinsics, no IPP. Multithreaded only where OpenCV's split is result-invariant (GaussianBlur/Sobel/boxFilter/sepFilter2D/dilate/erode and calcOpticalFlowPyrLK points via `parallelFor`); every other function runs on one thread even in "default threads" mode.
**Inputs**: `building.jpg` resized to 1920×1080 (8U gray, 8UC3, 32F = 8U/255), `lena.jpg` resized to 640×480 (VGA), `basketball1/2.png` (640×480), `graf1/3.png` resized to 640×480; homography correspondences synthetic (0.5 px noise, 30% uniform outliers) and real (GFTT + LK on graf1→graf3).
**How to reproduce**: `make cvlite_bench && tests/bench_run.sh build/cvlite_bench runs 2 && python3 tests/bench_report.py runs --env env.md`.

Every row runs OpenCV and cvlite on the same input; *same output* is checked after timing (exact element-wise comparison; `=OpenCV w/o IPP` means cvlite equals OpenCV's own code and differs only where x86 OpenCV hands the call to Intel IPP). Times are medians in ms (≥15 runs and ≥0.3 s per measurement, median of 3 independent runs on an otherwise idle machine). Ratio = cvlite time / OpenCV time.

## Summary (geometric mean of cvlite/OpenCV time per function)

| function | cases | 1 thread | default threads | vs OpenCV without IPP (1 thread) | same output |
|---|---:|---|---|---|---|
| resize | 8 | 1.1x slower | 2.8x slower | 1.1x slower | 8/8 |
| goodFeaturesToTrack | 3 | 1.5x slower | 1.3x slower | 1.5x slower | 3/3 |
| calcOpticalFlowPyrLK | 12 | 2.0x slower | 2.5x slower | 2.0x slower | 12/12 |
| findHomography | 6 | ≈ same | ≈ same | ≈ same | 6/6 |
| Mat::convertTo | 5 | 2.0x slower | 2.0x slower | 2.0x slower | 5/5 |
| Mat::inv | 4 | 1.8x faster | 1.2x faster | 1.9x faster | 4/4 |
| Mat ops | 7 | 2.4x slower | 2.6x slower | 2.5x slower | 6/6 |
| GaussianBlur | 7 | 10.3x slower | 10.1x slower | 10.4x slower | 7/7 |
| phaseCorrelate | 4 | 1.9x slower | 1.8x slower | 1.1x faster | 4/4 |
| floodFill | 5 | ≈ same | 1.1x slower | ≈ same | 5/5 |
| bitwise | 9 | 1.9x slower | 1.9x slower | 1.7x slower | 9/9 |
| dilate | 6 | 1.6x slower | 1.3x slower | 1.6x slower | 6/6 |
| clone/zeros/ones | 6 | 1.4x faster | 1.5x faster | 1.4x faster | 6/6 |

## resize

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U LINEAR x0.5 | 0.153 | 0.184 | 1.2x slower | 0.038 | 0.181 | 4.8x slower | 0.162 | yes |
| 1080p 8U LINEAR dsize 710x400 (x0.37) | 0.806 | 0.524 | 1.5x faster | 0.258 | 0.522 | 2.0x slower | 0.794 | yes |
| 1080p 8U AREA x0.25 | 0.797 | 0.676 | 1.2x faster | 0.657 | 0.670 | ≈ same | 0.806 | yes |
| 1080p 8U CUBIC x0.6 | 1.20 | 3.28 | 2.7x slower | 1.22 | 3.41 | 2.8x slower | 2.28 | yes (=OpenCV w/o IPP) |
| 1080p 8U NEAREST x0.5 | 0.220 | 0.446 | 2.0x slower | 0.075 | 0.478 | 6.4x slower | 0.198 | yes |
| VGA 8U LINEAR upscale x2 (1280x960) | 1.06 | 0.749 | 1.4x faster | 0.358 | 0.748 | 2.1x slower | 1.03 | yes |
| 1080p 8UC3 LINEAR x0.5 | 0.656 | 1.02 | 1.6x slower | 0.224 | 0.997 | 4.5x slower | 0.689 | yes |
| 1080p 32F LINEAR x0.5 | 0.671 | 0.493 | 1.4x faster | 0.198 | 0.437 | 2.2x slower | 0.454 | yes (=OpenCV w/o IPP) |

## goodFeaturesToTrack

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| VGA max500 q0.01 minD10 | 2.74 | 4.26 | 1.6x slower | 2.86 | 4.46 | 1.6x slower | 2.83 | yes |
| 1080p max500 q0.01 minD10 | 46.43 | 67.12 | 1.4x slower | 44.10 | 54.87 | 1.2x slower | 48.02 | yes |
| 1080p Harris max500 q0.01 minD10 | 45.01 | 66.00 | 1.5x slower | 39.23 | 49.43 | 1.3x slower | 44.73 | yes |

## calcOpticalFlowPyrLK

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output | µs/point 1T (OpenCV / cvlite) |
|---|---:|---:|---|---:|---:|---|---:|---|---|
| basketball 640x480 500 pts win21 L3 | 6.58 | 12.96 | 2.0x slower | 2.45 | 6.28 | 2.6x slower | 6.37 | yes | 13.16 / 25.92 |
| basketball 640x480 500 pts win21 L3 (prebuilt pyramids) | 5.58 | 13.37 | 2.4x slower | 1.73 | 5.24 | 3.0x slower | 5.63 | yes | 11.16 / 26.74 |
| basketball 640x480 buildOpticalFlowPyramid win21 L3 <sub>(pyramid only)</sub> | 0.306 | 0.410 | 1.3x slower | 0.254 | 0.385 | 1.5x slower | 0.271 | yes | - |
| basketball 640x480 500 pts win15 L2 | 3.82 | 6.04 | 1.6x slower | 1.42 | 3.80 | 2.7x slower | 3.80 | yes | 7.63 / 12.08 |
| basketball 640x480 1000 pts win21 L3 | 11.98 | 27.14 | 2.3x slower | 4.09 | 9.06 | 2.2x slower | 12.03 | yes | 11.98 / 27.14 |
| basketball 640x480 1000 pts win21 L3 (prebuilt pyramids) | 11.71 | 25.48 | 2.2x slower | 3.39 | 11.44 | 3.4x slower | 11.61 | yes | 11.71 / 25.48 |
| graf1->3 640x480 500 pts win21 L3 | 21.23 | 48.78 | 2.3x slower | 6.77 | 19.93 | 2.9x slower | 21.56 | yes | 42.47 / 97.55 |
| graf1->3 640x480 500 pts win21 L3 (prebuilt pyramids) | 21.52 | 48.76 | 2.3x slower | 6.33 | 17.31 | 2.7x slower | 22.19 | yes | 43.03 / 97.52 |
| graf1->3 640x480 buildOpticalFlowPyramid win21 L3 <sub>(pyramid only)</sub> | 0.278 | 0.443 | 1.6x slower | 0.249 | 0.400 | 1.6x slower | 0.291 | yes | - |
| graf1->3 640x480 500 pts win15 L2 | 11.97 | 21.44 | 1.8x slower | 3.66 | 9.83 | 2.7x slower | 12.02 | yes | 23.95 / 42.87 |
| graf1->3 640x480 1000 pts win21 L3 | 43.38 | 98.77 | 2.3x slower | 13.11 | 36.13 | 2.8x slower | 45.22 | yes | 43.38 / 98.77 |
| graf1->3 640x480 1000 pts win21 L3 (prebuilt pyramids) | 43.87 | 105 | 2.4x slower | 11.30 | 36.12 | 3.2x slower | 45.60 | yes | 43.87 / 105.04 |

## findHomography

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| RANSAC th=2.0 N=100 30% outliers | 0.765 | 0.751 | ≈ same | 0.769 | 0.697 | 1.1x faster | 0.750 | yes |
| RANSAC th=2.0 N=500 30% outliers | 0.722 | 0.679 | 1.1x faster | 0.710 | 0.688 | ≈ same | 0.700 | yes |
| RANSAC th=2.0 N=2000 30% outliers | 0.980 | 1.19 | 1.2x slower | 0.975 | 1.16 | 1.2x slower | 0.985 | yes |
| RANSAC th=2.0 real GFTT+LK graf1->graf3 N=884 | 38.05 | 26.96 | 1.4x faster | 29.95 | 26.65 | 1.1x faster | 28.57 | yes |
| LMEDS N=500 30% outliers | 1.24 | 1.20 | ≈ same | 1.20 | 1.16 | ≈ same | 1.21 | yes |
| method 0 (least squares) N=500 inliers | 0.278 | 0.325 | 1.2x slower | 0.275 | 0.325 | 1.2x slower | 0.338 | yes |

## Mat::convertTo

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U->32F x1/255 | 0.500 | 0.929 | 1.9x slower | 0.459 | 0.890 | 1.9x slower | 0.461 | yes |
| 1080p 32F->8U (values 0..255) | 0.422 | 1.43 | 3.4x slower | 0.444 | 1.55 | 3.5x slower | 0.429 | yes |
| 1080p 8U->8U alpha=1.5 beta=10 | 0.375 | 2.00 | 5.3x slower | 0.419 | 1.95 | 4.7x slower | 0.380 | yes |
| 1080p 16S->32F | 0.541 | 0.550 | ≈ same | 0.518 | 0.561 | 1.1x slower | 0.553 | yes |
| 1080p 8UC3->32FC3 | 1.50 | 1.47 | ≈ same | 1.56 | 1.47 | 1.1x faster | 1.47 | yes |

## Mat::inv

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 3x3 64F LU (x10000) <sub>(ms per 10000 calls)</sub> | 1.96 | 0.695 | 2.8x faster | 1.96 | 1.34 | 1.5x faster | 2.75 | yes |
| 3x3 32F LU (x10000) <sub>(ms per 10000 calls)</sub> | 1.96 | 0.701 | 2.8x faster | 2.01 | 1.33 | 1.5x faster | 1.93 | yes |
| 6x6 64F LU (x10000) <sub>(ms per 10000 calls)</sub> | 5.33 | 3.80 | 1.4x faster | 5.41 | 4.30 | 1.3x faster | 5.18 | yes |
| 3x3 64F SVD (x10000) <sub>(ms per 10000 calls)</sub> | 12.47 | 13.56 | 1.1x slower | 12.43 | 14.48 | 1.2x slower | 12.04 | yes |

## Mat ops

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| construct 1920x1080 8UC1 (alloc) | 0.10 µs | 0.10 µs | ≈ same | 0.10 µs | 0.10 µs | ≈ same | 0.10 µs | n/a |
| clone 1080p 8UC1 | 0.154 | 0.160 | ≈ same | 0.159 | 0.156 | ≈ same | 0.153 | yes |
| copyTo with mask 1080p 8UC1 | 0.230 | 10.67 | 46.5x slower | 0.224 | 10.63 | 47.6x slower | 0.233 | yes |
| ROI 1000x600 clone (non-continuous) | 0.019 | 0.019 | ≈ same | 0.018 | 0.020 | 1.1x slower | 0.018 | yes |
| setTo Scalar 1080p 8UC3 | 0.324 | 0.313 | ≈ same | 0.290 | 0.299 | ≈ same | 0.297 | yes |
| setTo with mask 1080p 8UC1 | 0.386 | 11.61 | 30.1x slower | 0.401 | 10.63 | 26.5x slower | 0.394 | yes |
| A*B 3x3 64F (x10000) <sub>(ms per 10000 products)</sub> | 3.59 | 1.24 | 2.9x faster | 3.69 | 1.92 | 1.9x faster | 3.61 | yes |

## GaussianBlur

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U 3x3 sigma0 | 0.945 | 11.90 | 12.6x slower | 0.265 | 3.17 | 12.0x slower | 0.846 | yes |
| 1080p 8U 5x5 sigma1.1 | 1.25 | 17.54 | 14.0x slower | 0.334 | 5.50 | 16.5x slower | 1.24 | yes |
| 1080p 8U 7x7 sigma2 | 1.76 | 22.48 | 12.8x slower | 0.480 | 9.17 | 19.1x slower | 1.88 | yes |
| 1080p 8U 11x11 sigma0 | 2.70 | 31.28 | 11.6x slower | 0.946 | 10.17 | 10.8x slower | 2.68 | yes |
| 1080p 8U ksize0 sigma3 (19x19) | 5.78 | 50.23 | 8.7x slower | 2.24 | 22.07 | 9.9x slower | 5.70 | yes |
| 1080p 32F 5x5 sigma1.1 | 1.45 | 5.08 | 3.5x slower | 0.767 | 1.48 | 1.9x slower | 1.37 | yes |
| 1080p 8UC3 5x5 sigma1.1 | 3.41 | 53.36 | 15.6x slower | 1.10 | 15.04 | 13.7x slower | 3.73 | yes |

## phaseCorrelate

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 32F 256x256 + Hanning <sub>(incl. input copies)</sub> | 0.726 | 1.37 | 1.9x slower | 0.736 | 1.37 | 1.9x slower | 1.63 | yes (=OpenCV w/o IPP) |
| 32F 512x512 + Hanning <sub>(incl. input copies)</sub> | 3.30 | 6.43 | 1.9x slower | 3.25 | 6.33 | 1.9x slower | 7.62 | yes (=OpenCV w/o IPP) |
| 32F 640x480 (VGA) + Hanning <sub>(incl. input copies)</sub> | 3.84 | 7.91 | 2.1x slower | 4.05 | 8.07 | 2.0x slower | 9.01 | yes (=OpenCV w/o IPP) |
| 64F 256x256 + Hanning <sub>(incl. input copies)</sub> | 1.13 | 1.97 | 1.8x slower | 1.14 | 1.77 | 1.6x slower | 1.74 | yes (=OpenCV w/o IPP) |

## floodFill

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 4-conn floating lo=up=3 <sub>(incl. image/mask reset)</sub> | 0.367 | 0.361 | ≈ same | 0.322 | 0.328 | ≈ same | 0.358 | yes (area 31075) |
| 1080p 8-conn floating lo=up=10 (large region) <sub>(incl. image/mask reset)</sub> | 6.34 | 6.93 | 1.1x slower | 6.42 | 6.91 | 1.1x slower | 6.35 | yes (area 2056447) |
| 1080p 8-conn FIXED_RANGE lo=up=20 <sub>(incl. image/mask reset)</sub> | 0.392 | 0.399 | ≈ same | 0.396 | 0.398 | ≈ same | 0.405 | yes (area 75285) |
| 1080p 8-conn mask MASK_ONLY lo=up=8 <sub>(incl. image/mask reset)</sub> | 6.32 | 6.81 | 1.1x slower | 6.17 | 8.24 | 1.3x slower | 6.68 | yes (area 1909144) |
| 1080p 4-conn lo=up=0 (small region) <sub>(incl. image/mask reset)</sub> | 0.290 | 0.268 | 1.1x faster | 0.302 | 0.272 | 1.1x faster | 0.289 | yes (area 10) |

## bitwise

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| bitwise_not 1080p 8UC1 | 0.162 | 0.163 | ≈ same | 0.166 | 0.171 | ≈ same | 0.150 | yes |
| bitwise_not 1080p 8UC3 with mask | 0.936 | 11.48 | 12.3x slower | 0.994 | 9.85 | 9.9x slower | 2.41 | yes |
| bitwise_and 1080p 8UC1 | 0.223 | 0.222 | ≈ same | 0.230 | 0.228 | ≈ same | 0.233 | yes |
| bitwise_and 1080p 8UC3 | 0.783 | 0.749 | ≈ same | 0.731 | 0.753 | ≈ same | 0.746 | yes |
| bitwise_and 1080p 8UC1 with mask | 0.346 | 10.56 | 30.5x slower | 0.407 | 11.08 | 27.2x slower | 0.373 | yes |
| bitwise_and 1080p 8UC1 & Scalar(0x0F) | 0.200 | 0.161 | 1.2x faster | 0.176 | 0.177 | ≈ same | 0.217 | yes |
| bitwise_or 1080p 8UC1 | 0.250 | 0.240 | ≈ same | 0.241 | 0.243 | ≈ same | 0.243 | yes |
| bitwise_or 1080p 8UC3 | 0.728 | 0.749 | ≈ same | 0.748 | 0.745 | ≈ same | 0.738 | yes |
| bitwise_or 1080p 8UC1 \| Scalar(0x81) | 0.177 | 0.166 | 1.1x faster | 0.186 | 0.168 | 1.1x faster | 0.169 | yes |

## dilate

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U 3x3 rect (default kernel) | 0.321 | 0.366 | 1.1x slower | 0.248 | 0.197 | 1.3x faster | 0.344 | yes |
| 1080p 8U 5x5 ellipse | 0.462 | 0.832 | 1.8x slower | 0.324 | 0.405 | 1.3x slower | 0.477 | yes |
| 1080p 8U 7x7 rect iterations=2 | 0.559 | 1.33 | 2.4x slower | 0.307 | 0.565 | 1.8x slower | 0.509 | yes |
| 1080p 8U 5x5 cross | 0.323 | 0.471 | 1.5x slower | 0.210 | 0.272 | 1.3x slower | 0.314 | yes |
| 1080p 32F 3x3 rect | 1.08 | 1.66 | 1.5x slower | 0.638 | 0.704 | 1.1x slower | 1.26 | yes |
| 1080p 32F 5x5 ellipse | 2.00 | 3.45 | 1.7x slower | 0.682 | 1.23 | 1.8x slower | 2.04 | yes |

## clone/zeros/ones

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| Mat::clone 1080p 8UC1 | 0.160 | 0.161 | ≈ same | 0.159 | 0.146 | 1.1x faster | 0.152 | yes |
| Mat::clone 1080p 32FC3 | 2.08 | 2.13 | ≈ same | 2.16 | 1.86 | 1.2x faster | 2.00 | yes |
| Mat::zeros 1080p 8UC1 | 0.061 | 0.064 | ≈ same | 0.058 | 0.059 | ≈ same | 0.070 | yes |
| Mat::zeros 1080p 32FC3 | 1.13 | 1.10 | ≈ same | 1.15 | 1.15 | ≈ same | 1.14 | yes |
| Mat::ones 1080p 8UC1 | 0.057 | 0.059 | ≈ same | 0.071 | 0.062 | 1.1x faster | 0.055 | yes |
| Mat::ones 1080p 32FC3 | 7.81 | 1.13 | 6.9x faster | 8.77 | 1.20 | 7.3x faster | 9.22 | yes |

## Run-to-run stability

Measurements whose repetitions differ by more than 15% (all values in ms):

- 1T resize / 1080p 8U LINEAR x0.5 [OpenCV]: 0.153, 0.132, 0.194
- 1T resize / 1080p 8U NEAREST x0.5 [cvlite]: 0.446, 0.438, 0.524
- 1T resize / VGA 8U LINEAR upscale x2 (1280x960) [OpenCV]: 1.06, 1.01, 1.21
- 1T resize / 1080p 32F LINEAR x0.5 [OpenCV]: 0.662, 0.671, 0.972
- 1T resize / 1080p 32F LINEAR x0.5 [cvlite]: 0.493, 0.483, 0.562
- 1T goodFeaturesToTrack / 1080p max500 q0.01 minD10 [cvlite]: 67.12, 76.34, 65.73
- 1T goodFeaturesToTrack / 1080p Harris max500 q0.01 minD10 [OpenCV]: 45.01, 53.15, 43.65
- 1T calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 [cvlite]: 12.85, 17.67, 12.96
- 1T calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 (prebuilt pyramids) [cvlite]: 13.37, 18.59, 12.36
- 1T calcOpticalFlowPyrLK / basketball 640x480 buildOpticalFlowPyramid win21 L3 [OpenCV]: 0.315, 0.306, 0.266
- 1T calcOpticalFlowPyrLK / basketball 640x480 buildOpticalFlowPyramid win21 L3 [cvlite]: 0.410, 0.542, 0.373
- 1T calcOpticalFlowPyrLK / basketball 640x480 1000 pts win21 L3 (prebuilt pyramids) [OpenCV]: 14.98, 11.49, 11.71
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win21 L3 (prebuilt pyramids) [OpenCV]: 21.52, 34.68, 21.43
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 buildOpticalFlowPyramid win21 L3 [cvlite]: 0.443, 0.371, 0.483
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win15 L2 [OpenCV]: 16.44, 11.92, 11.97
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 1000 pts win21 L3 [OpenCV]: 42.10, 63.65, 43.38
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 1000 pts win21 L3 (prebuilt pyramids) [cvlite]: 105, 121, 101
- 1T findHomography / RANSAC th=2.0 N=100 30% outliers [cvlite]: 0.848, 0.751, 0.689
- 1T findHomography / RANSAC th=2.0 N=500 30% outliers [OpenCV]: 0.896, 0.722, 0.699
- 1T findHomography / RANSAC th=2.0 N=500 30% outliers [cvlite]: 0.875, 0.679, 0.679
- 1T findHomography / RANSAC th=2.0 N=2000 30% outliers [OpenCV]: 1.36, 0.980, 0.972
- 1T findHomography / RANSAC th=2.0 N=2000 30% outliers [cvlite]: 1.19, 1.49, 1.19
- 1T findHomography / RANSAC th=2.0 real GFTT+LK graf1->graf3 N=884 [OpenCV]: 38.05, 39.18, 28.61
- 1T findHomography / RANSAC th=2.0 real GFTT+LK graf1->graf3 N=884 [cvlite]: 31.13, 25.70, 26.96
- 1T findHomography / LMEDS N=500 30% outliers [OpenCV]: 1.20, 1.61, 1.24
- 1T findHomography / LMEDS N=500 30% outliers [cvlite]: 1.20, 1.16, 1.37
- 1T findHomography / method 0 (least squares) N=500 inliers [OpenCV]: 0.278, 0.262, 0.361
- 1T findHomography / method 0 (least squares) N=500 inliers [cvlite]: 0.314, 0.325, 0.441
- 1T Mat::convertTo / 1080p 8U->32F x1/255 [cvlite]: 0.929, 0.876, 1.20
- 1T Mat::convertTo / 1080p 32F->8U (values 0..255) [OpenCV]: 0.405, 0.422, 0.516
- 1T Mat::convertTo / 1080p 32F->8U (values 0..255) [cvlite]: 1.43, 1.81, 1.39
- 1T Mat::convertTo / 1080p 8U->8U alpha=1.5 beta=10 [OpenCV]: 0.375, 0.459, 0.357
- 1T Mat::convertTo / 1080p 8U->8U alpha=1.5 beta=10 [cvlite]: 3.11, 1.98, 2.00
- 1T Mat::inv / 3x3 64F LU (x10000) [OpenCV]: 1.96, 1.92, 2.57
- 1T Mat::inv / 3x3 64F LU (x10000) [cvlite]: 0.695, 0.688, 1.19
- 1T Mat::inv / 3x3 32F LU (x10000) [OpenCV]: 1.96, 1.96, 2.70
- 1T Mat::inv / 3x3 32F LU (x10000) [cvlite]: 0.701, 1.28, 0.691
- 1T Mat::inv / 3x3 64F SVD (x10000) [OpenCV]: 12.30, 12.47, 16.91
- 1T Mat::inv / 3x3 64F SVD (x10000) [cvlite]: 15.25, 13.56, 13.15
- 1T Mat ops / ROI 1000x600 clone (non-continuous) [cvlite]: 0.022, 0.017, 0.019
- 1T Mat ops / setTo Scalar 1080p 8UC3 [OpenCV]: 0.324, 0.334, 0.279
- 1T Mat ops / setTo with mask 1080p 8UC1 [OpenCV]: 0.394, 0.340, 0.386
- 1T Mat ops / setTo with mask 1080p 8UC1 [cvlite]: 11.29, 11.61, 13.14
- 1T Mat ops / A*B 3x3 64F (x10000) [OpenCV]: 4.70, 3.59, 3.58
- 1T Mat ops / A*B 3x3 64F (x10000) [cvlite]: 2.03, 1.24, 1.23
- 1T GaussianBlur / 1080p 8U 3x3 sigma0 [OpenCV]: 0.780, 1.01, 0.945
- 1T GaussianBlur / 1080p 32F 5x5 sigma1.1 [OpenCV]: 1.76, 1.45, 1.34
- 1T GaussianBlur / 1080p 32F 5x5 sigma1.1 [cvlite]: 6.49, 5.08, 4.94
- 1T GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [OpenCV]: 3.83, 3.41, 3.33
- 1T GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [cvlite]: 53.36, 52.66, 69.35
- 1T phaseCorrelate / 32F 512x512 + Hanning [OpenCV]: 4.01, 3.06, 3.30
- 1T phaseCorrelate / 64F 256x256 + Hanning [cvlite]: 2.12, 1.76, 1.97
- 1T floodFill / 1080p 4-conn floating lo=up=3 [cvlite]: 0.361, 0.310, 0.383
- 1T floodFill / 1080p 8-conn FIXED_RANGE lo=up=20 [cvlite]: 0.428, 0.356, 0.399
- 1T bitwise / bitwise_not 1080p 8UC1 [cvlite]: 0.190, 0.163, 0.163
- 1T bitwise / bitwise_not 1080p 8UC3 with mask [OpenCV]: 1.33, 0.903, 0.936
- 1T bitwise / bitwise_and 1080p 8UC1 [cvlite]: 0.222, 0.185, 0.227
- 1T bitwise / bitwise_and 1080p 8UC1 with mask [OpenCV]: 0.346, 0.374, 0.323
- 1T bitwise / bitwise_and 1080p 8UC1 & Scalar(0x0F) [cvlite]: 0.161, 0.185, 0.146
- 1T bitwise / bitwise_or 1080p 8UC1 | Scalar(0x81) [OpenCV]: 0.238, 0.172, 0.177
- 1T dilate / 1080p 8U 3x3 rect (default kernel) [cvlite]: 0.419, 0.355, 0.366
- 1T dilate / 1080p 8U 5x5 ellipse [OpenCV]: 0.534, 0.462, 0.451
- 1T dilate / 1080p 8U 5x5 ellipse [cvlite]: 0.977, 0.832, 0.809
- 1T dilate / 1080p 8U 7x7 rect iterations=2 [OpenCV]: 0.559, 0.618, 0.520
- 1T dilate / 1080p 8U 7x7 rect iterations=2 [cvlite]: 1.27, 1.65, 1.33
- 1T dilate / 1080p 32F 3x3 rect [cvlite]: 1.66, 1.80, 1.51
- 1T clone/zeros/ones / Mat::zeros 1080p 8UC1 [OpenCV]: 0.045, 0.063, 0.061
- 1T clone/zeros/ones / Mat::ones 1080p 8UC1 [OpenCV]: 0.047, 0.063, 0.057
- 1T clone/zeros/ones / Mat::ones 1080p 8UC1 [cvlite]: 0.047, 0.061, 0.059
- MT resize / 1080p 8U LINEAR x0.5 [OpenCV]: 0.041, 0.038, 0.033
- MT resize / 1080p 8U AREA x0.25 [OpenCV]: 0.663, 0.657, 0.464
- MT resize / 1080p 8U CUBIC x0.6 [cvlite]: 3.41, 4.38, 3.17
- MT resize / 1080p 8U NEAREST x0.5 [OpenCV]: 0.075, 0.082, 0.071
- MT resize / 1080p 8U NEAREST x0.5 [cvlite]: 0.478, 0.443, 0.777
- MT resize / VGA 8U LINEAR upscale x2 (1280x960) [OpenCV]: 0.358, 0.337, 0.423
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 (prebuilt pyramids) [cvlite]: 5.88, 5.24, 4.92
- MT calcOpticalFlowPyrLK / basketball 640x480 1000 pts win21 L3 (prebuilt pyramids) [cvlite]: 9.28, 11.44, 11.52
- MT calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win21 L3 [cvlite]: 21.67, 15.14, 19.93
- MT calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win15 L2 [cvlite]: 9.83, 7.26, 10.69
- MT calcOpticalFlowPyrLK / graf1->3 640x480 1000 pts win21 L3 [cvlite]: 36.13, 28.07, 37.11
- MT calcOpticalFlowPyrLK / graf1->3 640x480 1000 pts win21 L3 (prebuilt pyramids) [OpenCV]: 11.30, 10.96, 12.99
- MT findHomography / RANSAC th=2.0 real GFTT+LK graf1->graf3 N=884 [OpenCV]: 27.88, 29.95, 36.53
- MT Mat::convertTo / 1080p 8U->32F x1/255 [OpenCV]: 0.496, 0.459, 0.431
- MT Mat::convertTo / 1080p 16S->32F [OpenCV]: 0.562, 0.478, 0.518
- MT Mat::inv / 3x3 64F LU (x10000) [OpenCV]: 2.43, 1.96, 1.92
- MT Mat::inv / 3x3 32F LU (x10000) [OpenCV]: 2.55, 1.91, 2.01
- MT Mat::inv / 3x3 64F SVD (x10000) [OpenCV]: 17.54, 12.32, 12.43
- MT Mat ops / copyTo with mask 1080p 8UC1 [OpenCV]: 0.259, 0.224, 0.217
- MT Mat ops / ROI 1000x600 clone (non-continuous) [cvlite]: 0.020, 0.017, 0.020
- MT Mat ops / setTo Scalar 1080p 8UC3 [OpenCV]: 0.290, 0.274, 0.360
- MT GaussianBlur / 1080p 8U 3x3 sigma0 [OpenCV]: 0.259, 0.265, 0.407
- MT GaussianBlur / 1080p 8U 3x3 sigma0 [cvlite]: 3.17, 3.17, 4.24
- MT GaussianBlur / 1080p 8U 5x5 sigma1.1 [OpenCV]: 0.334, 0.328, 0.392
- MT GaussianBlur / 1080p 8U 5x5 sigma1.1 [cvlite]: 7.34, 5.50, 5.12
- MT GaussianBlur / 1080p 8U 7x7 sigma2 [OpenCV]: 0.612, 0.480, 0.480
- MT GaussianBlur / 1080p 8U 7x7 sigma2 [cvlite]: 9.74, 9.17, 7.03
- MT GaussianBlur / 1080p 8U 11x11 sigma0 [OpenCV]: 1.21, 0.815, 0.946
- MT GaussianBlur / 1080p 8U 11x11 sigma0 [cvlite]: 10.17, 12.20, 9.57
- MT GaussianBlur / 1080p 8U ksize0 sigma3 (19x19) [cvlite]: 13.21, 22.37, 22.07
- MT GaussianBlur / 1080p 32F 5x5 sigma1.1 [cvlite]: 1.48, 1.85, 1.45
- MT GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [OpenCV]: 1.07, 1.71, 1.10
- MT GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [cvlite]: 19.64, 13.09, 15.04
- MT phaseCorrelate / 32F 256x256 + Hanning [cvlite]: 1.37, 1.37, 1.74
- MT phaseCorrelate / 32F 512x512 + Hanning [OpenCV]: 3.25, 3.13, 4.19
- MT phaseCorrelate / 32F 640x480 (VGA) + Hanning [OpenCV]: 4.78, 4.05, 3.87
- MT phaseCorrelate / 32F 640x480 (VGA) + Hanning [cvlite]: 8.07, 10.82, 7.65
- MT phaseCorrelate / 64F 256x256 + Hanning [cvlite]: 1.75, 2.11, 1.77
- MT floodFill / 1080p 8-conn mask MASK_ONLY lo=up=8 [cvlite]: 9.39, 8.24, 6.93
- MT floodFill / 1080p 4-conn lo=up=0 (small region) [cvlite]: 0.295, 0.248, 0.272
- MT bitwise / bitwise_not 1080p 8UC1 [cvlite]: 0.171, 0.152, 0.177
- MT bitwise / bitwise_and 1080p 8UC1 [OpenCV]: 0.230, 0.199, 0.246
- MT bitwise / bitwise_and 1080p 8UC1 with mask [OpenCV]: 0.355, 0.407, 0.460
- MT dilate / 1080p 8U 3x3 rect (default kernel) [cvlite]: 0.197, 0.230, 0.196
- MT dilate / 1080p 8U 5x5 ellipse [OpenCV]: 0.273, 0.324, 0.336
- MT dilate / 1080p 8U 5x5 ellipse [cvlite]: 0.405, 0.459, 0.334
- MT dilate / 1080p 8U 7x7 rect iterations=2 [OpenCV]: 0.307, 0.358, 0.304
- MT dilate / 1080p 8U 5x5 cross [cvlite]: 0.290, 0.237, 0.272
- MT dilate / 1080p 32F 3x3 rect [cvlite]: 0.862, 0.704, 0.648
- MT clone/zeros/ones / Mat::clone 1080p 8UC1 [cvlite]: 0.169, 0.146, 0.119
- MT clone/zeros/ones / Mat::clone 1080p 32FC3 [cvlite]: 1.86, 1.86, 2.14
- MT clone/zeros/ones / Mat::zeros 1080p 8UC1 [OpenCV]: 0.053, 0.064, 0.058
- MT clone/zeros/ones / Mat::zeros 1080p 32FC3 [OpenCV]: 1.02, 1.19, 1.15
- MT clone/zeros/ones / Mat::ones 1080p 8UC1 [OpenCV]: 0.071, 0.062, 0.072
- MT clone/zeros/ones / Mat::ones 1080p 8UC1 [cvlite]: 0.067, 0.059, 0.062
- MT clone/zeros/ones / Mat::ones 1080p 32FC3 [OpenCV]: 8.77, 7.66, 9.24

