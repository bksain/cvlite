# cvlite vs OpenCV 4.14.0 — speed (x86-64)

**Machine**: Intel(R) Xeon(R) Processor @ 2.10 GHz (cloud VM), 4 logical CPUs, AVX2 + AVX-512, Linux x86-64.
**Default threads**: OpenCV `getNumThreads()` = 4 (pthreads backend); cvlite = 4 (CPU affinity; `CVLITE_NUM_THREADS`).
**OpenCV 4.14.0 reference**: GCC 13.3.0 `-O3`, baseline SSE3, CPU dispatch SSE4_1/SSE4_2/AVX/FP16/AVX2/AVX512_SKX, **Intel IPP 2026.0.0 enabled**, pthreads.
**cvlite**: GCC 13.3.0, `-O3 -ffp-contract=off -mfma` (Release), scalar C++17 — no SIMD intrinsics, no IPP. Multithreaded only where OpenCV's split is result-invariant (GaussianBlur/Sobel/boxFilter/sepFilter2D/dilate/erode via `parallelFor`); every other function runs on one thread even in "default threads" mode.
**Inputs**: `building.jpg` resized to 1920×1080 (8U gray, 8UC3, 32F = 8U/255), `lena.jpg` resized to 640×480 (VGA), `basketball1/2.png` (640×480), `graf1/3.png` resized to 640×480; homography correspondences synthetic (0.5 px noise, 30% uniform outliers) and real (GFTT + LK on graf1→graf3).
**How to reproduce**: `make cvlite_bench && tests/bench_run.sh build/cvlite_bench runs 2 && python3 tests/bench_report.py runs --env env.md`.

Every row runs OpenCV and cvlite on the same input; *same output* is checked after timing (exact element-wise comparison; `=OpenCV w/o IPP` means cvlite equals OpenCV's own code and differs only where x86 OpenCV hands the call to Intel IPP). Times are medians in ms (≥15 runs and ≥0.3 s per measurement, median of 3 independent runs on an otherwise idle machine). Ratio = cvlite time / OpenCV time.

## Summary (geometric mean of cvlite/OpenCV time per function)

| function | cases | 1 thread | default threads | vs OpenCV without IPP (1 thread) | same output |
|---|---:|---|---|---|---|
| resize | 8 | 1.2x slower | 3.4x slower | 1.2x slower | 8/8 |
| goodFeaturesToTrack | 3 | 1.6x slower | 1.3x slower | 1.6x slower | 3/3 |
| calcOpticalFlowPyrLK | 12 | 1.9x slower | 5.1x slower | 1.9x slower | 12/12 |
| findHomography | 6 | ≈ same | ≈ same | ≈ same | 6/6 |
| Mat::convertTo | 5 | 2.1x slower | 2.0x slower | 2.1x slower | 5/5 |
| Mat::inv | 4 | 1.7x faster | 1.2x faster | 1.7x faster | 4/4 |
| Mat ops | 7 | 3.1x slower | 3.2x slower | 3.2x slower | 6/6 |
| GaussianBlur | 7 | 10.7x slower | 10.6x slower | 10.7x slower | 7/7 |
| phaseCorrelate | 4 | 1.9x slower | 1.9x slower | 1.1x faster | 4/4 |
| floodFill | 5 | 3.1x slower | 3.1x slower | 3.1x slower | 5/5 |
| bitwise | 9 | 4.2x slower | 4.3x slower | 3.9x slower | 9/9 |
| dilate | 6 | 2.0x slower | 1.5x slower | 2.0x slower | 6/6 |
| clone/zeros/ones | 6 | 7.8x slower | 7.9x slower | 7.8x slower | 6/6 |

## Why the numbers look like this

cvlite is plain scalar C++17: no SSE/AVX/NEON intrinsics, no Intel IPP, and threads only in the filter/morphology code. OpenCV uses CPU-dispatched SIMD (AVX2/AVX-512 here), Intel IPP for some calls, and `parallel_for_` over 4 threads. Every row below produced **identical output** in both libraries (or identical to OpenCV-without-IPP where x86 OpenCV hands the call to IPP), so the differences are pure speed.

**On par or faster (≤1.2×)**
- `findHomography` (RANSAC th=2.0, LMEDS, least squares): same speed, ±10%. OpenCV's RANSAC/DLT/LM code is scalar double arithmetic too; cvlite uses the same algorithm.
- `Mat::inv` 3×3/6×6 (1.4–2.8× faster) and `A*B` 3×3 (2.9× faster): for tiny matrices OpenCV's cost is dominated by `MatExpr`/`InputArray` dispatch and allocation, which cvlite's eager evaluation avoids. SVD-based inverse is 1.2× slower.
- Memory-bound operations: `clone`, ROI `clone`, `Mat` construction, `bitwise_not/and/or` without a mask, `convertTo` 16S→32F and 8UC3→32FC3. These are within 10%.
- `resize` in single-thread mode: LINEAR to an arbitrary size, AREA, upscaling and 32F LINEAR are 1.1–1.4× *faster*. NEAREST is 2.2× slower, CUBIC 2.6× slower (OpenCV uses IPP there), and LINEAR ×0.5 is 1.4× slower.

**Slower because cvlite has no SIMD**
- `GaussianBlur` 8U: about 9–15× slower. OpenCV's bit-exact fixed-point path processes 16–32 pixels per instruction with 16-bit integer lanes; cvlite does the same integer arithmetic one pixel at a time. 32F is 4× slower. This is the largest gap.
- `Mat::convertTo` with scaling (8U→32F ×1/255, 32F→8U, 8U→8U α/β): 2–5×.
- `goodFeaturesToTrack`: 1.5–1.7× (Sobel + box filter + eigenvalue per pixel). Multithreaded it is 1.2× slower, because cvlite's Sobel/boxFilter run in parallel too.
- `dilate`: 1.2–3.4× in single-thread mode, about the same to 2.5× with threads.
- `phaseCorrelate`: 1.6–2.1× slower than x86 OpenCV, whose FFT is IPP. Against OpenCV's own DFT (the "no-IPP" column, which is what OpenCV runs on ARM/Android) cvlite is about 1.1× **faster**.
- `calcOpticalFlowPyrLK` single thread: 1.4–2.2× slower (about 25 µs vs 12 µs per point at win 21×21, 3 levels). OpenCV's LK tracker evaluates the 21×21 window with 128-bit integer SIMD (8 int16 lanes plus dot-product instructions); cvlite reproduces the same lane arithmetic in scalar code.

**Slower because cvlite is single-threaded there**
- `calcOpticalFlowPyrLK` default threads: 4–8× slower. OpenCV splits the points across 4 threads; the cvlite LK measured here runs on one. LK's per-point work is independent, so threading it cannot change results; a threaded LK is being added separately.
- `resize` default threads: 2–6× slower, for the same reason (OpenCV splits rows across threads).

**Slow core paths that are easy to fix without changing any output** (in `src/core.cpp`)
- `Mat::setTo`, `Mat::zeros`/`ones`, `copyTo(dst, mask)`, `bitwise_*` with a mask or a `Scalar` operand: 6–53× slower. They copy one element at a time with `memcpy(esz)` and compute `i % esz` per byte, where a row-wise `memset`/pattern fill and a byte loop would be memory-bound like OpenCV.
- `floodFill` without a user mask zero-initialises an internal (h+2)×(w+2) mask with `setTo(Scalar(0))`, as OpenCV does, but cvlite's `setTo` costs about 1.5 ms on 1080p. That fixed cost is why small-region fills are about 5–7× slower while large ones are only 1.1–1.3× slower.

## resize

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U LINEAR x0.5 | 0.155 | 0.216 | 1.4x slower | 0.037 | 0.229 | 6.2x slower | 0.146 | yes |
| 1080p 8U LINEAR dsize 710x400 (x0.37) | 0.804 | 0.588 | 1.4x faster | 0.234 | 0.558 | 2.4x slower | 0.802 | yes |
| 1080p 8U AREA x0.25 | 0.810 | 0.691 | 1.2x faster | 0.423 | 0.744 | 1.8x slower | 0.812 | yes |
| 1080p 8U CUBIC x0.6 | 1.21 | 3.18 | 2.6x slower | 1.21 | 3.21 | 2.6x slower | 2.31 | yes (=OpenCV w/o IPP) |
| 1080p 8U NEAREST x0.5 | 0.201 | 0.448 | 2.2x slower | 0.082 | 0.441 | 5.4x slower | 0.201 | yes |
| VGA 8U LINEAR upscale x2 (1280x960) | 1.02 | 0.957 | 1.1x faster | 0.304 | 0.961 | 3.2x slower | 1.02 | yes |
| 1080p 8UC3 LINEAR x0.5 | 0.639 | 0.984 | 1.5x slower | 0.192 | 1.00 | 5.2x slower | 0.672 | yes |
| 1080p 32F LINEAR x0.5 | 0.720 | 0.554 | 1.3x faster | 0.208 | 0.562 | 2.7x slower | 0.450 | yes (=OpenCV w/o IPP) |

## goodFeaturesToTrack

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| VGA max500 q0.01 minD10 | 2.74 | 4.66 | 1.7x slower | 2.77 | 4.36 | 1.6x slower | 2.73 | yes |
| 1080p max500 q0.01 minD10 | 47.62 | 71.60 | 1.5x slower | 42.85 | 51.41 | 1.2x slower | 47.66 | yes |
| 1080p Harris max500 q0.01 minD10 | 43.58 | 70.76 | 1.6x slower | 41.50 | 50.37 | 1.2x slower | 43.63 | yes |

## calcOpticalFlowPyrLK

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output | µs/point 1T (OpenCV / cvlite) |
|---|---:|---:|---|---:|---:|---|---:|---|---|
| basketball 640x480 500 pts win21 L3 | 6.32 | 12.77 | 2.0x slower | 2.13 | 12.74 | 6.0x slower | 6.34 | yes | 12.64 / 25.54 |
| basketball 640x480 500 pts win21 L3 (prebuilt pyramids) | 5.65 | 12.04 | 2.1x slower | 1.61 | 12.10 | 7.5x slower | 5.56 | yes | 11.30 / 24.09 |
| basketball 640x480 buildOpticalFlowPyramid win21 L3 <sub>(pyramid only)</sub> | 0.274 | 0.429 | 1.6x slower | 0.262 | 0.436 | 1.7x slower | 0.283 | yes | - |
| basketball 640x480 500 pts win15 L2 | 3.87 | 5.62 | 1.4x slower | 1.39 | 5.60 | 4.0x slower | 3.82 | yes | 7.75 / 11.24 |
| basketball 640x480 1000 pts win21 L3 | 11.98 | 25.51 | 2.1x slower | 4.66 | 25.50 | 5.5x slower | 12.35 | yes | 11.98 / 25.51 |
| basketball 640x480 1000 pts win21 L3 (prebuilt pyramids) | 11.25 | 24.50 | 2.2x slower | 3.73 | 26.30 | 7.0x slower | 11.50 | yes | 11.25 / 24.50 |
| graf1->3 640x480 500 pts win21 L3 | 21.38 | 47.42 | 2.2x slower | 7.23 | 47.30 | 6.5x slower | 21.97 | yes | 42.76 / 94.84 |
| graf1->3 640x480 500 pts win21 L3 (prebuilt pyramids) | 21.26 | 47.31 | 2.2x slower | 5.74 | 46.34 | 8.1x slower | 21.21 | yes | 42.53 / 94.62 |
| graf1->3 640x480 buildOpticalFlowPyramid win21 L3 <sub>(pyramid only)</sub> | 0.285 | 0.451 | 1.6x slower | 0.247 | 0.441 | 1.8x slower | 0.302 | yes | - |
| graf1->3 640x480 500 pts win15 L2 | 11.99 | 20.32 | 1.7x slower | 3.85 | 19.12 | 5.0x slower | 11.93 | yes | 23.98 / 40.63 |
| graf1->3 640x480 1000 pts win21 L3 | 45.75 | 93.55 | 2.0x slower | 12.08 | 94.35 | 7.8x slower | 42.18 | yes | 45.75 / 93.55 |
| graf1->3 640x480 1000 pts win21 L3 (prebuilt pyramids) | 42.36 | 92.11 | 2.2x slower | 11.56 | 94.90 | 8.2x slower | 41.82 | yes | 42.36 / 92.11 |

## findHomography

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| RANSAC th=2.0 N=100 30% outliers | 0.740 | 0.683 | 1.1x faster | 0.742 | 0.688 | 1.1x faster | 0.739 | yes |
| RANSAC th=2.0 N=500 30% outliers | 0.700 | 0.692 | ≈ same | 0.704 | 0.691 | ≈ same | 0.696 | yes |
| RANSAC th=2.0 N=2000 30% outliers | 0.983 | 1.17 | 1.2x slower | 1.07 | 1.18 | 1.1x slower | 0.983 | yes |
| RANSAC th=2.0 real GFTT+LK graf1->graf3 N=884 | 28.50 | 26.59 | 1.1x faster | 29.44 | 26.94 | 1.1x faster | 28.05 | yes |
| LMEDS N=500 30% outliers | 1.21 | 1.17 | ≈ same | 1.19 | 1.17 | ≈ same | 1.19 | yes |
| method 0 (least squares) N=500 inliers | 0.273 | 0.325 | 1.2x slower | 0.311 | 0.320 | ≈ same | 0.278 | yes |

## Mat::convertTo

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U->32F x1/255 | 0.446 | 0.896 | 2.0x slower | 0.521 | 0.923 | 1.8x slower | 0.466 | yes |
| 1080p 32F->8U (values 0..255) | 0.482 | 1.57 | 3.3x slower | 0.451 | 1.49 | 3.3x slower | 0.411 | yes |
| 1080p 8U->8U alpha=1.5 beta=10 | 0.369 | 1.96 | 5.3x slower | 0.408 | 2.01 | 4.9x slower | 0.369 | yes |
| 1080p 16S->32F | 0.496 | 0.528 | 1.1x slower | 0.553 | 0.564 | ≈ same | 0.544 | yes |
| 1080p 8UC3->32FC3 | 1.47 | 1.51 | ≈ same | 1.49 | 1.44 | ≈ same | 1.52 | yes |

## Mat::inv

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 3x3 64F LU (x10000) <sub>(ms per 10000 calls)</sub> | 1.90 | 0.680 | 2.8x faster | 1.93 | 1.34 | 1.4x faster | 1.90 | yes |
| 3x3 32F LU (x10000) <sub>(ms per 10000 calls)</sub> | 1.97 | 0.697 | 2.8x faster | 1.94 | 1.33 | 1.5x faster | 1.95 | yes |
| 6x6 64F LU (x10000) <sub>(ms per 10000 calls)</sub> | 5.25 | 3.74 | 1.4x faster | 5.26 | 4.16 | 1.3x faster | 5.20 | yes |
| 3x3 64F SVD (x10000) <sub>(ms per 10000 calls)</sub> | 12.36 | 15.31 | 1.2x slower | 13.11 | 14.35 | 1.1x slower | 11.88 | yes |

## Mat ops

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| construct 1920x1080 8UC1 (alloc) | 0.10 µs | 0.10 µs | ≈ same | 0.10 µs | 0.10 µs | ≈ same | 0.10 µs | n/a |
| clone 1080p 8UC1 | 0.153 | 0.158 | ≈ same | 0.153 | 0.154 | ≈ same | 0.141 | yes |
| copyTo with mask 1080p 8UC1 | 0.240 | 9.73 | 40.6x slower | 0.232 | 9.94 | 42.8x slower | 0.225 | yes |
| ROI 1000x600 clone (non-continuous) | 0.017 | 0.019 | 1.1x slower | 0.021 | 0.020 | ≈ same | 0.016 | yes |
| setTo Scalar 1080p 8UC3 | 0.304 | 1.85 | 6.1x slower | 0.317 | 1.88 | 5.9x slower | 0.297 | yes |
| setTo with mask 1080p 8UC1 | 0.346 | 10.40 | 30.1x slower | 0.370 | 10.28 | 27.8x slower | 0.385 | yes |
| A*B 3x3 64F (x10000) <sub>(ms per 10000 products)</sub> | 3.66 | 1.28 | 2.9x faster | 3.69 | 1.93 | 1.9x faster | 3.70 | yes |

## GaussianBlur

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U 3x3 sigma0 | 0.801 | 11.55 | 14.4x slower | 0.252 | 3.34 | 13.2x slower | 0.782 | yes |
| 1080p 8U 5x5 sigma1.1 | 1.19 | 16.32 | 13.7x slower | 0.354 | 6.83 | 19.3x slower | 1.25 | yes |
| 1080p 8U 7x7 sigma2 | 1.71 | 21.33 | 12.5x slower | 0.686 | 8.37 | 12.2x slower | 1.72 | yes |
| 1080p 8U 11x11 sigma0 | 2.74 | 31.41 | 11.5x slower | 0.845 | 12.44 | 14.7x slower | 2.74 | yes |
| 1080p 8U ksize0 sigma3 (19x19) | 5.74 | 51.47 | 9.0x slower | 1.62 | 14.90 | 9.2x slower | 5.79 | yes |
| 1080p 32F 5x5 sigma1.1 | 1.41 | 5.81 | 4.1x slower | 0.806 | 2.09 | 2.6x slower | 1.37 | yes |
| 1080p 8UC3 5x5 sigma1.1 | 3.51 | 54.45 | 15.5x slower | 1.10 | 15.24 | 13.9x slower | 3.50 | yes |

## phaseCorrelate

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 32F 256x256 + Hanning <sub>(incl. input copies)</sub> | 0.751 | 1.36 | 1.8x slower | 0.748 | 1.46 | 2.0x slower | 1.62 | yes (=OpenCV w/o IPP) |
| 32F 512x512 + Hanning <sub>(incl. input copies)</sub> | 3.12 | 6.38 | 2.0x slower | 3.40 | 6.51 | 1.9x slower | 7.51 | yes (=OpenCV w/o IPP) |
| 32F 640x480 (VGA) + Hanning <sub>(incl. input copies)</sub> | 3.74 | 7.92 | 2.1x slower | 3.80 | 8.37 | 2.2x slower | 8.86 | yes (=OpenCV w/o IPP) |
| 64F 256x256 + Hanning <sub>(incl. input copies)</sub> | 1.12 | 1.73 | 1.6x slower | 1.20 | 1.75 | 1.5x slower | 1.66 | yes (=OpenCV w/o IPP) |

## floodFill

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 4-conn floating lo=up=3 <sub>(incl. image/mask reset)</sub> | 0.353 | 1.99 | 5.6x slower | 0.377 | 1.96 | 5.2x slower | 0.352 | yes (area 31075) |
| 1080p 8-conn floating lo=up=10 (large region) <sub>(incl. image/mask reset)</sub> | 6.52 | 8.47 | 1.3x slower | 6.44 | 8.50 | 1.3x slower | 6.30 | yes (area 2056447) |
| 1080p 8-conn FIXED_RANGE lo=up=20 <sub>(incl. image/mask reset)</sub> | 0.399 | 1.98 | 5.0x slower | 0.376 | 1.98 | 5.3x slower | 0.403 | yes (area 75285) |
| 1080p 8-conn mask MASK_ONLY lo=up=8 <sub>(incl. image/mask reset)</sub> | 6.45 | 7.10 | 1.1x slower | 6.30 | 7.01 | 1.1x slower | 6.81 | yes (area 1909144) |
| 1080p 4-conn lo=up=0 (small region) <sub>(incl. image/mask reset)</sub> | 0.287 | 2.09 | 7.3x slower | 0.297 | 2.10 | 7.1x slower | 0.292 | yes (area 10) |

## bitwise

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| bitwise_not 1080p 8UC1 | 0.172 | 0.161 | 1.1x faster | 0.161 | 0.159 | ≈ same | 0.156 | yes |
| bitwise_not 1080p 8UC3 with mask | 0.947 | 11.15 | 11.8x slower | 0.920 | 10.73 | 11.7x slower | 2.46 | yes |
| bitwise_and 1080p 8UC1 | 0.242 | 0.231 | ≈ same | 0.252 | 0.234 | 1.1x faster | 0.212 | yes |
| bitwise_and 1080p 8UC3 | 0.769 | 0.735 | ≈ same | 0.761 | 0.769 | ≈ same | 0.758 | yes |
| bitwise_and 1080p 8UC1 with mask | 0.386 | 10.36 | 26.8x slower | 0.382 | 10.36 | 27.1x slower | 0.415 | yes |
| bitwise_and 1080p 8UC1 & Scalar(0x0F) | 0.179 | 6.65 | 37.2x slower | 0.157 | 6.50 | 41.5x slower | 0.169 | yes |
| bitwise_or 1080p 8UC1 | 0.227 | 0.250 | 1.1x slower | 0.229 | 0.261 | 1.1x slower | 0.223 | yes |
| bitwise_or 1080p 8UC3 | 0.740 | 0.743 | ≈ same | 0.736 | 0.734 | ≈ same | 0.723 | yes |
| bitwise_or 1080p 8UC1 \| Scalar(0x81) | 0.163 | 6.56 | 40.2x slower | 0.175 | 6.54 | 37.4x slower | 0.164 | yes |

## dilate

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| 1080p 8U 3x3 rect (default kernel) | 0.331 | 0.476 | 1.4x slower | 0.240 | 0.216 | 1.1x faster | 0.348 | yes |
| 1080p 8U 5x5 ellipse | 0.466 | 1.21 | 2.6x slower | 0.273 | 0.580 | 2.1x slower | 0.459 | yes |
| 1080p 8U 7x7 rect iterations=2 | 0.501 | 1.72 | 3.4x slower | 0.352 | 0.868 | 2.5x slower | 0.497 | yes |
| 1080p 8U 5x5 cross | 0.312 | 0.675 | 2.2x slower | 0.267 | 0.372 | 1.4x slower | 0.312 | yes |
| 1080p 32F 3x3 rect | 1.11 | 1.35 | 1.2x slower | 0.640 | 0.639 | ≈ same | 1.12 | yes |
| 1080p 32F 5x5 ellipse | 1.91 | 3.33 | 1.7x slower | 0.731 | 1.30 | 1.8x slower | 1.93 | yes |

## clone/zeros/ones

| case | OpenCV 1T | cvlite 1T | ratio 1T | OpenCV MT | cvlite MT | ratio MT | OpenCV no-IPP 1T | same output |
|---|---:|---:|---|---:|---:|---|---:|---|
| Mat::clone 1080p 8UC1 | 0.162 | 0.150 | 1.1x faster | 0.152 | 0.150 | ≈ same | 0.152 | yes |
| Mat::clone 1080p 32FC3 | 1.91 | 2.06 | 1.1x slower | 2.09 | 2.06 | ≈ same | 1.99 | yes |
| Mat::zeros 1080p 8UC1 | 0.066 | 1.67 | 25.4x slower | 0.064 | 1.66 | 26.1x slower | 0.062 | yes |
| Mat::zeros 1080p 32FC3 | 1.04 | 55.55 | 53.3x slower | 1.14 | 53.08 | 46.5x slower | 1.15 | yes |
| Mat::ones 1080p 8UC1 | 0.069 | 1.68 | 24.5x slower | 0.062 | 1.66 | 26.9x slower | 0.072 | yes |
| Mat::ones 1080p 32FC3 | 7.57 | 53.56 | 7.1x slower | 7.69 | 56.90 | 7.4x slower | 7.62 | yes |

## Run-to-run stability

Measurements whose repetitions differ by more than 15% (all values in ms):

- 1T resize / 1080p 8U LINEAR x0.5 [OpenCV]: 0.158, 0.155, 0.136
- 1T resize / 1080p 8U AREA x0.25 [OpenCV]: 1.40, 0.800, 0.810
- 1T resize / 1080p 8U NEAREST x0.5 [cvlite]: 0.448, 0.689, 0.434
- 1T resize / 1080p 8UC3 LINEAR x0.5 [cvlite]: 0.984, 1.61, 0.974
- 1T resize / 1080p 32F LINEAR x0.5 [OpenCV]: 0.720, 0.767, 0.623
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 buildOpticalFlowPyramid win21 L3 [cvlite]: 0.451, 0.421, 0.495
- 1T calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win15 L2 [cvlite]: 18.47, 20.32, 24.54
- 1T findHomography / RANSAC th=2.0 N=500 30% outliers [OpenCV]: 0.699, 0.700, 0.904
- 1T Mat::convertTo / 1080p 8U->32F x1/255 [OpenCV]: 0.517, 0.446, 0.439
- 1T Mat::inv / 3x3 64F SVD (x10000) [cvlite]: 15.96, 15.31, 13.51
- 1T Mat ops / ROI 1000x600 clone (non-continuous) [OpenCV]: 0.021, 0.017, 0.017
- 1T GaussianBlur / 1080p 32F 5x5 sigma1.1 [cvlite]: 6.17, 5.36, 5.81
- 1T phaseCorrelate / 32F 256x256 + Hanning [OpenCV]: 0.751, 0.734, 0.878
- 1T phaseCorrelate / 32F 640x480 (VGA) + Hanning [OpenCV]: 3.74, 4.26, 3.54
- 1T floodFill / 1080p 4-conn lo=up=0 (small region) [cvlite]: 2.09, 2.01, 2.91
- 1T bitwise / bitwise_not 1080p 8UC3 with mask [cvlite]: 13.32, 10.63, 11.15
- 1T bitwise / bitwise_and 1080p 8UC1 [cvlite]: 0.268, 0.231, 0.226
- 1T bitwise / bitwise_and 1080p 8UC3 [cvlite]: 0.831, 0.718, 0.735
- 1T bitwise / bitwise_and 1080p 8UC1 with mask [OpenCV]: 0.437, 0.386, 0.374
- 1T bitwise / bitwise_and 1080p 8UC1 with mask [cvlite]: 11.94, 10.36, 10.34
- 1T bitwise / bitwise_or 1080p 8UC1 [OpenCV]: 0.269, 0.227, 0.202
- 1T bitwise / bitwise_or 1080p 8UC1 | Scalar(0x81) [OpenCV]: 0.217, 0.163, 0.163
- 1T dilate / 1080p 8U 3x3 rect (default kernel) [cvlite]: 0.626, 0.476, 0.471
- 1T dilate / 1080p 8U 5x5 ellipse [cvlite]: 1.87, 1.21, 1.16
- 1T dilate / 1080p 32F 3x3 rect [OpenCV]: 1.05, 1.21, 1.11
- 1T clone/zeros/ones / Mat::zeros 1080p 8UC1 [OpenCV]: 0.067, 0.066, 0.057
- 1T clone/zeros/ones / Mat::zeros 1080p 8UC1 [cvlite]: 2.53, 1.65, 1.67
- 1T clone/zeros/ones / Mat::ones 1080p 8UC1 [OpenCV]: 0.069, 0.073, 0.056
- MT resize / 1080p 8U LINEAR x0.5 [cvlite]: 0.229, 0.254, 0.213
- MT resize / 1080p 8U LINEAR dsize 710x400 (x0.37) [OpenCV]: 0.222, 0.257, 0.234
- MT resize / 1080p 8U NEAREST x0.5 [OpenCV]: 0.082, 0.095, 0.054
- MT resize / 1080p 32F LINEAR x0.5 [OpenCV]: 0.229, 0.208, 0.199
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 [OpenCV]: 2.48, 2.11, 2.13
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 [cvlite]: 19.34, 12.62, 12.74
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 (prebuilt pyramids) [OpenCV]: 2.12, 1.61, 1.57
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win21 L3 (prebuilt pyramids) [cvlite]: 13.95, 12.10, 11.83
- MT calcOpticalFlowPyrLK / basketball 640x480 buildOpticalFlowPyramid win21 L3 [cvlite]: 0.501, 0.410, 0.436
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win15 L2 [OpenCV]: 1.81, 1.33, 1.39
- MT calcOpticalFlowPyrLK / basketball 640x480 500 pts win15 L2 [cvlite]: 9.35, 5.60, 5.58
- MT calcOpticalFlowPyrLK / basketball 640x480 1000 pts win21 L3 [OpenCV]: 4.66, 4.96, 3.99
- MT calcOpticalFlowPyrLK / basketball 640x480 1000 pts win21 L3 [cvlite]: 40.44, 25.40, 25.50
- MT calcOpticalFlowPyrLK / basketball 640x480 1000 pts win21 L3 (prebuilt pyramids) [OpenCV]: 3.95, 3.01, 3.73
- MT calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win21 L3 [OpenCV]: 8.55, 6.06, 7.23
- MT calcOpticalFlowPyrLK / graf1->3 640x480 500 pts win15 L2 [OpenCV]: 4.10, 3.40, 3.85
- MT calcOpticalFlowPyrLK / graf1->3 640x480 1000 pts win21 L3 [OpenCV]: 11.81, 12.08, 14.00
- MT findHomography / RANSAC th=2.0 N=100 30% outliers [cvlite]: 0.688, 0.685, 0.822
- MT findHomography / RANSAC th=2.0 N=2000 30% outliers [OpenCV]: 1.26, 0.974, 1.07
- MT findHomography / method 0 (least squares) N=500 inliers [OpenCV]: 0.273, 0.311, 0.334
- MT Mat::convertTo / 1080p 8U->32F x1/255 [OpenCV]: 0.524, 0.521, 0.422
- MT Mat::convertTo / 1080p 8UC3->32FC3 [OpenCV]: 1.54, 1.26, 1.49
- MT Mat::inv / 3x3 64F SVD (x10000) [OpenCV]: 13.11, 12.34, 16.43
- MT Mat::inv / 3x3 64F SVD (x10000) [cvlite]: 13.85, 14.35, 18.60
- MT Mat ops / clone 1080p 8UC1 [OpenCV]: 0.177, 0.153, 0.152
- MT Mat ops / copyTo with mask 1080p 8UC1 [OpenCV]: 0.246, 0.203, 0.232
- MT Mat ops / ROI 1000x600 clone (non-continuous) [cvlite]: 0.020, 0.019, 0.023
- MT Mat ops / setTo Scalar 1080p 8UC3 [cvlite]: 1.88, 1.86, 3.06
- MT GaussianBlur / 1080p 8U 3x3 sigma0 [OpenCV]: 0.262, 0.205, 0.252
- MT GaussianBlur / 1080p 8U 5x5 sigma1.1 [OpenCV]: 0.481, 0.342, 0.354
- MT GaussianBlur / 1080p 8U 5x5 sigma1.1 [cvlite]: 7.59, 6.83, 5.31
- MT GaussianBlur / 1080p 8U 7x7 sigma2 [OpenCV]: 0.664, 0.686, 0.811
- MT GaussianBlur / 1080p 8U 7x7 sigma2 [cvlite]: 9.80, 8.37, 6.40
- MT GaussianBlur / 1080p 8U 11x11 sigma0 [OpenCV]: 1.23, 0.839, 0.845
- MT GaussianBlur / 1080p 8U 11x11 sigma0 [cvlite]: 14.52, 8.81, 12.44
- MT GaussianBlur / 1080p 8U ksize0 sigma3 (19x19) [OpenCV]: 2.42, 1.61, 1.62
- MT GaussianBlur / 1080p 8U ksize0 sigma3 (19x19) [cvlite]: 22.56, 13.19, 14.90
- MT GaussianBlur / 1080p 32F 5x5 sigma1.1 [OpenCV]: 0.909, 0.806, 0.748
- MT GaussianBlur / 1080p 32F 5x5 sigma1.1 [cvlite]: 2.24, 1.66, 2.09
- MT GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [OpenCV]: 1.27, 1.10, 0.923
- MT GaussianBlur / 1080p 8UC3 5x5 sigma1.1 [cvlite]: 17.25, 15.24, 14.09
- MT phaseCorrelate / 32F 512x512 + Hanning [OpenCV]: 3.40, 4.54, 3.28
- MT floodFill / 1080p 8-conn floating lo=up=10 (large region) [OpenCV]: 7.37, 6.24, 6.44
- MT floodFill / 1080p 4-conn lo=up=0 (small region) [cvlite]: 1.91, 2.53, 2.10
- MT bitwise / bitwise_not 1080p 8UC3 with mask [OpenCV]: 0.913, 1.15, 0.920
- MT bitwise / bitwise_and 1080p 8UC1 & Scalar(0x0F) [OpenCV]: 0.181, 0.153, 0.157
- MT dilate / 1080p 8U 3x3 rect (default kernel) [cvlite]: 0.254, 0.197, 0.216
- MT dilate / 1080p 8U 5x5 ellipse [OpenCV]: 0.301, 0.251, 0.273
- MT dilate / 1080p 8U 7x7 rect iterations=2 [OpenCV]: 0.404, 0.322, 0.352
- MT dilate / 1080p 32F 5x5 ellipse [OpenCV]: 0.731, 0.820, 0.654
- MT clone/zeros/ones / Mat::clone 1080p 32FC3 [OpenCV]: 2.09, 1.95, 2.27
- MT clone/zeros/ones / Mat::zeros 1080p 8UC1 [OpenCV]: 0.072, 0.059, 0.064

