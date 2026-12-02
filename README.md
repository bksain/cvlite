# cvlite — OpenCV 의존성 없이 동일 출력을 내는 C++ 대체 구현

OpenCV 4.x에서 사용 중인 아래 함수들을 **같은 이름·같은 시그니처**로 다시 구현한 의존성 없는 C++17 라이브러리입니다.
목표는 "비슷한 결과"가 아니라 **OpenCV 4.14.0과 비트 단위로 같은 출력**입니다.

| 요청 함수 | cvlite 제공 (동일 시그니처) |
|---|---|
| `cv::resize` | NEAREST / LINEAR / CUBIC / AREA / LANCZOS4 / LINEAR_EXACT / NEAREST_EXACT, 8U·8S·16U·16S·32F·64F, 1–4ch |
| `cv::goodFeaturesToTrack` | 3개 오버로드 전부 (minEigen/Harris, mask, cornersQuality) + `cornerMinEigenVal`, `cornerHarris` |
| `cv::calcOpticalFlowPyrLK` | 모든 flag, 피라미드 입력(`std::vector<Mat>`), status/err + `buildOpticalFlowPyramid` |
| `cv::findHomography` | method 0 / **RANSAC** / LMEDS, 두 오버로드, mask, maxIters, confidence |
| `cv::Mat::convertTo` | 모든 depth 쌍, alpha/beta, in-place |
| `cv::Mat::inv()` | DECOMP_LU / CHOLESKY / SVD / EIG (+ `invert`, `solve`, `determinant`, `eigen`, `SVDecomp`) |
| `cv::Mat` | 참조 카운트, ROI, `Mat_<T>`, comma initializer, MatExpr(+,−,*,/, 비교, 비트연산), `std::vector` 래핑 |
| `cv::GaussianBlur` | 8U/16U bit-exact 고정소수점 경로 + 일반 separable 경로, 모든 border, ROI |
| `cv::phaseCorrelate` | window, response, (+ `createHanningWindow`, `dft/idft`, `mulSpectrums`) |
| `cv::floodFill` | 두 오버로드, 4/8 연결, FIXED_RANGE, MASK_ONLY, rect, 반환 면적 |
| `cv::bitwise_not/and/or` | mask, scalar 피연산자, in-place |
| `cv::dilate` | 임의 커널, anchor, iterations, border (+ `erode`, `getStructuringElement`) |
| `Mat::clone`, `Mat::zeros/ones` | OpenCV의 MatExpr 대입 의미(기존 버퍼에 쓰기)까지 동일 |

부가로 구현된 함수: `Sobel`, `Scharr`, `sepFilter2D`, `boxFilter`, `getGaussianKernel`, `pyrDown`, `copyMakeBorder`, `minMaxLoc`, `gemm`, `transpose`, `perspectiveTransform` 등.

---

## 1. 사용법 (drop-in)

기존 코드는 **한 줄도 바꾸지 않고** include 경로와 링크 대상만 바꾸면 됩니다.

```cmake
add_subdirectory(cvlite)                       # 또는 빌드된 libcvlite.a 링크
target_include_directories(app PRIVATE cvlite/compat)   # <opencv2/opencv.hpp> -> cvlite
target_link_libraries(app PRIVATE cvlite)
```

```cpp
#include <opencv2/opencv.hpp>       // compat/opencv2/opencv.hpp 가 cvlite 를 include
cv::Mat H = cv::findHomography(p0, p1, cv::RANSAC, 2.0, inliers);
cv::Mat Hinv = H.inv();
```

- 기본 네임스페이스는 `cv` 입니다. `-DCVLITE_NAMESPACE=xxx` 로 바꿀 수 있습니다(검증 테스트는 `cvl` 로 빌드해 실제 OpenCV와 한 바이너리에 링크).
- 라이브러리는 반드시 `-ffp-contract=off` 로 빌드해야 합니다(CMakeLists가 자동 설정). 컴파일러가 임의로 `a*b+c`를 FMA로 합치면 비트 동일성이 깨집니다.
- `CVLITE_NUM_THREADS` 환경변수로 내부 스레드 수 지정(결과에는 영향 없음).

## 2. 설계 판단: 어떤 방식으로 "같은 출력"을 얻을 것인가

요구사항이 "같은 출력"이므로 정확도 기준은 **OpenCV 결과와의 일치도**이고, 그 다음이 성능입니다. 검토한 후보:

| 후보 | 출력 일치도 | 성능 | 커버리지 | 판단 |
|---|---|---|---|---|
| (a) 기존 대체 라이브러리 조합 — Eigen(inv), FFTW/KissFFT/PocketFFT(DFT), stb_image_resize(resize), Simd Library, CImg | 낮음: 알고리즘·반올림·경계처리가 달라 **같은 이론이라도 출력이 다름** (예: stb 리사이즈는 필터 커널 자체가 다름, FFT 라이브러리는 twiddle/연산 순서가 달라 ULP 차이 → phaseCorrelate 부픽셀값 차이) | 높음(SIMD) | 함수별로 조각남, LK/floodFill/findHomography 동등물 없음 | 탈락 |
| (b) ARM 전용 가속 라이브러리 — carotene, KleidiCV, FastCV | 중간: OpenCV HAL로 쓰이도록 만들어졌지만 일부만 구현, x86 불가 | 매우 높음 | 일부 함수만 | 단독 사용 불가 |
| (c) 같은 이론으로 직접 클린룸 구현 | 중간: 수학적으로 같아도 고정소수점 계수(예: resize 11bit, LK 14bit), 반올림 규칙, 합산 순서가 다르면 결과가 1 LSB/ULP씩 어긋남 | 중간 | 전부 | 일치 보장 불가 |
| **(d) OpenCV 참조(scalar) 경로를 그대로 포팅 + SIMD/FMA 수치 모델링** | **최고: 비트 단위 일치 가능** | 중간(스칼라, 일부 멀티스레드) | 전부 | **채택** |

(d)를 택한 이유: OpenCV의 "출력"은 알고리즘 이론만이 아니라 (1) 고정소수점 비트 수, (2) `cvRound`(round-half-even) 등 반올림 규칙, (3) SIMD 레인 단위의 합산 순서, (4) `v_fma` 사용 여부와 컴파일러의 FMA contraction까지 포함한 결과입니다. 이 4가지를 모두 재현해야 비트 동일성이 나옵니다. 그래서 OpenCV 4.14 소스(Apache-2.0)의 일반 경로를 포팅하고, SIMD 경로가 결과를 바꾸는 지점(레인 분할, FMA)은 명시적으로 모델링했습니다. 라이선스 고지는 `NOTICE` 참고.

## 3. 함수별 알고리즘(이론)과 OpenCV가 그것을 쓰는 이유 / 대안 비교

| 함수 | OpenCV(=cvlite)가 쓰는 이론 | 왜 이 이론인가 | 검토 대안과 트레이드오프 |
|---|---|---|---|
| resize LINEAR (8U) | 쌍선형 보간, 계수 11bit 고정소수점(`INTER_RESIZE_COEF_BITS`), 정수 누산 후 반올림 시프트 | 정수 SIMD로 빠르고 플랫폼 독립 결과 | float 쌍선형: 더 정확하지만 결과가 다름 / 안티앨리어싱 필터(Pillow): 축소 품질↑, 다른 결과 |
| resize AREA | 축소 시 픽셀 면적 가중 평균(정수배는 fast box) | 축소 시 aliasing 최소, 정확한 면적 적분 | Gaussian pre-filter + 샘플링: 더 부드럽지만 비용↑ |
| GaussianBlur (8U) | 분리형(separable) 1D 커널 2회, **bit-exact 고정소수점**(커널 Q8.8, softfloat로 생성) | 플랫폼 무관 동일 결과(OpenCV 4.x 설계 목표) | 재귀 가우시안(Deriche, Young–van Vliet): σ 무관 O(1)이나 근사 / 3-pass box: 빠르나 근사 / FFT: 큰 σ에 유리 |
| dilate | 사각형 커널은 행/열 분리 max, 그 외는 커널 좌표 리스트 max | max는 결합법칙 성립 → 정확, 분리로 O(k) | van Herk/Gil–Werman: 커널 크기 무관 O(1)/px (결과 동일, 큰 커널에서 빠름) |
| goodFeaturesToTrack | Shi–Tomasi: 구조 텐서 M의 최소 고유값 λ_min = (a+c)/2 − √(((a−c)/2)² + b²), 3×3 NMS, quality 임계, minDistance 그리드 | λ_min은 두 방향 모두 강한 기울기 → 추적 안정성(Shi & Tomasi 1994)과 직접 연결 | Harris(det−k·tr²): k 의존, 같은 함수 옵션 / FAST: 빠르나 추적 안정성 지표 아님 |
| calcOpticalFlowPyrLK | Bouguet 피라미드 LK: 이미지 피라미드 coarse-to-fine, 패치 Gauss–Newton 반복, Scharr 미분, 14bit 고정소수점 쌍선형 보간 | 큰 변위를 피라미드로, 서브픽셀은 반복으로; Hessian을 이전 영상에서 1회 계산(역방향 형태)해 빠름 | Inverse-compositional LK(Baker–Matthews): 이론적으로 동등·빠름 / DIS·Farneback: dense, 다른 출력 |
| findHomography RANSAC | 4점 최소 샘플 + Hartley 정규화 DLT(9×9 LᵀL의 최소 고유벡터, Jacobi), 재투영오차 임계(th=2.0), 적응적 반복수 N=log(1−p)/log(1−wⁿ), 인라이어로 재추정 후 LM 10회 정제 | 이상치에 강건 + 최종 기하오차 최소화 | LMedS: 임계 불필요하나 이상치 50% 한계 / MAGSAC++(USAC): 정확도↑, 결과 다름 / RHO: 빠름 |
| phaseCorrelate | Kuglin–Hines 위상상관: 정규화 교차파워스펙트럼의 역DFT 피크 + 5×5 가중 중심(부픽셀), Hanning 창 | 평행이동에 대한 최적 상관(조명 불변), 창으로 누설 억제 | Guizar-Sicairos 업샘플 DFT: 부픽셀 정확도↑ 비용↑ / sinc fitting(Foroosh) |
| floodFill | 스캔라인(span) 시드 채움, floating/fixed range | 메모리 접근이 연속 → BFS보다 빠름 | 4/8 BFS: 단순하나 느림 / union-find 연결성분: 전체 라벨링 필요 |
| Mat::inv | n≤3 여인수(closed form), n>3 부분 피벗 LU / SVD / Cholesky | 소행렬은 분기 없는 공식이 가장 빠르고 정확 | QR: 안정적이나 느림 / SVD: 특이행렬에 강건(옵션 제공) |
| convertTo | saturate_cast + cvRound(round-half-even), 스케일 시 float/double 작업타입 | 오버플로 방지·편향 없는 반올림 | round-half-up: 통계적 편향 |

## 4. 수치 동일성을 위해 재현한 OpenCV 세부사항

- **FMA 모델**: OpenCV의 SIMD 코드(`v_fma`, `v_muladd`)와 CPU-dispatch(AVX2/AVX-512) 파일 안의 스칼라 식은 GCC가 FMA로 합칩니다. 예를 들어 3×3 행렬곱 `a0*b0 + a1*b1 + a2*b2`는 `fma(a2,b2, fma(a0,b0, a1*b1))`로 계산됨을 20000/20000 실험으로 확인했습니다. `CVLITE_FMA`(x86-64/AArch64 기본 1)로 FMA 사용 지점을 명시적으로 재현합니다.
- **SIMD 레인 분할**: Harris 응답처럼 SIMD 부분(float)과 스칼라 꼬리(double)의 식이 다른 곳은 같은 경계에서 나눕니다.
- **반올림**: `cvRound`는 x86에서 `cvtsd2si`(round-half-even, 오버플로 시 INT_MIN)와 동일 명령으로 구현.
- **RNG**: RANSAC의 `cv::RNG`(multiply-with-carry, 계수 4164903690) 시퀀스와 샘플 검사(공선성, 방향 일관성)를 그대로 재현 → 인라이어 마스크까지 동일.
- **부수효과까지 재현**: `phaseCorrelate`는 패딩이 필요 없으면 입력 배열에 창을 in-place로 곱합니다(OpenCV 동작). MatExpr 대입은 크기·타입이 같으면 기존 버퍼(ROI 포함)에 씁니다.

## 5. 검증 결과

`tests/`의 `cvlite_verify`는 실제 OpenCV 4.14.0과 cvlite를 한 바이너리에 링크해(네임스페이스 `cv` vs `cvl`) 같은 입력(OpenCV samples/data 실영상 + 합성영상, ROI/비연속 메모리, 모든 파라미터 조합)으로 출력을 원소 단위 비교합니다.

전체 원시 결과: `docs/verification_x86_64.txt`, `docs/verification_arm64_clang_carotene.txt`.

### 5.1 x86-64 (기준: OpenCV 4.14.0, AVX2/AVX-512 dispatch, Intel IPP 켜짐) — **29,037 케이스, 실패 0**

| 함수 | 케이스 | 비트 동일 | 비고 |
|---|---:|---:|---|
| Mat / clone / zeros / ones / ROI / MatExpr / copyTo / setTo | 106 | 106 | |
| Mat::convertTo (7×7 depth × 8 scale × 연속/ROI/소형 × 1·3ch + in-place) | 2,368 | 2,368 | |
| bitwise_not / and / or (mask, scalar, ROI, in-place) | 152 | 152 | |
| Mat::inv / invert (LU, Cholesky, SVD, EIG, 특이행렬, 반환값) | 372 | 372 | |
| GaussianBlur (모든 border, ROI, in-place, 8U/16U/16S/32F/64F, 1MPix 초과 타일링) | 1,466 | 1,466 | |
| dilate / erode / getStructuringElement | 3,995 | 3,995 | |
| floodFill (이미지·마스크·면적·rect 모두 비교) | 2,260 | 2,260 | |
| goodFeaturesToTrack (+cornerMinEigenVal / cornerHarris) | 421 | 421 | 코너 좌표·순서까지 동일 |
| calcOpticalFlowPyrLK (nextPts / status / err) + buildOpticalFlowPyramid | 161 | 161 | |
| findHomography RANSAC th=2.0 (H, inlier mask) | 182 | 182 | 그 외 threshold·LMEDS·method 0 포함 총 412 전부 동일 |
| phaseCorrelate (IPP off) | 480 | 480 | |
| resize (IPP를 타지 않는 경로) | 4,440 | 4,440 | |
| **end-to-end 파이프라인** (resize→GaussianBlur→GFTT→LK→RANSAC(2.0)→inv, phaseCorrelate, floodFill→dilate→bitwise; 4개 실영상 쌍 × 2) | 152 | 148 | 4건 = IPP 켜진 phaseCorrelate (최대 8.8e-4 px) |

IPP 때문에 비트 동일이 불가능한 항목(OpenCV가 x86에서만 Intel IPP(비공개 바이너리)로 보내는 경우; `cv::ipp::setUseIPP(false)` 하면 전부 비트 동일):
`resize` CUBIC/LANCZOS4 전 타입 및 16U/16S/32F/64F LINEAR (최대 1 LSB / 32F 1e-5), `dft` (32F 최대 9e-5), `phaseCorrelate` (최대 4.7e-6 px, 파이프라인 최악 8.8e-4 px), 일부 `Sobel/Scharr` 8U→16S·32F 조합 (최대 1 LSB).

### 5.2 AArch64 (QEMU, clang 18 = NDK r27 컴파일러, NEON + carotene HAL; KleidiCV 없음)

| 함수 | 케이스 | 비트 동일 | 원인 |
|---|---:|---:|---|
| Mat 계열, convertTo, bitwise, clone/zeros/ones | 2,626 | 2,626 | |
| GaussianBlur | 1,466 | 1,466 | |
| floodFill | 2,260 | 2,260 | |
| goodFeaturesToTrack (좌표) | 81 | 81 | |
| calcOpticalFlowPyrLK nextPts/status/err | 147 | 147 | |
| inv / LU / SVD / eigen / determinant | 504 | 504 | |
| dft / phaseCorrelate | 1,000+ | 전부 | |
| pyrDown, sepFilter2D, boxFilter, cornerMinEigenVal | | 전부 | |
| dilate / erode | 3,035 | 3,011 | 24건 = BORDER_WRAP: x86 OpenCV는 예외, ARM carotene HAL은 처리 |
| resize | 4,982 | 4,371 | 8U LINEAR는 carotene의 별도 구현(최대 3 LSB), 32F 등은 SIMD 에뮬레이션부의 FMA 차이 |
| findHomography H (mask는 전부 동일) | 207 | 37 | ARM용 행렬연산(LM 정제) FMA 패턴 미모델링, 상대오차 ~1e-6 |
| cornerHarris | 80 | 0 | 동일 원인(FMA), 최대 7e-7 |

**발견 사항**: ARM의 OpenCV는 clang 기본값(`-ffp-contract=on`)으로 `a*b+c`를 FMA로 합쳐 컴파일됩니다. cvlite도 ARM에서 `-DCVLITE_FP_CONTRACT=on`으로 빌드해야 하며, 이것만으로 불일치가 2,145 → 699건으로 줄었습니다(위 표). 또한 **OpenCV 자체도 x86과 ARM의 float 결과가 서로 다릅니다** — "같은 출력"은 대상 플랫폼별로 정의해야 합니다.

### 5.3 공식 OpenCV 4.14.0 Android SDK (arm64-v8a, KleidiCV 26.03 + carotene, NDK r27c clang 18.0.3)

SDK의 정적 라이브러리와 cvlite를 같은 NDK clang으로 정적 링크한 안드로이드 바이너리를 `qemu-aarch64`(cortex-a76 / max CPU 모델, 결과 동일)로 실행. 빌드: `tests/android_build.sh` (실기기에서도 `adb`로 그대로 실행 가능). 원시 결과: `docs/verification_android_sdk_arm64.txt`. **29,016 케이스 중 898건 불일치.**

| 함수 | 케이스 | 비트 동일 | Android에서만 다른 이유 |
|---|---:|---:|---|
| Mat, clone, zeros/ones, convertTo, bitwise | 2,626 | 2,626 | — |
| floodFill | 2,260 | 2,260 | — |
| inv / LU / SVD / eigen, dft, phaseCorrelate | 1,500+ | 전부 | — |
| goodFeaturesToTrack (좌표) | 81 | 81 | — |
| findHomography inlier mask | 207 | 207 | (H는 ~1e-6 상대오차, FMA 패턴) |
| GaussianBlur | 1,466 | 1,464 | KleidiCV `gaussian_blur`: 8U 11×11 σ=0 REPLICATE에서 ±1 |
| resize | 4,982 | 4,313 | KleidiCV `resize`: **fx/fy를 지정하고 dsize가 반올림되는 경우(예: 83×57, fx=0.5) KleidiCV는 스케일을 크기 비(83/42)로 다시 계산** → 거의 모든 픽셀이 다름(최대 139). 짝수 크기는 동일. 일부 8U LINEAR ±1, 32F ×2 ~1.8e-7. 또한 Android SDK는 `resize` 16UC4 LINEAR에서 assertion 예외 |
| **calcOpticalFlowPyrLK** | 49 + 88 랜덤 | **전부** | KleidiCV 호환 모드(아래)로 **비트 동일** (이전: 49 중 2) |

**결론**: 같은 OpenCV 4.14라도 **안드로이드(KleidiCV) 결과 ≠ x86/일반 OpenCV 결과**입니다(resize, LK, 일부 GaussianBlur).

#### calcOpticalFlowPyrLK — KleidiCV 호환 모드 (Android arm64 기본값)
Android OpenCV는 LK의 레벨별 반복(`cv_hal_LKOpticalFlowLevel`)과 Scharr 미분(`cv_hal_ScharrDeriv`)을 KleidiCV로 보냅니다. cvlite는 KleidiCV 26.03 소스(OpenCV가 고정한 MD5 `b85a745b…` 확인)를 포팅해 동일하게 계산합니다.
- KleidiCV LK는 OpenCV LK와 **수치적으로 다른 구현**입니다: G·b를 float가 아닌 **int32 SIMD 레인**으로 누적(정확)한 뒤 레인별 float 변환·pairwise 합산, 보간 가중치는 `rintf`, `det = fma(xx,yy,-xy²)` 등 FMA 위치가 다름(SDK 바이너리 역어셈블로 확인), 실패점의 err/status 처리도 다름.
- 레인 배치가 CPU에 따라 다릅니다: NEON(8픽셀 블록, lane=k&3, 마스크된 4픽셀 꼬리) / **SVE2**(VL/16 픽셀 청크, lane=k/2). KleidiCV처럼 런타임에 `HWCAP2_SVE2`와 벡터 길이로 선택합니다.
- Scharr 미분은 KleidiCV가 영상 바깥 1픽셀 링(피라미드 border)을 실제로 읽음 → ROI 입력에서 OpenCV 일반 경로와 달라지는 점까지 재현.
- 검증: 기본 49케이스 + 랜덤 88구성(win 3–41, 1/3/4채널, 레벨 0–5, 종료조건/flag 조합, 영상 밖으로 나가는 점) + 소형 윈도우 63구성(행 폭 W=3…36: 스칼라 경로/4픽셀 블록/마스크 꼬리/SVE2 부분 청크) × CPU 3종(Cortex-A76 NEON, SVE2-128, SVE2-512) **전부 비트 동일**(615케이스). x86(일반 경로)도 615케이스 전부 동일.
- 매크로 `CVLITE_LK_KLEIDICV` (Android arm64 기본 1, 그 외 0). KleidiCV 없이 빌드한 OpenCV를 쓰는 ARM 앱이면 0으로 빌드하세요.

### 5.4 성능 (x86-64, OpenCV 4.14 = SIMD+IPP+4스레드 vs cvlite)

전체 표(87케이스, 함수별 상세·µs/point 포함): `docs/benchmark_x86_64.md` — `tests/bench_run.sh` + `tests/bench_report.py`로 재현. 모든 케이스에서 출력 동일 여부를 함께 검사(전부 동일).

| 함수 | 1스레드 (cvlite/OpenCV) | 기본 스레드 | OpenCV IPP 끔 대비 (1스레드) |
|---|---|---|---|
| resize | 1.1x 느림 | 2.8x 느림 | 1.1x 느림 |
| goodFeaturesToTrack | 1.5x 느림 | 1.3x 느림 | 1.5x 느림 |
| **calcOpticalFlowPyrLK** | **2.0x 느림** (≈26 vs 13 µs/점, win21, 3레벨) | 2.5x 느림 | 2.0x 느림 |
| findHomography (RANSAC) | 동일 | 동일 | 동일 |
| Mat::convertTo | 2.0x 느림 | 2.0x 느림 | 2.0x 느림 |
| Mat::inv | 1.8x 빠름 | 1.2x 빠름 | 1.9x 빠름 |
| Mat 연산 | 2.4x 느림 | 2.6x 느림 | 2.5x 느림 |
| GaussianBlur | 10.3x 느림 | 10.1x 느림 | 10.4x 느림 |
| phaseCorrelate | 1.9x 느림 | 1.8x 느림 | 1.1x 빠름 |
| floodFill | 동일 | 1.1x 느림 | 동일 |
| bitwise_not/and/or | 1.9x 느림 | 1.9x 느림 | 1.7x 느림 |
| dilate | 1.6x 느림 | 1.3x 느림 | 1.6x 느림 |
| clone / zeros / ones | 1.4x 빠름 | 1.5x 빠름 | 1.4x 빠름 |

해석: cvlite는 SIMD 인트린식 없는 스칼라 C++(컴파일러 자동 벡터화만)입니다. 연산량이 큰 필터 계열(GaussianBlur 8U는 OpenCV가 16bit 고정소수점을 SIMD로 처리)이 가장 크게 느리고, 메모리 대역폭이 지배하는 연산·소형 행렬(inv)·RANSAC은 동급 이상입니다. 결과를 바꾸지 않는 SIMD화(같은 연산 순서/레인 구조 유지)로 격차를 줄일 수 있습니다. 안드로이드 기기 속도는 `BENCH=1 tests/android_build.sh`로 만든 `cvlite_bench`를 `adb`로 실행해 측정해야 합니다(QEMU 시간은 무의미).

## 6. 알려진 차이 / 제한

- **Intel IPP 경로(x86 전용)**: 위 5.1의 항목은 IPP가 비공개라 비트 재현 불가(오차 범위 명시). ARM/IPP 미사용 빌드에서는 해당 없음.
- **ARM/Android**: (1) SIMD 인트린식을 에뮬레이션하는 일부 지점이 `-ffp-contract=on`에서 합쳐짐(Harris, 일부 Sobel/resize float, findHomography H의 1e-6 수준), (2) carotene 고유 구현(WRAP 모폴로지), (3) KleidiCV가 가로채는 resize/LK/GaussianBlur(5.3절).
- **스레드 분할 의존성**: OpenCV GaussianBlur 등은 1MPix 초과 시 스레드 수에 따라 타일 경계가 정해지며 cvlite는 CPU affinity로 같은 값을 계산합니다. 앱에서 `cv::setNumThreads`를 바꿨다면 `CVLITE_NUM_THREADS`도 맞춰야 합니다.
- 미구현: `findHomography`의 `RHO`, 3채널 초과 일부 경로, `Mat` 3차원 이상, `UMat`.
- `solve(..., DECOMP_NORMAL)`은 최대 20 ULP 차이(일반 gemm 경로 미세 차이).

## 7. 빌드 & 테스트

```bash
# 라이브러리만
cmake -S cvlite -B build && cmake --build build -j

# ARM/Android 대상 빌드: clang(NDK)과 같은 FP contraction 사용
cmake -S cvlite -B build-arm -DCMAKE_TOOLCHAIN_FILE=<ndk>/build/cmake/android.toolchain.cmake \
      -DANDROID_ABI=arm64-v8a -DCVLITE_FP_CONTRACT=on

# 검증 (OpenCV 필요)
cmake -S cvlite -B build -DCVLITE_BUILD_TESTS=ON -DOpenCV_DIR=<opencv>/lib/cmake/opencv4 \
      -DCVLITE_TEST_DATA_DIR=<opencv-src>/samples/data
cmake --build build -j && ./build/cvlite_verify            # 전체
./build/cvlite_verify homography                             # 이름 필터
CVLITE_BENCH=1 CVLITE_REF_THREADS=1 ./build/cvlite_verify   # 벤치마크(OpenCV 1스레드)
```
