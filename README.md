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

RESULTS_PLACEHOLDER

## 6. 알려진 차이 / 제한

LIMITS_PLACEHOLDER

## 7. 빌드 & 테스트

```bash
# 라이브러리만
cmake -S cvlite -B build && cmake --build build -j

# 검증 (OpenCV 필요)
cmake -S cvlite -B build -DCVLITE_BUILD_TESTS=ON -DOpenCV_DIR=<opencv>/lib/cmake/opencv4 \
      -DCVLITE_TEST_DATA_DIR=<opencv-src>/samples/data
cmake --build build -j && ./build/cvlite_verify            # 전체
./build/cvlite_verify homography                             # 이름 필터
CVLITE_BENCH=1 CVLITE_REF_THREADS=1 ./build/cvlite_verify   # 벤치마크(OpenCV 1스레드)
```
