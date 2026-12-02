# cvlite 인수인계 문서 (다음 세션에 그대로 붙여넣기용)

## 0. 작업 원칙 (가장 중요)
1. **코드 가독성 우선.** 사용자가 읽고 이해할 수 있는 알고리즘과 코드가 목표다. SIMD 인트린식(NEON/AVX 직접 작성)이나 난해한 최적화는 사용자가 명시적으로 요청할 때만 한다.
2. **출력은 OpenCV 4.14.0과 비트 단위 동일**을 유지한다. 리팩터링을 포함한 모든 변경 후 `cvlite_verify`(x86)와 안드로이드 LK 테스트를 다시 돌려 실패 0을 확인한다.
3. 1과 2가 충돌하는 곳(아래 4절의 FMA·레인 순서 재현)은 **동일성에 필수라서 남겨 둔다.** 대신 이름 있는 헬퍼 함수와 주석으로 "왜 이렇게 계산하는지"를 드러낸다.
4. 이론이나 설계를 선택할 때는 후보를 비교하고(정확도 = OpenCV와의 일치도, 성능, 가독성) 이유를 설명한다. 사용자는 컴퓨터 비전 박사다.

## 1. 목표와 현재 상태
- **목표**: C++ 코드가 쓰는 OpenCV 함수를 의존성 없는 자체 구현(`cvlite`)으로 바꾸되, 출력이 OpenCV와 같아야 한다.
- **저장소**: `bksain/cvlite` (`main` 브랜치, 저장소 루트가 라이브러리). 개발 이력의 원본은 `bksain/ss-iqa-agent`의 `ccr-a24afd56-je6dnz` 브랜치 `cvlite/` 디렉터리다.
- **사용법**: 기존 코드는 그대로 두고 include 경로를 `cvlite/compat`으로 바꾸면 된다. `#include <opencv2/opencv.hpp>`가 cvlite를 가리킨다. 기본 네임스페이스는 `cv`다.

| 함수 | x86 OpenCV와 동일 | 공식 Android SDK(arm64)와 동일 |
|---|---|---|
| `Mat`, `clone`, `zeros/ones`, `convertTo`, `bitwise_not/and/or`, `inv` | 전부 | 전부 |
| `calcOpticalFlowPyrLK` (가장 중요) | 전부 (615케이스) | 전부 (615케이스 × CPU 3종) |
| `goodFeaturesToTrack`, `floodFill`, `dilate`, `phaseCorrelate` | 전부 | 전부 (dilate의 BORDER_WRAP 24건 제외*) |
| `findHomography` RANSAC (th=2.0) | H·inlier mask 전부 | mask 전부, H는 ~1e-6 상대오차 |
| `GaussianBlur` | 전부 | 1464/1466 (8U 11×11 σ=0 REPLICATE에서 ±1) |
| `resize` | IPP 미사용 경로 전부 | 4313/4982 (KleidiCV가 fx/fy 스케일을 다르게 해석) |

\* x86 OpenCV는 WRAP에서 예외를 던지고, 안드로이드의 carotene HAL은 처리한다.

- **x86 전체 검증**: 29,470케이스, 실패 0.
- **예외(x86에서 IPP가 켜진 경우)**: OpenCV가 일부 `resize`/`dft`/`phaseCorrelate`/`Sobel`을 비공개 Intel IPP로 보낸다. 이 경우는 재현할 수 없다(최대 1 LSB, phaseCorrelate 최대 8.8e-4 px). IPP를 끄면 동일하다.

**속도** (x86, cvlite ÷ OpenCV, 1스레드): resize 1.1배 느림, GFTT 1.5배 느림, **LK 2.0배 느림**(점당 26µs vs 13µs), findHomography 동일, convertTo 2.0배 느림, inv 1.8배 빠름, GaussianBlur 10.3배 느림, phaseCorrelate 1.9배 느림(IPP를 끈 OpenCV 대비 1.1배 빠름), floodFill 동일, bitwise 1.9배 느림, dilate 1.6배 느림, clone/zeros/ones 1.4배 빠름. 상세 표는 `docs/benchmark_x86_64.md`에 있다.

## 2. 파일 구조
| 파일 | 내용 | 줄 수 |
|---|---|---|
| `include/cvlite/core.hpp` | Mat, Mat_, MatExpr, InputArray, Point/Size/Rect/Scalar, saturate_cast, cvRound | 1117 |
| `include/cvlite/imgproc.hpp`, `video.hpp`, `calib3d.hpp` | OpenCV와 같은 시그니처의 선언 | 짧음 |
| `include/cvlite/private.hpp` | FMA 모델(`CVLITE_FMA`, `detail::simd_fma`) | 76 |
| `include/cvlite/detail_filter.hpp` | border·ROI 처리, `parallelFor` | 102 |
| `src/core.cpp` | Mat 메모리/ROI, copyTo/setTo, convertTo, bitwise, 산술, gemm | 1437 |
| `src/resize.cpp` | resize (모든 보간) | 1072 |
| `src/filter.cpp` | GaussianBlur, sepFilter2D, Sobel, Scharr, boxFilter | 1581 |
| `src/morph.cpp` | dilate, erode, getStructuringElement | 214 |
| `src/floodfill.cpp` | floodFill | 446 |
| `src/featureselect.cpp` | goodFeaturesToTrack, cornerMinEigenVal, cornerHarris | 296 |
| `src/pyramids.cpp` | pyrDown | 249 |
| `src/lkpyramid.cpp` | buildOpticalFlowPyramid, calcOpticalFlowPyrLK (OpenCV 경로 + KleidiCV 경로) | 974 |
| `src/lapack.cpp` | invert/solve/eigen/SVD (inv의 본체) | 1116 |
| `src/fundam.cpp` | findHomography (RANSAC/LMEDS/0) | 812 |
| `src/dxt.cpp`, `src/phasecorr.cpp` | DFT, phaseCorrelate, createHanningWindow | 1431 / 457 |
| `tests/` | 검증(`test_*.cpp`, `main.cpp`), 벤치(`bench.cpp`), 안드로이드 빌드(`android_build.sh`) | |
| `docs/` | 플랫폼별 검증 결과, 벤치 보고서 | |
| `README.md`, `NOTICE` | 설계·결과 설명, Apache-2.0 출처 고지(OpenCV·KleidiCV 포팅) | |

## 3. 알고리즘 한눈에 (쉬운 설명)

**resize**
- LINEAR(8U): 출력 픽셀마다 원본의 2×2 이웃을 거리 비율로 섞는다. 가중치는 11비트 정수(×2048)로 바꿔 정수로 계산한 뒤 반올림해 되돌린다.
- AREA: 축소할 때 출력 픽셀이 덮는 원본 영역의 평균을 낸다. 정수배면 블록 평균이다.
- CUBIC/LANCZOS4: 4×4 / 8×8 이웃에 커널 가중치를 곱해 더한다.

**GaussianBlur**
- 2D 가우시안을 가로 1D와 세로 1D로 나눠 두 번 적용한다(separable).
- 8U는 커널을 8.8 고정소수점으로 만들어 정수로 계산한다. OpenCV가 플랫폼 무관하게 같은 결과를 내려고 쓰는 방식이다.
- 다른 타입은 float 커널을 쓴다.

**dilate**
- 커널이 덮는 이웃의 최댓값을 취한다. 사각형 커널은 가로 max 다음 세로 max로 나눠 계산한다.

**floodFill**
- 시드에서 시작해, 조건(이웃 값과의 차이가 lo/up 이내)을 만족하는 연결 픽셀을 가로 구간(span) 단위로 칠한다(스캔라인 방식).

**goodFeaturesToTrack (Shi–Tomasi)**
1. Sobel로 Ix, Iy를 구하고, 각 픽셀 주변 blockSize 창에서 구조 텐서 M = [ΣIx², ΣIxIy; ΣIxIy, ΣIy²]를 만든다.
2. 작은 고유값 λmin = (a+c)/2 − √(((a−c)/2)² + b²)을 코너 점수로 쓴다.
3. 최댓값 × qualityLevel 미만은 버리고, 3×3 지역 최대만 남긴다.
4. 점수순으로 정렬한 뒤, 이미 뽑힌 점과 minDistance 이내면 버린다.

**calcOpticalFlowPyrLK (Bouguet 피라미드 LK)** — 가장 중요
```
피라미드: 영상을 1/2씩 줄여 maxLevel 단계를 만든다 (pyrDown)
가장 작은 레벨부터:
  각 점 p에 대해:
    이전 영상에서 p 주변 winSize 창을 서브픽셀로 샘플링 (14비트 정수 쌍선형 보간)
    창 안의 Scharr 미분으로 G = [ΣIx², ΣIxIy; ΣIxIy, ΣIy²] 계산
    G의 최소 고유값이 너무 작으면 실패 (텍스처 부족)
    반복 (최대 maxCount번):
      다음 영상에서 현재 추정 위치의 창을 샘플링
      b = [Σ diff·Ix, Σ diff·Iy]     (diff = 다음 창 − 이전 창)
      δ = G⁻¹ b ;  위치 += δ
      |δ|² < ε² 이면 종료, 진동하면 절반만 되돌리고 종료
  다음(더 큰) 레벨로 위치 ×2 해서 넘김
```

**findHomography (RANSAC, th=2.0)**
1. 대응점 4쌍을 무작위로 뽑는다. OpenCV와 같은 RNG 시드를 써서 같은 샘플이 나온다.
2. 정규화 DLT로 H를 구한다(9×9 LᵀL의 최소 고유벡터, Jacobi 고유분해).
3. 재투영 오차 < 2.0인 점을 inlier로 센다.
4. inlier 비율로 필요한 반복 수 N = log(1−p)/log(1−w⁴)를 줄여 간다.
5. 최고 모델의 inlier로 H를 다시 구하고, Levenberg–Marquardt로 10회 정제한다.

**phaseCorrelate**
- 두 영상의 FFT로 정규화 교차파워스펙트럼 F₁F₂*/|F₁F₂*|을 만들고 역FFT한다.
- 피크 위치 주변 5×5의 가중 중심을 서브픽셀 이동량으로 쓴다. Hanning 창은 선택 사항이다.

**Mat::inv**
- 3×3 이하는 여인수 공식(행렬식으로 나눔)을 쓴다. 그보다 크면 부분 피벗 LU를 쓰고, SVD/Cholesky는 옵션이다.

**convertTo**
- `dst = saturate(src·alpha + beta)`. 반올림은 round-half-to-even이고, 범위를 넘으면 잘라낸다.

**bitwise / clone / zeros / ones**
- 바이트 단위 연산과 메모리 복사·채우기다.

## 4. "왜 코드가 단순하지 않은가" — 비트 동일성을 위한 장치 (쉽게)
같은 수식이라도 OpenCV와 똑같은 비트를 내려면 다음까지 맞춰야 한다.

1. **고정소수점**: 가중치를 정수(예: ×16384)로 바꿔 정수 연산한다. 비트 수가 다르면 결과가 1씩 달라진다.
2. **반올림 규칙**: `cvRound`는 0.5를 짝수 쪽으로 반올림한다(2.5→2, 3.5→4).
3. **FMA**: `a*b+c`를 한 번에 반올림하는 CPU 명령이다. 따로 계산할 때와 마지막 비트가 다르다.
   - OpenCV는 x86 AVX2와 ARM에서 특정 지점에만 FMA를 쓴다. cvlite는 그 지점만 `detail::simd_fma`로 명시하고, 나머지는 컴파일러가 임의로 합치지 못하게 `-ffp-contract=off`로 빌드한다.
   - ARM(clang/NDK)에서는 `-DCVLITE_FP_CONTRACT=on`을 쓴다.
4. **SIMD 레인 순서**: float 덧셈은 순서에 따라 결과가 달라진다. OpenCV는 4개(또는 8개) 레인에 나눠 더한 뒤 합친다. cvlite는 그 레인 배열을 그대로 재현한다(예: LK의 `qA11[4]`, `qb0[4]`).
5. **HAL 교체(안드로이드)**: 안드로이드 OpenCV는 일부 함수를 Arm KleidiCV로 바꿔 실행한다. LK가 그렇다(`cv_hal_LKOpticalFlowLevel`, `cv_hal_ScharrDeriv`).
   - KleidiCV LK는 정수(int32) 레인으로 누적하고, `rintf`로 가중치를 만들며, FMA 위치가 다르다.
   - cvlite의 `lkpyramid.cpp`에 있는 `kcv` 네임스페이스가 그 포팅이다. 안드로이드 arm64에서는 자동으로 켜지고(`CVLITE_LK_KLEIDICV`), NEON/SVE2 경로를 실행 시점에 고른다.
6. **Intel IPP(x86 전용)**: 비공개 바이너리라 재현할 수 없다. 차이 범위만 문서화했다.

## 5. 새 세션에서 처음부터 빌드·검증하는 법

**(1) 기준 OpenCV 4.14.0 빌드 (x86)** — cvlite 저장소와 같은 상위 폴더에서
```bash
git clone https://github.com/bksain/cvlite
git clone --depth 1 -b 4.14.0 https://github.com/opencv/opencv.git opencv-src
cmake -S opencv-src -B opencv-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/opencv-install \
  -DBUILD_LIST=core,imgproc,imgcodecs,video,calib3d -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF \
  -DWITH_IPP=ON -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON -DWITH_TIFF=OFF -DWITH_WEBP=OFF \
  -DWITH_OPENEXR=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_FFMPEG=OFF -DWITH_GTK=OFF
make -C opencv-build -j4 install          # 약 15분
```

**(2) cvlite 검증과 벤치**
```bash
cd cvlite
cmake -S . -B build -DCVLITE_BUILD_TESTS=ON -DOpenCV_DIR=$PWD/../opencv-install/lib/cmake/opencv4 \
      -DCVLITE_TEST_DATA_DIR=$PWD/../opencv-src/samples/data
make -C build -j4 cvlite_verify cvlite_bench
./build/cvlite_verify            # 전체 (기대값: failures=0)
./build/cvlite_verify lk         # 이름 필터 (lk, resize, homography, ...)
tests/bench_run.sh build/cvlite_bench runs 3 && python3 tests/bench_report.py runs
```

**(3) 안드로이드 검증 (QEMU, 폰 없이)**
- 필요한 네트워크 허용 호스트: `dl.google.com`(NDK), `gitlab.arm.com`(KleidiCV 소스, 분석용). GitHub는 기본으로 허용된다.
- 준비물:
  - NDK r27c: `https://dl.google.com/android/repository/android-ndk-r27c-linux.zip`
  - OpenCV Android SDK: `https://github.com/opencv/opencv/releases/download/4.14.0/opencv-4.14.0-android-sdk.zip`
  - QEMU: `apt-get install qemu-user-static`
- NDK는 심볼릭 링크가 있으니 `unzip`으로 푼다(Python zipfile은 안 됨).
```bash
NDK=.../android-ndk-r27c SDK=.../OpenCV-android-sdk/sdk/native DATA=.../samples/data OUT=build-android \
  tests/android_build.sh                   # BENCH=1 이면 cvlite_bench도 만든다
QEMU_CPU=cortex-a76 qemu-aarch64-static build-android/cvlite_verify lk                       # NEON
QEMU_CPU=max,sve-default-vector-length=16 qemu-aarch64-static build-android/cvlite_verify lk # SVE2 (폰과 같은 128비트)
```
- 실기기 속도는 `adb push`로 `cvlite_bench`를 실행해서 잰다. QEMU에서 잰 시간은 의미가 없다.

## 6. 설정 옵션
| 옵션 | 기본값 | 의미 |
|---|---|---|
| `CVLITE_NAMESPACE` (CMake) | `cv` | 네임스페이스. 테스트는 `cvl`로 빌드해 OpenCV와 같이 링크한다 |
| `CVLITE_FP_CONTRACT` (CMake) | `off` | ARM/NDK clang 대상이면 `on` |
| `CVLITE_X86_FMA` (CMake) | ON | x86에서 `-mavx2 -mfma` (Haswell/Zen 이상 필요) |
| `CVLITE_FMA` (매크로) | x86-64·AArch64에서 1 | OpenCV SIMD의 FMA 지점 재현 |
| `CVLITE_LK_KLEIDICV` (매크로) | Android arm64에서 1 | LK를 KleidiCV 방식으로 계산. KleidiCV 없이 빌드한 OpenCV와 맞추려면 0 |
| `CVLITE_NUM_THREADS` (환경변수) | CPU 수 | 내부 스레드 수. 결과에는 영향 없음 |

## 7. 알려진 차이·제한
- x86 IPP 경로: 1절 참고.
- 안드로이드에서 KleidiCV가 바꿔치기하는 `resize`, 일부 `GaussianBlur`는 아직 일반 OpenCV 의미를 따른다. 필요하면 LK처럼 KleidiCV 호환 모드를 추가한다.
- 미구현: `findHomography`의 RHO, 3차원 이상 Mat, UMat.

## 8. 다음 작업 후보 (가독성 우선 기준)
1. **가독성 리팩터링** (출력 불변, 테스트로 확인):
   - `lkpyramid.cpp`를 `lk_opencv.cpp`(OpenCV 경로)와 `lk_kleidicv.cpp`(안드로이드 경로)로 나눈다. 각 파일 맨 위에 3절의 의사코드를 주석으로 넣는다.
   - `filter.cpp`의 "GCC가 이 식을 FMA로 합친다" 모델링을 이름 있는 헬퍼(`fusedRowTap()` 등)로 묶고 주석으로 이유를 적는다.
   - 레인 재현 코드(`qA11[4]` 등)를 `LaneSum4` 같은 작은 구조체로 감싸 의도를 드러낸다.
2. **속도**는 읽기 쉬운 방법만 쓴다(스레드 분할, 배열 단위 루프). SIMD 인트린식은 사용자가 요청할 때만.
3. 안드로이드 `resize`/`GaussianBlur`의 KleidiCV 호환(필요 시).

## 9. 다음 세션 시작 프롬프트 예시
> GitHub `bksain/cvlite`(OpenCV 대체 라이브러리)를 이어서 작업한다. 저장소의 `HANDOFF.md`를 먼저 읽고 원칙을 따른다: 코드 가독성 우선, 출력은 OpenCV 4.14와 비트 동일 유지(변경 후 `cvlite_verify` 실패 0 확인). 이번 작업: (여기에 할 일)
