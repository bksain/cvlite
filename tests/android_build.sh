#!/bin/bash
# Builds cvlite_verify for Android arm64-v8a as a static (bionic) executable, linked against the
# official OpenCV Android SDK static libraries (same NDK clang that built the SDK: r27c / clang 18.0.3).
#
#   NDK=/path/android-ndk-r27c  SDK=/path/OpenCV-android-sdk/sdk/native  DATA=/path/opencv/samples/data \
#   OUT=build-android  ./tests/android_build.sh
#
# Run it:
#   - emulated:   QEMU_CPU=cortex-a76 qemu-aarch64-static build-android/cvlite_verify
#   - on a phone: adb push build-android/cvlite_verify /data/local/tmp/ ; adb push <samples/data> /data/local/tmp/data
#                 adb shell CVLITE_TEST_DATA=/data/local/tmp/data /data/local/tmp/cvlite_verify
# BENCH=1 additionally builds cvlite_bench (speed vs the Android OpenCV SDK; see tests/bench.cpp).
# Run it ON A PHONE (QEMU timings are meaningless):
#   adb push build-android/cvlite_bench /data/local/tmp/
#   adb shell /data/local/tmp/cvlite_bench --threads=1 --data=/data/local/tmp/data > bench_1T.tsv
#   adb shell /data/local/tmp/cvlite_bench --data=/data/local/tmp/data > bench_MT.tsv
#   (copy them to a directory as r1_1T.tsv / r1_MT.tsv, then: python3 tests/bench_report.py <dir>)
# FPC selects cvlite's FP contraction (default "on" = NDK clang default, matching how the SDK was built).
set -e
HERE=$(cd "$(dirname "$0")/.." && pwd)
REPO=${REPO:-$HERE}
: "${NDK:?set NDK to the Android NDK r27c root}"
: "${SDK:?set SDK to OpenCV-android-sdk/sdk/native}"
DATA=${DATA:-/data/local/tmp/data}
OUT=${OUT:-$REPO/build-android}
API=${API:-32}
TC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
CXX="$TC/aarch64-linux-android$API-clang++"
CC="$TC/aarch64-linux-android$API-clang"
mkdir -p "$OUT/obj"

COMMON=(-O3 -DNDEBUG -std=c++17 -fPIC $EXTRA)
LIBFLAGS=(-ffp-contract=${FPC:-on} -DCVLITE_NAMESPACE=cvl -I"$REPO/include")
TESTFLAGS=(-ffp-contract=off -DCVLITE_NAMESPACE=cvl -I"$REPO/include" -I"$REPO/tests" -I"$SDK/jni/include" "-DCVLITE_TEST_DATA_DIR=\"$DATA\"")
pids=()
for f in "$REPO"/src/*.cpp; do "$CXX" "${COMMON[@]}" "${LIBFLAGS[@]}" -c "$f" -o "$OUT/obj/lib_$(basename "$f" .cpp).o" & pids+=($!); done
for f in "$REPO"/tests/*.cpp; do [ "$(basename "$f")" = bench.cpp ] && continue; "$CXX" "${COMMON[@]}" "${TESTFLAGS[@]}" -Wno-deprecated-declarations -c "$f" -o "$OUT/obj/test_$(basename "$f" .cpp).o" & pids+=($!); done
"$CC" -O2 -c "$REPO/tests/android_stubs.c" -o "$OUT/obj/stubs.o"
for p in "${pids[@]}"; do wait "$p" || { echo "compile failed"; exit 1; }; done

S=$SDK/staticlibs/arm64-v8a; T=$SDK/3rdparty/libs/arm64-v8a
OCV_LIBS=(-Wl,--start-group $S/libopencv_imgcodecs.a $S/libopencv_calib3d.a $S/libopencv_features2d.a $S/libopencv_flann.a
  $S/libopencv_video.a $S/libopencv_imgproc.a $S/libopencv_core.a
  $T/libkleidicv_hal.a $T/libkleidicv_thread.a $T/libkleidicv.a $T/libtegra_hal.a $T/libtbb.a $T/libcpufeatures.a
  $T/liblibjpeg-turbo.a $T/liblibpng.a $T/liblibtiff.a $T/liblibwebp.a $T/liblibopenjp2.a $T/libIlmImf.a $T/libittnotify.a
  -Wl,--end-group -lz -ldl -lm)
"$CXX" -static -static-libstdc++ -o "$OUT/cvlite_verify" "$OUT"/obj/*.o "${OCV_LIBS[@]}"
echo "built $OUT/cvlite_verify"

if [ "${BENCH:-0}" = 1 ]; then
  mkdir -p "$OUT/bench"
  "$CXX" "${COMMON[@]}" "${TESTFLAGS[@]}" -Wno-deprecated-declarations -c "$REPO/tests/bench.cpp" -o "$OUT/bench/bench.o"
  "$CXX" -static -static-libstdc++ -o "$OUT/cvlite_bench" "$OUT/bench/bench.o" "$OUT"/obj/lib_*.o "$OUT/obj/stubs.o" "${OCV_LIBS[@]}"
  echo "built $OUT/cvlite_bench"
fi
