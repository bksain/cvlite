// cvlite pyrDown — port of OpenCV 4.14 modules/imgproc/src/pyramids.cpp (Apache-2.0).
//
// 5x5 Gaussian [1 4 6 4 1]^2/256, separable, ring buffer of horizontally filtered rows.
// Integer depths use exact fixed-point arithmetic.  For float/double inputs OpenCV's
// SIMD loops evaluate the taps in a different order than the scalar tails
//   SIMD   : r2*6 + ((r1+r3)*4 + (r0+r4))                (v_muladd, 4 float lanes)
//   scalar : ((r2*6 + (r1+r3)*4) + r0) + r4
// and both are reproduced here, with the same split between vector body and tail, so
// float results are bit-identical too.  pyramids.cpp is not CPU-dispatched, i.e. it is
// compiled for the baseline SIMD (SSE on x86 -> v_muladd = mul+add; NEON on AArch64 ->
// fused), see kFmaBaseline below.
#include "cvlite/imgproc.hpp"
#include "cvlite/private.hpp"

#include <vector>

namespace CVLITE_NAMESPACE {

namespace {

// v_muladd of code compiled for the *baseline* SIMD target (not CPU-dispatched files).
#if defined(__aarch64__) || defined(_M_ARM64)
constexpr bool kFmaBaseline = detail::kFma;
#else
constexpr bool kFmaBaseline = false;  // x86 baseline is SSE2/SSE3: no FMA
#endif
template <typename T> inline T muladdB(T a, T b, T c) { return kFmaBaseline ? std::fma(a, b, c) : a * b + c; }

constexpr int kLanesF32 = 4;  // 128-bit baseline SIMD (SSE / NEON)
constexpr int kLanesF64 = 2;

template <typename T> inline T tapsSimd(T r0, T r1, T r2, T r3, T r4) {
    return muladdB(r2, T(6), muladdB(r1 + r3, T(4), r0 + r4));
}

// Horizontal SIMD-equivalent bodies (PyrDownVecH); return the number of processed elements.
// Integer depths: the SIMD bodies are exact, so the scalar formula is used everywhere.
template <typename T, typename WT> int pyrDownVecH(const T*, WT*, int, int) { return 0; }

template <> int pyrDownVecH<float, float>(const float* src, float* row, int width, int cn) {
    // src points to element x*2 - 2*cn of the source row; row to element x.
    const int VL = kLanesF32;
    int x = 0;
    if (cn == 1) {
        for (; x <= width - VL; x += VL)
            for (int k = 0; k < VL; k++) {
                const float* s = src + (x + k) * 2;
                row[x + k] = tapsSimd(s[0], s[1], s[2], s[3], s[4]);
            }
    } else if (cn == 2) {
        for (; x <= width - 2 * VL; x += 2 * VL)
            for (int k = 0; k < 2 * VL; k++) {
                int px = (x + k) / 2, c = (x + k) % 2;
                const float* s = src + px * 4 + c;
                row[x + k] = tapsSimd(s[0], s[2], s[4], s[6], s[8]);
            }
    } else if (cn == 3) {
        // one pixel (3 channels) per iteration, loop condition uses a full vector width
        for (; x <= width - VL; x += 3 * VL / 4)
            for (int k = 0; k < 3; k++) {
                const float* s = src + x * 2 + k;
                row[x + k] = tapsSimd(s[0], s[3], s[6], s[9], s[12]);
            }
    } else if (cn == 4) {
        for (; x <= width - VL; x += VL)
            for (int k = 0; k < 4; k++) {
                const float* s = src + x * 2 + k;
                row[x + k] = tapsSimd(s[0], s[4], s[8], s[12], s[16]);
            }
    }
    return x;
}

template <> int pyrDownVecH<double, double>(const double* src, double* row, int width, int cn) {
    const int VL = kLanesF64;
    int x = 0;
    if (cn == 1) {
        for (; x <= width - VL; x += VL)
            for (int k = 0; k < VL; k++) {
                const double* s = src + (x + k) * 2;
                row[x + k] = tapsSimd(s[0], s[1], s[2], s[3], s[4]);
            }
    }
    return x;
}

template <typename WT, typename T> struct VecV {
    int operator()(WT**, T*, int) const { return 0; }
};
template <> struct VecV<float, float> {
    int operator()(float** src, float* dst, int width) const {
        const float *row0 = src[0], *row1 = src[1], *row2 = src[2], *row3 = src[3], *row4 = src[4];
        int x = 0;
        const float scale = 1.f / 256;
        for (; x <= width - kLanesF32; x += kLanesF32)
            for (int k = 0; k < kLanesF32; k++) {
                int i = x + k;
                float a = (row1[i] + row3[i]) + row2[i];
                float b = (row0[i] + row4[i]) + (row2[i] + row2[i]);
                dst[i] = muladdB(a, 4.f, b) * scale;
            }
        return x;
    }
};

template <typename T> struct CastOp {
    typedef int WT;
    T operator()(int arg) const { return (T)((arg + (1 << 7)) >> 8); }
};
template <> struct CastOp<float> {
    typedef float WT;
    float operator()(float arg) const { return arg * (float)(1. / (1 << 8)); }
};
template <> struct CastOp<double> {
    typedef double WT;
    double operator()(double arg) const { return arg * (double)(1. / (1 << 8)); }
};

template <typename T> void pyrDown_(const Mat& _src, Mat& _dst, int borderType) {
    typedef typename CastOp<T>::WT WT;
    const int PD_SZ = 5;
    CV_Assert(!_src.empty());
    Size ssize(_src.cols, _src.rows), dsize(_dst.cols, _dst.rows);
    int cn = _src.channels();

    std::vector<int> tabM(dsize.width * cn), tabL(cn * (PD_SZ + 2)), tabR(cn * (PD_SZ + 2));

    CV_Assert(ssize.width > 0 && ssize.height > 0 && std::abs(dsize.width * 2 - ssize.width) <= 2 &&
              std::abs(dsize.height * 2 - ssize.height) <= 2);
    int width0 = std::min((ssize.width - PD_SZ / 2 - 1) / 2 + 1, dsize.width);

    for (int x = 0; x <= PD_SZ + 1; x++) {
        int sx0 = borderInterpolate(x - PD_SZ / 2, ssize.width, borderType) * cn;
        int sx1 = borderInterpolate(x + width0 * 2 - PD_SZ / 2, ssize.width, borderType) * cn;
        for (int k = 0; k < cn; k++) {
            tabL[x * cn + k] = sx0 + k;
            tabR[x * cn + k] = sx1 + k;
        }
    }
    for (int x = 0; x < dsize.width * cn; x++) tabM[x] = (x / cn) * 2 * cn + x % cn;

    int bufstep = dsize.width * cn;
    std::vector<WT> buf((size_t)bufstep * PD_SZ + 16);
    WT* rows[PD_SZ];
    CastOp<T> castOp;
    VecV<WT, T> vecV;

    int sy0 = -PD_SZ / 2, sy = sy0;
    const int dwidth = dsize.width * cn;
    width0 *= cn;

    for (int y = 0; y < dsize.height; y++) {
        T* dst = _dst.ptr<T>(y);
        int sy_limit = y * 2 + 2;
        for (; sy <= sy_limit; sy++) {
            WT* row = buf.data() + ((sy - sy0) % PD_SZ) * bufstep;
            int _sy = borderInterpolate(sy, ssize.height, borderType);
            const T* src = _src.ptr<T>(_sy);
            do {
                int x = 0;
                for (; x < cn; x++)
                    row[x] = src[tabL[x + cn * 2]] * 6 + (src[tabL[x + cn]] + src[tabL[x + cn * 3]]) * 4 + src[tabL[x]] +
                             src[tabL[x + cn * 4]];
                if (x == dwidth) break;

                if (cn == 1) {
                    x += pyrDownVecH<T, WT>(src + x * 2 - 2, row + x, width0 - x, 1);
                    for (; x < width0; x++)
                        row[x] = src[x * 2] * 6 + (src[x * 2 - 1] + src[x * 2 + 1]) * 4 + src[x * 2 - 2] + src[x * 2 + 2];
                } else if (cn == 2) {
                    x += pyrDownVecH<T, WT>(src + x * 2 - 4, row + x, width0 - x, 2);
                    for (; x < width0; x += 2) {
                        const T* s = src + x * 2;
                        WT t0 = s[0] * 6 + (s[-2] + s[2]) * 4 + s[-4] + s[4];
                        WT t1 = s[1] * 6 + (s[-1] + s[3]) * 4 + s[-3] + s[5];
                        row[x] = t0;
                        row[x + 1] = t1;
                    }
                } else if (cn == 3) {
                    x += pyrDownVecH<T, WT>(src + x * 2 - 6, row + x, width0 - x, 3);
                    for (; x < width0; x += 3) {
                        const T* s = src + x * 2;
                        WT t0 = s[0] * 6 + (s[-3] + s[3]) * 4 + s[-6] + s[6];
                        WT t1 = s[1] * 6 + (s[-2] + s[4]) * 4 + s[-5] + s[7];
                        WT t2 = s[2] * 6 + (s[-1] + s[5]) * 4 + s[-4] + s[8];
                        row[x] = t0;
                        row[x + 1] = t1;
                        row[x + 2] = t2;
                    }
                } else if (cn == 4) {
                    x += pyrDownVecH<T, WT>(src + x * 2 - 8, row + x, width0 - x, 4);
                    for (; x < width0; x += 4) {
                        const T* s = src + x * 2;
                        WT t0 = s[0] * 6 + (s[-4] + s[4]) * 4 + s[-8] + s[8];
                        WT t1 = s[1] * 6 + (s[-3] + s[5]) * 4 + s[-7] + s[9];
                        row[x] = t0;
                        row[x + 1] = t1;
                        t0 = s[2] * 6 + (s[-2] + s[6]) * 4 + s[-6] + s[10];
                        t1 = s[3] * 6 + (s[-1] + s[7]) * 4 + s[-5] + s[11];
                        row[x + 2] = t0;
                        row[x + 3] = t1;
                    }
                } else {
                    for (; x < width0; x++) {
                        int sx = tabM[x];
                        row[x] = src[sx] * 6 + (src[sx - cn] + src[sx + cn]) * 4 + src[sx - cn * 2] + src[sx + cn * 2];
                    }
                }

                for (int x_ = 0; x < dwidth; x++, x_++)
                    row[x] = src[tabR[x_ + cn * 2]] * 6 + (src[tabR[x_ + cn]] + src[tabR[x_ + cn * 3]]) * 4 + src[tabR[x_]] +
                             src[tabR[x_ + cn * 4]];
            } while (0);
        }

        for (int k = 0; k < PD_SZ; k++) rows[k] = buf.data() + ((y * 2 - PD_SZ / 2 + k - sy0) % PD_SZ) * bufstep;
        WT *row0 = rows[0], *row1 = rows[1], *row2 = rows[2], *row3 = rows[3], *row4 = rows[4];

        int x = vecV(rows, dst, dwidth);
        for (; x < dwidth; x++) dst[x] = castOp(row2[x] * 6 + (row1[x] + row3[x]) * 4 + row0[x] + row4[x]);
    }
}

}  // namespace

void pyrDown(InputArray _src, OutputArray _dst, const Size& _dsz, int borderType) {
    CV_Assert(borderType != BORDER_CONSTANT);
    Mat src = _src.getMat();
    Size dsz = _dsz.empty() ? Size((src.cols + 1) / 2, (src.rows + 1) / 2) : _dsz;
    _dst.create(dsz, src.type());
    Mat dst = _dst.getMat();
    if (src.data == dst.data) src = src.clone();
    int depth = src.depth();
    // Note: OpenCV's generic path ignores the parent image of a ROI (only HALs use it).
    if (depth == CV_8U)
        pyrDown_<uchar>(src, dst, borderType);
    else if (depth == CV_16S)
        pyrDown_<short>(src, dst, borderType);
    else if (depth == CV_16U)
        pyrDown_<ushort>(src, dst, borderType);
    else if (depth == CV_32F)
        pyrDown_<float>(src, dst, borderType);
    else if (depth == CV_64F)
        pyrDown_<double>(src, dst, borderType);
    else
        CV_Error(Error::StsUnsupportedFormat, "");
}

}  // namespace CVLITE_NAMESPACE
