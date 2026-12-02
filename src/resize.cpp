// cvlite resize — port of OpenCV 4.14 modules/imgproc/src/resize.cpp (Apache-2.0).
//
// All interpolation modes are implemented with OpenCV's own algorithms:
//   INTER_NEAREST        x = floor(dx / fx)
//   INTER_NEAREST_EXACT  16.16 fixed-point, pixel-centre convention
//   INTER_LINEAR/CUBIC/LANCZOS4  separable H then V pass, 11-bit fixed point for 8U,
//                        float work type for 16U/16S/32F, double for 64F
//   INTER_AREA           integer-scale "fast" box average, generic weighted area for
//                        down-scaling, bilinear-like emulation for up-scaling
//   INTER_LINEAR_EXACT   bit-exact fixed-point bilinear (softdouble coefficients)
//
// Bit-exactness notes
//  * resize.cpp is compiled by OpenCV for the *baseline* SIMD target (128-bit SSE2/3 on
//    x86, NEON on ARM).  Several vertical passes evaluate the taps in a different order
//    in the SIMD body than in the scalar tail (e.g. cubic: S0*b0 + (S1*b1 + (S2*b2 +
//    S3*b3)) vs. ((S0*b0 + S1*b1) + S2*b2) + S3*b3) and the 8U cubic SIMD body even
//    switches from integer to float arithmetic.  These splits are reproduced with the
//    same lane counts, so results are identical to OpenCV's generic implementation.
//  * With Intel IPP enabled (x86 builds that ship IPP) OpenCV routes CUBIC/LANCZOS4 for
//    8U/16U/16S/32F and LINEAR for 16U/16S/32F/64F through IPP, whose results differ in
//    the last bits.  ARM builds and IPP-less builds use the generic code reproduced here.
#include "cvlite/imgproc.hpp"
#include "cvlite/private.hpp"

#include <type_traits>
#include <vector>

namespace CVLITE_NAMESPACE {

namespace {

// v_muladd of code compiled for the baseline SIMD target (resize.cpp is not dispatched).
#if defined(__aarch64__) || defined(_M_ARM64)
constexpr bool kFmaBaseline = detail::kFma;
constexpr bool kX86 = false;
#else
constexpr bool kFmaBaseline = false;
constexpr bool kX86 = true;
#endif
inline float muladdB(float a, float b, float c) { return kFmaBaseline ? std::fma(a, b, c) : a * b + c; }

constexpr int VL_F32 = 4;   // v_float32 lanes (128-bit)
constexpr int VL_16 = 8;    // v_int16 / v_uint16 lanes
constexpr int MAX_ESIZE = 16;

const int INTER_RESIZE_COEF_BITS = 11;
const int INTER_RESIZE_COEF_SCALE = 1 << INTER_RESIZE_COEF_BITS;

inline void interpolateCubic(float x, float* coeffs) {
    const float A = -0.75f;
    coeffs[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    coeffs[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    coeffs[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

inline void interpolateLanczos4(float x, float* coeffs) {
    static const double s45 = 0.70710678118654752440084436210485;
    static const double cs[][2] = {{1, 0}, {-s45, -s45}, {0, 1}, {s45, -s45}, {-1, 0}, {s45, s45}, {0, -1}, {-s45, s45}};
    float sum = 0;
    double y0 = -(x + 3) * CV_PI * 0.25, s0 = std::sin(y0), c0 = std::cos(y0);
    for (int i = 0; i < 8; i++) {
        float y0_ = (x + 3 - i);
        if (std::fabs(y0_) >= 1e-6f) {
            double y = -y0_ * CV_PI * 0.25;
            coeffs[i] = (float)((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
        } else {
            coeffs[i] = 1e30f;
        }
        sum += coeffs[i];
    }
    sum = 1.f / sum;
    for (int i = 0; i < 8; i++) coeffs[i] *= sum;
}

// =====================================================================================
// Nearest neighbour
// =====================================================================================
void resizeNN(const Mat& src, Mat& dst, double fx, double fy) {
    int swidth = src.cols, sheight = src.rows, dwidth = dst.cols, dheight = dst.rows;
    std::vector<int> x_ofs(dwidth);
    int pix_size = (int)src.elemSize();
    double ifx = 1. / fx, ify = 1. / fy;
    for (int x = 0; x < dwidth; x++) {
        int sx = cvFloor(x * ifx);
        x_ofs[x] = std::min(sx, swidth - 1) * pix_size;
    }
    for (int y = 0; y < dheight; y++) {
        uchar* D = dst.ptr(y);
        int sy = std::min(cvFloor(y * ify), sheight - 1);
        const uchar* S = src.ptr(sy);
        for (int x = 0; x < dwidth; x++) std::memcpy(D + x * pix_size, S + x_ofs[x], pix_size);
    }
}

void resizeNN_bitexact(const Mat& src, Mat& dst) {
    int swidth = src.cols, sheight = src.rows, dwidth = dst.cols, dheight = dst.rows;
    int ifx = ((swidth << 16) + dwidth / 2) / dwidth;  // 16bit fixed-point arithmetic
    int ifx0 = ifx / 2 - swidth % 2;
    int ify = ((sheight << 16) + dheight / 2) / dheight;
    int ify0 = ify / 2 - sheight % 2;
    int pix_size = (int)src.elemSize();
    std::vector<int> x_ofse(dwidth);
    for (int x = 0; x < dwidth; x++) {
        int sx = (ifx * x + ifx0) >> 16;
        x_ofse[x] = std::min(sx, swidth - 1);
    }
    for (int y = 0; y < dheight; y++) {
        uchar* D = dst.ptr(y);
        int _sy = (ify * y + ify0) >> 16;
        int sy = std::min(_sy, sheight - 1);
        const uchar* S = src.ptr(sy);
        for (int x = 0; x < dwidth; x++) std::memcpy(D + x * pix_size, S + (size_t)x_ofse[x] * pix_size, pix_size);
    }
}

// =====================================================================================
// Generic separable resize (linear / cubic / lanczos4)
// =====================================================================================

// ---- horizontal passes (OpenCV's SIMD bodies are arithmetically identical here) ----
template <typename T, typename WT, typename AT, int ONE> struct HResizeLinear {
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;
    void operator()(const T** src, WT** dst, int count, const int* xofs, const AT* alpha, int, int dwidth, int cn, int,
                    int xmax) const {
        for (int k = 0; k < count; k++) {
            const T* S = src[k];
            WT* D = dst[k];
            int dx = 0;
            for (; dx < xmax; dx++) {
                int sx = xofs[dx];
                D[dx] = S[sx] * alpha[dx * 2] + S[sx + cn] * alpha[dx * 2 + 1];
            }
            for (; dx < dwidth; dx++) D[dx] = WT(S[xofs[dx]] * ONE);
        }
    }
};

template <typename T, typename WT, typename AT> struct HResizeCubic {
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;
    void operator()(const T** src, WT** dst, int count, const int* xofs, const AT* alpha, int swidth, int dwidth, int cn,
                    int xmin, int xmax) const {
        for (int k = 0; k < count; k++) {
            const T* S = src[k];
            WT* D = dst[k];
            int dx = 0, limit = xmin;
            const AT* a = alpha;
            for (;;) {
                for (; dx < limit; dx++, a += 4) {
                    int j, sx = xofs[dx] - cn;
                    WT v = 0;
                    for (j = 0; j < 4; j++) {
                        int sxj = sx + j * cn;
                        if ((unsigned)sxj >= (unsigned)swidth) {
                            while (sxj < 0) sxj += cn;
                            while (sxj >= swidth) sxj -= cn;
                        }
                        v += S[sxj] * a[j];
                    }
                    D[dx] = v;
                }
                if (limit == dwidth) break;
                for (; dx < xmax; dx++, a += 4) {
                    int sx = xofs[dx];
                    D[dx] = S[sx - cn] * a[0] + S[sx] * a[1] + S[sx + cn] * a[2] + S[sx + cn * 2] * a[3];
                }
                limit = dwidth;
            }
        }
    }
};

template <typename T, typename WT, typename AT> struct HResizeLanczos4 {
    typedef T value_type;
    typedef WT buf_type;
    typedef AT alpha_type;
    void operator()(const T** src, WT** dst, int count, const int* xofs, const AT* alpha, int swidth, int dwidth, int cn,
                    int xmin, int xmax) const {
        for (int k = 0; k < count; k++) {
            const T* S = src[k];
            WT* D = dst[k];
            int dx = 0, limit = xmin;
            const AT* a = alpha;
            for (;;) {
                for (; dx < limit; dx++, a += 8) {
                    int j, sx = xofs[dx] - cn * 3;
                    WT v = 0;
                    for (j = 0; j < 8; j++) {
                        int sxj = sx + j * cn;
                        if ((unsigned)sxj >= (unsigned)swidth) {
                            while (sxj < 0) sxj += cn;
                            while (sxj >= swidth) sxj -= cn;
                        }
                        v += S[sxj] * a[j];
                    }
                    D[dx] = v;
                }
                if (limit == dwidth) break;
                for (; dx < xmax; dx++, a += 8) {
                    int sx = xofs[dx];
                    D[dx] = S[sx - cn * 3] * a[0] + S[sx - cn * 2] * a[1] + S[sx - cn] * a[2] + S[sx] * a[3] +
                            S[sx + cn] * a[4] + S[sx + cn * 2] * a[5] + S[sx + cn * 3] * a[6] + S[sx + cn * 4] * a[7];
                }
                limit = dwidth;
            }
        }
    }
};

// ---- vertical passes ----
template <typename T> inline T castF(float v) { return saturate_cast<T>(v); }
inline uchar castFix22(int v) { return saturate_cast<uchar>((v + (1 << 21)) >> 22); }

// VResize*: (rows, dst, beta, width). Template on destination type.
template <typename T, typename WT, typename AT> struct VResizeLinear;

template <> struct VResizeLinear<uchar, int, short> {
    void operator()(const int** src, uchar* dst, const short* beta, int width) const {
        short b0 = beta[0], b1 = beta[1];
        const int *S0 = src[0], *S1 = src[1];
        // SIMD body (v_mul_hi on (S>>4) packed to int16) is identical to this formula.
        for (int x = 0; x < width; x++) dst[x] = uchar((((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2) >> 2);
    }
};
template <typename T> struct VResizeLinearF16 {  // ushort / short with float work type
    void operator()(const float** src, T* dst, const float* beta, int width) const {
        float b0 = beta[0], b1 = beta[1];
        const float *S0 = src[0], *S1 = src[1];
        int x = 0;
        for (; x <= width - VL_16; x += VL_16)
            for (int k = 0; k < VL_16; k++) dst[x + k] = saturate_cast<T>(muladdB(S0[x + k], b0, S1[x + k] * b1));
        for (; x <= width - VL_F32; x += VL_F32)
            for (int k = 0; k < VL_F32; k++) dst[x + k] = saturate_cast<T>(muladdB(S0[x + k], b0, S1[x + k] * b1));
        for (; x < width; x++) dst[x] = saturate_cast<T>(S0[x] * b0 + S1[x] * b1);
    }
};
template <> struct VResizeLinear<ushort, float, float> : VResizeLinearF16<ushort> {};
template <> struct VResizeLinear<short, float, float> : VResizeLinearF16<short> {};
template <> struct VResizeLinear<float, float, float> {
    void operator()(const float** src, float* dst, const float* beta, int width) const {
        float b0 = beta[0], b1 = beta[1];
        const float *S0 = src[0], *S1 = src[1];
        int x = 0;
        for (; x <= width - VL_F32; x += VL_F32)
            for (int k = 0; k < VL_F32; k++) dst[x + k] = muladdB(S0[x + k], b0, S1[x + k] * b1);
        for (; x < width; x++) dst[x] = S0[x] * b0 + S1[x] * b1;
    }
};
template <> struct VResizeLinear<double, double, float> {
    void operator()(const double** src, double* dst, const float* beta, int width) const {
        double b0 = beta[0], b1 = beta[1];
        const double *S0 = src[0], *S1 = src[1];
        for (int x = 0; x < width; x++) dst[x] = S0[x] * b0 + S1[x] * b1;
    }
};

template <typename T, typename WT, typename AT> struct VResizeCubic;
template <> struct VResizeCubic<uchar, int, short> {
    void operator()(const int** src, uchar* dst, const short* beta, int width) const {
        const int *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        int x = 0;
        // SIMD body (VResizeCubicVec_32s8u) works in float with pre-scaled coefficients.
        float scale = 1.f / (INTER_RESIZE_COEF_SCALE * INTER_RESIZE_COEF_SCALE);
        float fb0 = beta[0] * scale, fb1 = beta[1] * scale, fb2 = beta[2] * scale, fb3 = beta[3] * scale;
        for (; x <= width - VL_16; x += VL_16)
            for (int k = 0; k < VL_16; k++) {
                int i = x + k;
                float v = muladdB((float)S0[i], fb0, muladdB((float)S1[i], fb1, muladdB((float)S2[i], fb2, (float)S3[i] * fb3)));
                dst[i] = saturate_cast<uchar>(saturate_cast<short>(cvRound(v)));
            }
        int b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
        for (; x < width; x++) dst[x] = castFix22(S0[x] * b0 + S1[x] * b1 + S2[x] * b2 + S3[x] * b3);
    }
};
template <typename T> struct VResizeCubicF16 {
    void operator()(const float** src, T* dst, const float* beta, int width) const {
        const float *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        float b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
        int x = 0;
        for (; x <= width - VL_16; x += VL_16)
            for (int k = 0; k < VL_16; k++) {
                int i = x + k;
                dst[i] = saturate_cast<T>(muladdB(S0[i], b0, muladdB(S1[i], b1, muladdB(S2[i], b2, S3[i] * b3))));
            }
        for (; x < width; x++) dst[x] = saturate_cast<T>(S0[x] * b0 + S1[x] * b1 + S2[x] * b2 + S3[x] * b3);
    }
};
template <> struct VResizeCubic<ushort, float, float> : VResizeCubicF16<ushort> {};
template <> struct VResizeCubic<short, float, float> : VResizeCubicF16<short> {};
template <> struct VResizeCubic<float, float, float> {
    void operator()(const float** src, float* dst, const float* beta, int width) const {
        const float *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        float b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
        int x = 0;
        for (; x <= width - VL_F32; x += VL_F32)
            for (int k = 0; k < VL_F32; k++) {
                int i = x + k;
                dst[i] = muladdB(S0[i], b0, muladdB(S1[i], b1, muladdB(S2[i], b2, S3[i] * b3)));
            }
        for (; x < width; x++) dst[x] = S0[x] * b0 + S1[x] * b1 + S2[x] * b2 + S3[x] * b3;
    }
};
template <> struct VResizeCubic<double, double, float> {
    void operator()(const double** src, double* dst, const float* beta, int width) const {
        const double *S0 = src[0], *S1 = src[1], *S2 = src[2], *S3 = src[3];
        double b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
        for (int x = 0; x < width; x++) dst[x] = S0[x] * b0 + S1[x] * b1 + S2[x] * b2 + S3[x] * b3;
    }
};

// Lanczos: scalar = left-to-right accumulation; universal-intrinsic SIMD = right-nested.
template <typename T, typename WT, typename AT> struct VResizeLanczos4 {
    // SIMD lane count of the body for this destination type (0: no SIMD body)
    int simdLanes() const;
    void operator()(const WT** src, T* dst, const AT* beta, int width) const {
        int x = 0;
        int VL = simdLanes();
        if (VL > 0) {
            float b[8];
            for (int k = 0; k < 8; k++) b[k] = (float)beta[k];
            for (; x <= width - VL; x += VL)
                for (int kk = 0; kk < VL; kk++) {
                    int i = x + kk;
                    float v = src[7][i] * b[7];
                    for (int k = 6; k >= 0; k--) v = muladdB((float)src[k][i], b[k], v);
                    dst[i] = cast(v);
                }
        }
        for (; x < width; x++) {
            WT s = src[0][x] * (WT)beta[0];
            for (int k = 1; k < 8; k++) s += src[k][x] * (WT)beta[k];
            dst[x] = cast(s);
        }
    }
    static T cast(WT v) { return saturate_cast<T>(v); }
};
template <> int VResizeLanczos4<uchar, int, short>::simdLanes() const { return 0; }
template <> uchar VResizeLanczos4<uchar, int, short>::cast(int v) { return castFix22(v); }
// x86: the SSE4.1 kernel accumulates left-to-right exactly like the scalar code.
template <> int VResizeLanczos4<ushort, float, float>::simdLanes() const { return kX86 ? 0 : VL_16; }
template <> int VResizeLanczos4<short, float, float>::simdLanes() const { return VL_16; }
template <> int VResizeLanczos4<float, float, float>::simdLanes() const { return VL_F32; }
template <> int VResizeLanczos4<double, double, float>::simdLanes() const { return 0; }

inline int clip(int x, int a, int b) { return x >= a ? (x < b ? x : b - 1) : a; }

template <class HResize, class VResize>
void resizeGeneric_(const Mat& src, Mat& dst, const int* xofs, const void* _alpha, const int* yofs, const void* _beta, int xmin,
                    int xmax, int ksize) {
    typedef typename HResize::value_type T;
    typedef typename HResize::buf_type WT;
    typedef typename HResize::alpha_type AT;
    const AT* alpha = (const AT*)_alpha;
    const AT* beta = (const AT*)_beta;
    int cn = src.channels();
    int swidth = src.cols * cn, sheight = src.rows, dwidth = dst.cols * cn, dheight = dst.rows;
    xmin *= cn;
    xmax *= cn;

    HResize hresize;
    VResize vresize;
    int bufstep = (dwidth + 15) & -16;
    std::vector<WT> buffer((size_t)bufstep * ksize);
    const T* srows[MAX_ESIZE] = {0};
    WT* rows[MAX_ESIZE] = {0};
    int prev_sy[MAX_ESIZE];
    for (int k = 0; k < ksize; k++) {
        prev_sy[k] = -1;
        rows[k] = buffer.data() + bufstep * k;
    }

    for (int dy = 0; dy < dheight; dy++, beta += ksize) {
        int sy0 = yofs[dy], k0 = ksize, k1 = 0, ksize2 = ksize / 2;
        for (int k = 0; k < ksize; k++) {
            int sy = clip(sy0 - ksize2 + 1 + k, 0, sheight);
            for (k1 = std::max(k1, k); k1 < ksize; k1++) {
                if (k1 < MAX_ESIZE && sy == prev_sy[k1]) {  // reuse an already filtered row
                    if (k1 > k) std::memcpy(rows[k], rows[k1], bufstep * sizeof(rows[0][0]));
                    break;
                }
            }
            if (k1 == ksize) k0 = std::min(k0, k);
            srows[k] = src.ptr<T>(sy);
            prev_sy[k] = sy;
        }
        if (k0 < ksize)
            hresize((const T**)(srows + k0), (WT**)(rows + k0), ksize - k0, xofs, alpha, swidth, dwidth, cn, xmin, xmax);
        vresize((const WT**)rows, dst.ptr<T>(dy), beta, dwidth);
    }
}

// =====================================================================================
// INTER_AREA
// =====================================================================================
template <typename T, typename WT>
void resizeAreaFast_(const Mat& src, Mat& dst, const int* ofs, const int* xofs, int scale_x, int scale_y) {
    int cn = src.channels();
    int area = scale_x * scale_y;
    float scale = 1.f / (area);
    int swidth = src.cols * cn, sheight = src.rows;
    int dwidth1 = (src.cols / scale_x) * cn;
    int dwidth = dst.cols * cn;
    size_t step = src.step.p[0];
    const bool fast2x2 = scale_x == 2 && scale_y == 2;

    for (int dy = 0; dy < dst.rows; dy++) {
        T* D = dst.ptr<T>(dy);
        int sy0 = dy * scale_y;
        int w = sy0 + scale_y <= sheight ? dwidth1 : 0;
        int dx = 0;
        if (sy0 >= sheight) {
            for (dx = 0; dx < dwidth; dx++) D[dx] = 0;
            continue;
        }
        const T* S = src.ptr<T>(sy0);
        const T* nextS = (const T*)((const uchar*)S + step);
        // ---- vector-op part (ResizeAreaFastVec / ResizeAreaFastVec_SIMD_32f) ----
        if (fast2x2) {
            if constexpr (std::is_same<T, float>::value) {
                if (cn == 1 || cn == 4) {
                    // ((r00 + r01) + (r10 + r11)) * 0.25f, 4 lanes; the rest goes to the generic loop
                    if (cn == 1) {
                        for (; dx <= w - VL_F32; dx += VL_F32)
                            for (int k = 0; k < VL_F32; k++) {
                                int i = (dx + k) * 2;
                                D[dx + k] = (T)(((float)S[i] + (float)S[i + 1] + ((float)nextS[i] + (float)nextS[i + 1])) * 0.25f);
                            }
                    } else {
                        for (; dx <= w - VL_F32; dx += VL_F32)
                            for (int k = 0; k < 4; k++) {
                                int i = dx * 2 + k;
                                D[dx + k] = (T)(((float)S[i] + (float)S[i + 4] + ((float)nextS[i] + (float)nextS[i + 4])) * 0.25f);
                            }
                    }
                }
            } else if constexpr (std::is_integral<T>::value) {
                // integer types: (a + b + c + d + 2) >> 2 everywhere (SIMD body is identical)
                if (cn != 1 && cn != 3 && cn != 4)
                    ;  // ResizeAreaFastVec fast_mode is off -> generic loop
                else if (cn == 1)
                    for (; dx < w; ++dx) {
                        int index = dx * 2;
                        D[dx] = (T)((S[index] + S[index + 1] + nextS[index] + nextS[index + 1] + 2) >> 2);
                    }
                else if (cn == 3)
                    for (; dx < w; dx += 3) {
                        int index = dx * 2;
                        D[dx] = (T)((S[index] + S[index + 3] + nextS[index] + nextS[index + 3] + 2) >> 2);
                        D[dx + 1] = (T)((S[index + 1] + S[index + 4] + nextS[index + 1] + nextS[index + 4] + 2) >> 2);
                        D[dx + 2] = (T)((S[index + 2] + S[index + 5] + nextS[index + 2] + nextS[index + 5] + 2) >> 2);
                    }
                else
                    for (; dx < w; dx += 4) {
                        int index = dx * 2;
                        D[dx] = (T)((S[index] + S[index + 4] + nextS[index] + nextS[index + 4] + 2) >> 2);
                        D[dx + 1] = (T)((S[index + 1] + S[index + 5] + nextS[index + 1] + nextS[index + 5] + 2) >> 2);
                        D[dx + 2] = (T)((S[index + 2] + S[index + 6] + nextS[index + 2] + nextS[index + 6] + 2) >> 2);
                        D[dx + 3] = (T)((S[index + 3] + S[index + 7] + nextS[index + 3] + nextS[index + 7] + 2) >> 2);
                    }
            }
        }
        // ---- generic part ----
        for (; dx < w; dx++) {
            const T* Sp = S + xofs[dx];
            WT sum = 0;
            int k = 0;
            for (; k <= area - 4; k += 4) sum += Sp[ofs[k]] + Sp[ofs[k + 1]] + Sp[ofs[k + 2]] + Sp[ofs[k + 3]];
            for (; k < area; k++) sum += Sp[ofs[k]];
            D[dx] = saturate_cast<T>(sum * scale);
        }
        for (; dx < dwidth; dx++) {
            WT sum = 0;
            int count = 0, sx0 = xofs[dx];
            if (sx0 >= swidth) D[dx] = 0;
            for (int sy = 0; sy < scale_y; sy++) {
                if (sy0 + sy >= sheight) break;
                const T* Sp = src.ptr<T>(sy0 + sy) + sx0;
                for (int sx = 0; sx < scale_x * cn; sx += cn) {
                    if (sx0 + sx >= swidth) break;
                    sum += Sp[sx];
                    count++;
                }
            }
            D[dx] = saturate_cast<T>((float)sum / count);
        }
    }
}

struct DecimateAlpha {
    int si, di;
    float alpha;
};

int computeResizeAreaTab(int ssize, int dsize, int cn, double scale, DecimateAlpha* tab) {
    int k = 0;
    for (int dx = 0; dx < dsize; dx++) {
        double fsx1 = dx * scale;
        double fsx2 = fsx1 + scale;
        double cellWidth = std::min(scale, ssize - fsx1);
        int sx1 = cvCeil(fsx1), sx2 = cvFloor(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) {
            CV_Assert(k < ssize * 2);
            tab[k].di = dx * cn;
            tab[k].si = (sx1 - 1) * cn;
            tab[k++].alpha = (float)((sx1 - fsx1) / cellWidth);
        }
        for (int sx = sx1; sx < sx2; sx++) {
            CV_Assert(k < ssize * 2);
            tab[k].di = dx * cn;
            tab[k].si = sx * cn;
            tab[k++].alpha = float(1.0 / cellWidth);
        }
        if (fsx2 - sx2 > 1e-3) {
            CV_Assert(k < ssize * 2);
            tab[k].di = dx * cn;
            tab[k].si = sx2 * cn;
            tab[k++].alpha = (float)(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth);
        }
    }
    return k;
}

template <typename T, typename WT>
void resizeArea_(const Mat& src, Mat& dst, const DecimateAlpha* xtab, int xtab_size, const DecimateAlpha* ytab, int ytab_size,
                 const int* tabofs) {
    int cn = dst.channels();
    int dwidth = dst.cols * cn;
    std::vector<WT> _buffer(dwidth * 2);
    WT *buf = _buffer.data(), *sum = buf + dwidth;
    int j_start = tabofs[0], j_end = tabofs[dst.rows], prev_dy = ytab[j_start].di;
    (void)ytab_size;
    for (int dx = 0; dx < dwidth; dx++) sum[dx] = (WT)0;

    auto store = [&](int row) {
        T* D = dst.ptr<T>(row);
        for (int dx = 0; dx < dwidth; dx++) D[dx] = saturate_cast<T>(sum[dx]);
    };

    for (int j = j_start; j < j_end; j++) {
        WT beta = ytab[j].alpha;
        int dy = ytab[j].di;
        int sy = ytab[j].si;
        const T* S = src.ptr<T>(sy);
        for (int dx = 0; dx < dwidth; dx++) buf[dx] = (WT)0;
        for (int k = 0; k < xtab_size; k++) {
            int sxn = xtab[k].si;
            int dxn = xtab[k].di;
            WT alpha = xtab[k].alpha;
            for (int c = 0; c < cn; c++) buf[dxn + c] = buf[dxn + c] + S[sxn + c] * alpha;
        }
        if (dy != prev_dy) {
            store(prev_dy);
            for (int dx = 0; dx < dwidth; dx++) sum[dx] = beta * buf[dx];
            prev_dy = dy;
        } else {
            for (int dx = 0; dx < dwidth; dx++) sum[dx] += beta * buf[dx];
        }
    }
    store(prev_dy);
}

// =====================================================================================
// INTER_LINEAR_EXACT : bit-exact fixed-point bilinear (fixedpoint.inl.hpp semantics)
// =====================================================================================

// Fixed-point helper types: raw integer storage + OpenCV's saturating arithmetic.
struct ufp16 {  // 8.8 unsigned
    uint16_t v = 0;
    static ufp16 raw(uint16_t r) { ufp16 f; f.v = r; return f; }
    static ufp16 fromDouble(double d) { return raw(std::signbit(d) ? 0 : (uint16_t)cvRound(d * 256.0)); }
    static ufp16 one() { return raw(256); }
    bool isZero() const { return v == 0; }
    ufp16 operator-(ufp16 b) const { return raw(v > b.v ? (uint16_t)(v - b.v) : (uint16_t)0); }
    ufp16 operator+(ufp16 b) const { uint16_t r = (uint16_t)(v + b.v); return raw(v > r ? (uint16_t)0xFFFF : r); }
    ufp16 mul(uchar s) const { return raw(saturate_cast<ushort>((unsigned)v * s)); }
    static ufp16 fromET(uchar s) { return raw((uint16_t)(s << 8)); }
    uchar toET() const { return saturate_cast<uchar>((unsigned)(uint16_t)(v + 128) >> 8); }
};
struct ufp32 {  // 16.16 unsigned
    uint32_t v = 0;
    static ufp32 raw(uint32_t r) { ufp32 f; f.v = r; return f; }
    static ufp32 fromDouble(double d) { return raw(std::signbit(d) ? 0 : (uint32_t)cvRound(d * 65536.0)); }
    static ufp32 one() { return raw(65536u); }
    bool isZero() const { return v == 0; }
    ufp32 operator-(ufp32 b) const { return raw(v > b.v ? v - b.v : 0); }
    ufp32 operator+(ufp32 b) const { uint32_t r = v + b.v; return raw(v > r ? 0xFFFFFFFFu : r); }
    ufp32 mul(ushort s) const { return raw(saturate_cast<unsigned>((uint64)v * s)); }
    ufp32 mul(uchar s) const { return raw(saturate_cast<unsigned>((uint64)v * s)); }
    static ufp32 fromET(ushort s) { return raw((uint32_t)s << 16); }
    ushort toET() const { return saturate_cast<ushort>((uint32_t)(v + 32768u) >> 16); }
};
struct ufp64 {  // 32.32 unsigned (only used as work type of ufp32)
    uint64_t v = 0;
    static ufp64 raw(uint64_t r) { ufp64 f; f.v = r; return f; }
    ufp64 operator+(ufp64 b) const { uint64_t r = v + b.v; return raw(v > r ? 0xFFFFFFFFFFFFFFFFull : r); }
    ushort toUshort() const { return saturate_cast<ushort>((uint64)(v + (1ull << 31)) >> 32); }
};
struct fp32 {  // 16.16 signed
    int32_t v = 0;
    static fp32 raw(int32_t r) { fp32 f; f.v = r; return f; }
    static fp32 fromDouble(double d) { return raw((int32_t)cvRound(d * 65536.0)); }
    static fp32 one() { return raw(65536); }
    bool isZero() const { return v == 0; }
    fp32 operator-(fp32 b) const {
        int32_t res = (int32_t)((uint32_t)v - (uint32_t)b.v);
        return raw((int64_t)((v ^ b.v) & (v ^ res)) >> 31 ? ~(res & ~0x7FFFFFFF) : res);
    }
    fp32 operator+(fp32 b) const {
        int32_t res = (int32_t)((uint32_t)v + (uint32_t)b.v);
        return raw((int64_t)((v ^ res) & (b.v ^ res)) >> 31 ? ~(res & ~0x7FFFFFFF) : res);
    }
    template <typename ET> fp32 mul(ET s) const { return raw(saturate_cast<int>((int64_t)v * s)); }
    template <typename ET> static fp32 fromET(ET s) { return raw((int32_t)((uint32_t)(int32_t)s << 16)); }
    template <typename ET> ET toET() const { return saturate_cast<ET>((int32_t)((uint32_t)v + 32768u) >> 16); }
};
struct fp64 {  // 32.32 signed
    int64_t v = 0;
    static fp64 raw(int64_t r) { fp64 f; f.v = r; return f; }
    static fp64 fromDouble(double d) { return raw((int64_t)std::llrint(d * 4294967296.0)); }
    static fp64 one() { return raw((int64_t)1 << 32); }
    bool isZero() const { return v == 0; }
    static uint64_t fixedround(uint64_t x) { return x + ((1ull << 32) >> 1); }
    fp64 operator*(fp64 b) const {
        bool sign_val = v < 0, sign_mul = b.v < 0;
        uint64_t uval = sign_val ? (uint64_t)(-v) : (uint64_t)v;
        uint64_t umul = sign_mul ? (uint64_t)(-b.v) : (uint64_t)b.v;
        bool ressign = sign_val ^ sign_mul;
        uint64_t sh0 = fixedround((uval & 0xFFFFFFFF) * (umul & 0xFFFFFFFF));
        uint64_t sh1_0 = (uval >> 32) * (umul & 0xFFFFFFFF);
        uint64_t sh1_1 = (uval & 0xFFFFFFFF) * (umul >> 32);
        uint64_t sh2 = (uval >> 32) * (umul >> 32);
        uint64_t val0_l = (sh1_0 & 0xFFFFFFFF) + (sh1_1 & 0xFFFFFFFF) + (sh0 >> 32);
        uint64_t val0_h = (sh2 & 0xFFFFFFFF) + (sh1_0 >> 32) + (sh1_1 >> 32) + (val0_l >> 32);
        val0_l &= 0xFFFFFFFF;
        if (sh2 > 0x7FFFFFFFull || val0_h > 0x7FFFFFFFull) return raw(ressign ? (int64_t)0x8000000000000000ull : 0x7FFFFFFFFFFFFFFFll);
        if (ressign) return raw(-(int64_t)(val0_h << 32 | val0_l));
        return raw((int64_t)(val0_h << 32 | val0_l));
    }
    fp64 operator+(fp64 b) const {
        int64_t res = (int64_t)((uint64_t)v + (uint64_t)b.v);
        return raw(((v ^ res) & (b.v ^ res)) < 0 ? ~(res & (int64_t)0x8000000000000000ull) : res);
    }
    fp64 operator-(fp64 b) const {
        int64_t res = (int64_t)((uint64_t)v - (uint64_t)b.v);
        return raw(((v ^ b.v) & (v ^ res)) < 0 ? ~(res & (int64_t)0x8000000000000000ull) : res);
    }
    fp64 mul(int s) const { return *this * fromET(s); }
    static fp64 fromET(int s) { return raw((int64_t)((uint64_t)(int64_t)s << 32)); }
    template <typename ET> ET toET() const { return saturate_cast<ET>((int64_t)fixedround((uint64_t)v) >> 32); }
};

// Per element-type traits of the bit-exact path: FT (coefficient/line type), and the
// vertical combination res = l0*m0 + l1*m1 in FT::WT.
template <typename ET> struct BE;
template <> struct BE<uchar> {
    typedef ufp16 FT;
    static FT h(FT m, uchar s) { return m.mul(s); }
    static FT set(uchar s) { return FT::fromET(s); }
    static uchar out1(FT l) { return l.toET(); }
    static uchar out2(FT l0, FT m0, FT l1, FT m1) {
        uint32_t a = (uint32_t)l0.v * m0.v, b = (uint32_t)l1.v * m1.v;
        uint32_t r = a + b;
        if (a > r) r = 0xFFFFFFFFu;
        return saturate_cast<uchar>((uint32_t)(r + 32768u) >> 16);
    }
};
template <> struct BE<ushort> {
    typedef ufp32 FT;
    static FT h(FT m, ushort s) { return m.mul(s); }
    static FT set(ushort s) { return FT::fromET(s); }
    static ushort out1(FT l) { return l.toET(); }
    static ushort out2(FT l0, FT m0, FT l1, FT m1) {
        ufp64 a = ufp64::raw((uint64_t)l0.v * m0.v), b = ufp64::raw((uint64_t)l1.v * m1.v);
        return (a + b).toUshort();
    }
};
template <typename ET> struct BEs {
    typedef fp32 FT;
    static FT h(FT m, ET s) { return m.mul(s); }
    static FT set(ET s) { return FT::fromET(s); }
    static ET out1(FT l) { return l.toET<ET>(); }
    static ET out2(FT l0, FT m0, FT l1, FT m1) {
        fp64 a = fp64::raw((int64_t)l0.v * (int64_t)m0.v), b = fp64::raw((int64_t)l1.v * (int64_t)m1.v);
        return (a + b).toET<ET>();
    }
};
template <> struct BE<schar> : BEs<schar> {};
template <> struct BE<short> : BEs<short> {};
template <> struct BE<int> {
    typedef fp64 FT;
    static FT h(FT m, int s) { return m.mul(s); }
    static FT set(int s) { return FT::fromET(s); }
    static int out1(FT l) { return l.toET<int>(); }
    static int out2(FT l0, FT m0, FT l1, FT m1) { return (l0 * m0 + l1 * m1).toET<int>(); }
};

template <typename ET>
void hlineResizeBE(const ET* src, int cn, const int* ofst, const typename BE<ET>::FT* m, typename BE<ET>::FT* dst, int dst_min,
                   int dst_max, int dst_width, bool mulall) {
    typedef typename BE<ET>::FT FT;
    const int n = 2;
    int i = 0;
    for (; i < dst_min; i++, m += n)
        for (int j = 0; j < cn; j++, dst++) *dst = BE<ET>::set(src[j]);
    for (; i < dst_max; i++, m += n) {
        const ET* src_ofst = src + cn * ofst[i];
        for (int j = 0; j < cn; j++, dst++) {
            FT a = (mulall || !m[0].isZero()) ? BE<ET>::h(m[0], src_ofst[j]) : FT();
            FT b = (mulall || !m[1].isZero()) ? BE<ET>::h(m[1], src_ofst[j + cn]) : FT();
            *dst = a + b;
        }
    }
    if (i >= dst_width) return;
    const ET* src_last = src + cn * ofst[dst_width - 1];
    for (; i < dst_width; i++)
        for (int j = 0; j < cn; j++, dst++) *dst = BE<ET>::set(src_last[j]);
}

template <typename ET>
void resize_bitExact(const Mat& srcm, Mat& dstm, int cn, double inv_scale_x, double inv_scale_y) {
    typedef typename BE<ET>::FT FT;
    const int len = 2;
    const uchar* src = srcm.data;
    size_t src_step = srcm.step.p[0];
    int src_width = srcm.cols, src_height = srcm.rows;
    uchar* dst = dstm.data;
    size_t dst_step = dstm.step.p[0];
    int dst_width = dstm.cols, dst_height = dstm.rows;
    bool mulall = src_width > len;

    // interpolationLinear::getCoeffs (softdouble arithmetic == IEEE double arithmetic)
    auto coeffs = [&](double inv_scale, int maxsize, int dstsize, std::vector<int>& ofs, std::vector<FT>& cf, int& mn, int& mx) {
        double scale = 1.0 / inv_scale;
        mn = 0;
        mx = dstsize;
        ofs.assign(dstsize, 0);
        cf.assign((size_t)dstsize * len, FT());
        for (int val = 0; val < dstsize; val++) {
            double fval = scale * ((double)val + 0.5) - 0.5;
            int ival = cvFloor(fval);
            if (ival >= 0 && maxsize > 1) {
                if (ival < maxsize - 1) {
                    ofs[val] = ival;
                    cf[val * 2 + 1] = FT::fromDouble(fval - (double)ival);
                    cf[val * 2] = FT::one() - cf[val * 2 + 1];
                } else {
                    ofs[val] = maxsize - 1;
                    mx = std::min(mx, val);
                }
            } else {
                mn = std::max(mn, val + 1);
            }
        }
    };
    std::vector<int> xoffsets, yoffsets;
    std::vector<FT> xcoeffs, ycoeffs;
    int min_x, max_x, min_y, max_y;
    coeffs(inv_scale_x, src_width, dst_width, xoffsets, xcoeffs, min_x, max_x);
    coeffs(inv_scale_y, src_height, dst_height, yoffsets, ycoeffs, min_y, max_y);

    auto hResize = [&](const uchar* srow, FT* out) {
        hlineResizeBE<ET>((const ET*)srow, cn, xoffsets.data(), xcoeffs.data(), out, min_x, max_x, dst_width, mulall);
    };
    auto vlineSet = [&](const FT* l, uchar* drow) {
        ET* d = (ET*)drow;
        for (int i = 0; i < dst_width * cn; i++) d[i] = BE<ET>::out1(l[i]);
    };

    const int interp_y_len = len;
    const int W = dst_width * cn;
    std::vector<FT> linebuf((size_t)interp_y_len * W);
    int last_eval = -interp_y_len;
    int evalbuf_start = 0;
    int rmin_y = std::max(min_y, 0);
    int rmax_y = std::min(max_y, dst_height);
    if (0 < min_y) {
        last_eval = 1 - interp_y_len;
        evalbuf_start = 1;
        hResize(src, linebuf.data());
    }
    int dy = 0;
    for (; dy < rmin_y; dy++) vlineSet(linebuf.data(), dst + dst_step * dy);
    for (; dy < rmax_y; dy++) {
        int iy = yoffsets[dy];
        int i;
        for (i = std::max(iy, last_eval + interp_y_len); i < std::min(iy + interp_y_len, src_height);
             i++, evalbuf_start = (evalbuf_start + 1) % interp_y_len)
            hResize(src + i * src_step, linebuf.data() + evalbuf_start * W);
        evalbuf_start = (evalbuf_start + std::max(iy, src_height - interp_y_len) - std::max(last_eval, src_height - interp_y_len)) %
                        interp_y_len;
        last_eval = iy;

        FT curcoeffs[2];
        for (i = 0; i < evalbuf_start; i++) curcoeffs[i] = ycoeffs[dy * interp_y_len - evalbuf_start + interp_y_len + i];
        for (; i < interp_y_len; i++) curcoeffs[i] = ycoeffs[dy * interp_y_len - evalbuf_start + i];

        ET* d = (ET*)(dst + dst_step * dy);
        const FT* l0 = linebuf.data();
        const FT* l1 = linebuf.data() + W;
        for (int k = 0; k < W; k++) d[k] = BE<ET>::out2(l0[k], curcoeffs[0], l1[k], curcoeffs[1]);
    }
    FT* endline = linebuf.data();
    if (last_eval + interp_y_len > src_height)
        endline += W * ((evalbuf_start + src_height - 1 - last_eval) % interp_y_len);
    else
        hResize(src + (src_height - 1) * src_step, endline);
    for (; dy < dst_height; dy++) vlineSet(endline, dst + dst_step * dy);
}

// =====================================================================================
// hal::resize dispatcher
// =====================================================================================
template <typename T, typename WT, typename AT, int ONE>
void runLinear(const Mat& s, Mat& d, const int* xo, const void* a, const int* yo, const void* b, int x0, int x1, int k) {
    resizeGeneric_<HResizeLinear<T, WT, AT, ONE>, VResizeLinear<T, WT, AT>>(s, d, xo, a, yo, b, x0, x1, k);
}
template <typename T, typename WT, typename AT>
void runCubic(const Mat& s, Mat& d, const int* xo, const void* a, const int* yo, const void* b, int x0, int x1, int k) {
    resizeGeneric_<HResizeCubic<T, WT, AT>, VResizeCubic<T, WT, AT>>(s, d, xo, a, yo, b, x0, x1, k);
}
template <typename T, typename WT, typename AT>
void runLanczos(const Mat& s, Mat& d, const int* xo, const void* a, const int* yo, const void* b, int x0, int x1, int k) {
    resizeGeneric_<HResizeLanczos4<T, WT, AT>, VResizeLanczos4<T, WT, AT>>(s, d, xo, a, yo, b, x0, x1, k);
}

typedef void (*ResizeFunc)(const Mat&, Mat&, const int*, const void*, const int*, const void*, int, int, int);

void halResize(const Mat& src, Mat& dst_in, double inv_scale_x, double inv_scale_y, int interpolation) {
    int src_type = src.type();
    int src_width = src.cols, src_height = src.rows;
    int dst_width = dst_in.cols, dst_height = dst_in.rows;
    CV_Assert((dst_width > 0 && dst_height > 0) || (inv_scale_x > 0 && inv_scale_y > 0));
    if (inv_scale_x < DBL_EPSILON || inv_scale_y < DBL_EPSILON) {
        inv_scale_x = static_cast<double>(dst_width) / src_width;
        inv_scale_y = static_cast<double>(dst_height) / src_height;
    }
    int depth = CV_MAT_DEPTH(src_type), cn = CV_MAT_CN(src_type);
    Size dsize(saturate_cast<int>(src_width * inv_scale_x), saturate_cast<int>(src_height * inv_scale_y));
    CV_Assert(!dsize.empty());

    double scale_x = 1. / inv_scale_x, scale_y = 1. / inv_scale_y;
    int iscale_x = saturate_cast<int>(scale_x);
    int iscale_y = saturate_cast<int>(scale_y);
    bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON && std::abs(scale_y - iscale_y) < DBL_EPSILON;

    // OpenCV wraps the destination buffer with the internally computed dsize.
    Mat dst(dsize, src_type, dst_in.data, dst_in.step.p[0]);

    if (interpolation == INTER_LINEAR_EXACT) {
        if (is_area_fast && iscale_x == 2 && iscale_y == 2 && cn != 2)
            interpolation = INTER_AREA;
        else {
            switch (depth) {
            case CV_8U: resize_bitExact<uchar>(src, dst_in, cn, inv_scale_x, inv_scale_y); break;
            case CV_8S: resize_bitExact<schar>(src, dst_in, cn, inv_scale_x, inv_scale_y); break;
            case CV_16U: resize_bitExact<ushort>(src, dst_in, cn, inv_scale_x, inv_scale_y); break;
            case CV_16S: resize_bitExact<short>(src, dst_in, cn, inv_scale_x, inv_scale_y); break;
            case CV_32S: resize_bitExact<int>(src, dst_in, cn, inv_scale_x, inv_scale_y); break;
            default: CV_Error(Error::StsUnsupportedFormat, "INTER_LINEAR_EXACT: unsupported depth");
            }
            return;
        }
    }
    if (interpolation == INTER_NEAREST) {
        resizeNN(src, dst, inv_scale_x, inv_scale_y);
        return;
    }
    if (interpolation == INTER_NEAREST_EXACT) {
        resizeNN_bitexact(src, dst);
        return;
    }

    int k, sx, sy, dx, dy;
    if (interpolation == INTER_LINEAR && is_area_fast && iscale_x == 2 && iscale_y == 2) interpolation = INTER_AREA;

    if (interpolation == INTER_AREA && scale_x >= 1 && scale_y >= 1) {
        if (is_area_fast) {
            int area = iscale_x * iscale_y;
            size_t srcstep = src.step.p[0] / src.elemSize1();
            std::vector<int> _ofs(area + dsize.width * cn);
            int* ofs = _ofs.data();
            int* xofs = ofs + area;
            for (sy = 0, k = 0; sy < iscale_y; sy++)
                for (sx = 0; sx < iscale_x; sx++) ofs[k++] = (int)(sy * srcstep + sx * cn);
            for (dx = 0; dx < dsize.width; dx++) {
                int j = dx * cn;
                sx = iscale_x * j;
                for (k = 0; k < cn; k++) xofs[j + k] = sx + k;
            }
            switch (depth) {
            case CV_8U: resizeAreaFast_<uchar, int>(src, dst, ofs, xofs, iscale_x, iscale_y); break;
            case CV_16U: resizeAreaFast_<ushort, float>(src, dst, ofs, xofs, iscale_x, iscale_y); break;
            case CV_16S: resizeAreaFast_<short, float>(src, dst, ofs, xofs, iscale_x, iscale_y); break;
            case CV_32F: resizeAreaFast_<float, float>(src, dst, ofs, xofs, iscale_x, iscale_y); break;
            case CV_64F: resizeAreaFast_<double, double>(src, dst, ofs, xofs, iscale_x, iscale_y); break;
            default: CV_Error(Error::StsUnsupportedFormat, "resize: unsupported depth");
            }
            return;
        }
        CV_Assert(cn <= 4);
        std::vector<DecimateAlpha> _xytab((src_width + src_height) * 2);
        DecimateAlpha *xtab = _xytab.data(), *ytab = xtab + src_width * 2;
        int xtab_size = computeResizeAreaTab(src_width, dsize.width, cn, scale_x, xtab);
        int ytab_size = computeResizeAreaTab(src_height, dsize.height, 1, scale_y, ytab);
        std::vector<int> _tabofs(dsize.height + 1);
        int* tabofs = _tabofs.data();
        for (k = 0, dy = 0; k < ytab_size; k++) {
            if (k == 0 || ytab[k].di != ytab[k - 1].di) {
                CV_Assert(ytab[k].di == dy);
                tabofs[dy++] = k;
            }
        }
        tabofs[dy] = ytab_size;
        switch (depth) {
        case CV_8U: resizeArea_<uchar, float>(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs); break;
        case CV_16U: resizeArea_<ushort, float>(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs); break;
        case CV_16S: resizeArea_<short, float>(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs); break;
        case CV_32F: resizeArea_<float, float>(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs); break;
        case CV_64F: resizeArea_<double, double>(src, dst, xtab, xtab_size, ytab, ytab_size, tabofs); break;
        default: CV_Error(Error::StsUnsupportedFormat, "resize: unsupported depth");
        }
        return;
    }

    int xmin = 0, xmax = dsize.width, width = dsize.width * cn;
    bool area_mode = interpolation == INTER_AREA;
    bool fixpt = depth == CV_8U;
    float fx, fy;
    ResizeFunc func = 0;
    int ksize = 0, ksize2;
    if (interpolation == INTER_CUBIC) {
        ksize = 4;
        switch (depth) {
        case CV_8U: func = runCubic<uchar, int, short>; break;
        case CV_16U: func = runCubic<ushort, float, float>; break;
        case CV_16S: func = runCubic<short, float, float>; break;
        case CV_32F: func = runCubic<float, float, float>; break;
        case CV_64F: func = runCubic<double, double, float>; break;
        }
    } else if (interpolation == INTER_LANCZOS4) {
        ksize = 8;
        switch (depth) {
        case CV_8U: func = runLanczos<uchar, int, short>; break;
        case CV_16U: func = runLanczos<ushort, float, float>; break;
        case CV_16S: func = runLanczos<short, float, float>; break;
        case CV_32F: func = runLanczos<float, float, float>; break;
        case CV_64F: func = runLanczos<double, double, float>; break;
        }
    } else if (interpolation == INTER_LINEAR || interpolation == INTER_AREA) {
        ksize = 2;
        switch (depth) {
        case CV_8U: func = runLinear<uchar, int, short, INTER_RESIZE_COEF_SCALE>; break;
        case CV_16U: func = runLinear<ushort, float, float, 1>; break;
        case CV_16S: func = runLinear<short, float, float, 1>; break;
        case CV_32F: func = runLinear<float, float, float, 1>; break;
        case CV_64F: func = runLinear<double, double, float, 1>; break;
        }
    } else
        CV_Error(Error::StsBadArg, "Unknown interpolation method");
    ksize2 = ksize / 2;
    CV_Assert(func != 0);

    std::vector<int> xofs(width), yofs(dsize.height);
    std::vector<float> alpha((size_t)width * ksize), beta((size_t)dsize.height * ksize);
    std::vector<short> ialpha((size_t)width * ksize), ibeta((size_t)dsize.height * ksize);
    float cbuf[MAX_ESIZE] = {0};

    for (dx = 0; dx < dsize.width; dx++) {
        if (!area_mode) {
            fx = (float)((dx + 0.5) * scale_x - 0.5);
            sx = cvFloor(fx);
            fx -= sx;
        } else {
            sx = cvFloor(dx * scale_x);
            fx = (float)((dx + 1) - (sx + 1) * inv_scale_x);
            fx = fx <= 0 ? 0.f : fx - cvFloor(fx);
        }
        if (sx < ksize2 - 1) {
            xmin = dx + 1;
            if (sx < 0 && (interpolation != INTER_CUBIC && interpolation != INTER_LANCZOS4)) fx = 0, sx = 0;
        }
        if (sx + ksize2 >= src_width) {
            xmax = std::min(xmax, dx);
            if (sx >= src_width - 1 && (interpolation != INTER_CUBIC && interpolation != INTER_LANCZOS4)) fx = 0, sx = src_width - 1;
        }
        for (k = 0, sx *= cn; k < cn; k++) xofs[dx * cn + k] = sx + k;

        if (interpolation == INTER_CUBIC)
            interpolateCubic(fx, cbuf);
        else if (interpolation == INTER_LANCZOS4)
            interpolateLanczos4(fx, cbuf);
        else {
            cbuf[0] = 1.f - fx;
            cbuf[1] = fx;
        }
        if (fixpt) {
            for (k = 0; k < ksize; k++) ialpha[dx * cn * ksize + k] = saturate_cast<short>(cbuf[k] * INTER_RESIZE_COEF_SCALE);
            for (; k < cn * ksize; k++) ialpha[dx * cn * ksize + k] = ialpha[dx * cn * ksize + k - ksize];
        } else {
            for (k = 0; k < ksize; k++) alpha[dx * cn * ksize + k] = cbuf[k];
            for (; k < cn * ksize; k++) alpha[dx * cn * ksize + k] = alpha[dx * cn * ksize + k - ksize];
        }
    }

    for (dy = 0; dy < dsize.height; dy++) {
        if (!area_mode) {
            fy = (float)((dy + 0.5) * scale_y - 0.5);
            sy = cvFloor(fy);
            fy -= sy;
        } else {
            sy = cvFloor(dy * scale_y);
            fy = (float)((dy + 1) - (sy + 1) * inv_scale_y);
            fy = fy <= 0 ? 0.f : fy - cvFloor(fy);
        }
        yofs[dy] = sy;
        if (interpolation == INTER_CUBIC)
            interpolateCubic(fy, cbuf);
        else if (interpolation == INTER_LANCZOS4)
            interpolateLanczos4(fy, cbuf);
        else {
            cbuf[0] = 1.f - fy;
            cbuf[1] = fy;
        }
        if (fixpt) {
            for (k = 0; k < ksize; k++) ibeta[dy * ksize + k] = saturate_cast<short>(cbuf[k] * INTER_RESIZE_COEF_SCALE);
        } else {
            for (k = 0; k < ksize; k++) beta[dy * ksize + k] = cbuf[k];
        }
    }

    func(src, dst, xofs.data(), fixpt ? (const void*)ialpha.data() : (const void*)alpha.data(), yofs.data(),
         fixpt ? (const void*)ibeta.data() : (const void*)beta.data(), xmin, xmax, ksize);
}

}  // namespace

void resize(InputArray _src, OutputArray _dst, Size dsize, double inv_scale_x, double inv_scale_y, int interpolation) {
    Size ssize = _src.size();
    CV_Assert(!ssize.empty());
    if (dsize.empty()) {
        CV_Assert(inv_scale_x > 0);
        CV_Assert(inv_scale_y > 0);
        dsize = Size(saturate_cast<int>(ssize.width * inv_scale_x), saturate_cast<int>(ssize.height * inv_scale_y));
        CV_Assert(!dsize.empty());
    } else {
        inv_scale_x = (double)dsize.width / ssize.width;
        inv_scale_y = (double)dsize.height / ssize.height;
        CV_Assert(inv_scale_x > 0);
        CV_Assert(inv_scale_y > 0);
    }
    if (interpolation == INTER_LINEAR_EXACT && (_src.depth() == CV_32F || _src.depth() == CV_64F))
        interpolation = INTER_LINEAR;  // depth not supported by the bit-exact path

    Mat src = _src.getMat();
    _dst.create(dsize, src.type());
    Mat dst = _dst.getMat();
    if (src.data == dst.data) src = src.clone();  // OpenCV keeps a reference to the source

    if (dsize == ssize) {
        src.copyTo(dst);
        return;
    }
    halResize(src, dst, inv_scale_x, inv_scale_y, interpolation);
}

}  // namespace CVLITE_NAMESPACE
