// cvlite linear filtering: getGaussianKernel, GaussianBlur, sepFilter2D, Sobel, Scharr,
// getDerivKernels, boxFilter.
//
// Port of the generic code paths of OpenCV 4.14 modules/imgproc/src/{filter.dispatch.cpp,
// filter.simd.hpp, smooth.dispatch.cpp, smooth.simd.hpp, fixedpoint.inl.hpp, deriv.cpp,
// box_filter.dispatch.cpp, box_filter.simd.hpp} (Apache-2.0).
//
// Bit-exactness notes
//  * Integer / fixed-point paths (8U/16U GaussianBlur, integer Sobel to 16S, integer box
//    sums) are exact by construction.
//  * Floating-point paths reproduce the exact operation order of OpenCV, including the
//    places where OpenCV's SIMD loop and its scalar tail evaluate *different* formulas
//    (e.g. SymmColumnVec_32s8u rounds in float while the tail rounds in integer).  For
//    those kernels cvlite emulates the vector width of the OpenCV dispatch target and
//    the tile decomposition of FilterEngine's parallel path (see detail_filter.hpp).
//  * FMA usage follows private.hpp (CVLITE_FMA): v_fma/v_muladd and GCC-contracted scalar
//    expressions of OpenCV's AVX2/NEON code are evaluated with detail::simd_fma.
#include "cvlite/imgproc.hpp"
#include "cvlite/detail_filter.hpp"

#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace CVLITE_NAMESPACE {

// =====================================================================================
// detail: SIMD geometry, threads, bordered source
// =====================================================================================
namespace detail {

static bool cpuHasAvx512Skx() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    static const bool has = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") &&
               __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl");
    }();
    return has;
#else
    return false;
#endif
}

int simdBytes(SimdModule m) {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__)
    (void)m;
    return 16;  // NEON
#else
    if (!kFma) return 16;  // SSE2/SSE4.1 dispatch (no FMA)
    if (m == SIMD_BOXFILTER && cpuHasAvx512Skx()) return 64;
    return 32;  // AVX2
#endif
}

int defaultNumThreads() {
    static const int n = [] {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            int c = CPU_COUNT(&set);
            if (c > 0) return c;
        }
#endif
        unsigned h = std::thread::hardware_concurrency();
        return h ? (int)h : 1;
    }();
    return n;
}

int workerThreads() {
    static const int n = [] {
        const char* e = std::getenv("CVLITE_NUM_THREADS");
        if (e && std::atoi(e) > 0) return std::atoi(e);
        return defaultNumThreads();
    }();
    return n;
}

bool memOverlap(const Mat& a, const Mat& b) {
    if (!a.data || !b.data) return false;
    const uchar* a0 = a.data;
    const uchar* a1 = a.data + (size_t)(a.rows - 1) * a.step + (size_t)a.cols * a.elemSize();
    const uchar* b0 = b.data;
    const uchar* b1 = b.data + (size_t)(b.rows - 1) * b.step + (size_t)b.cols * b.elemSize();
    // also consider the whole parent allocation when both are views of the same buffer
    if (a.datastart && a.datastart == b.datastart) return true;
    return a0 < b1 && b0 < a1;
}

BorderedSource::BorderedSource(const Mat& src, Size ks, Point an, int bt, bool isolated, const uchar* constPix,
                               const Mat* dst) {
    width = src.cols;
    height = src.rows;
    cn = src.channels();
    esz = (int)src.elemSize();
    depth = src.depth();
    ksize = ks;
    anchor = an;
    borderType = bt;
    whole = Size(src.cols, src.rows);
    ofs = Point(0, 0);
    if (!isolated) src.locateROI(whole, ofs);
    cpix.assign(esz, 0);
    if (constPix) std::memcpy(cpix.data(), constPix, esz);

    int W1 = width + ksize.width - 1;
    xtab.resize(W1);
    for (int j = 0; j < W1; j++) {
        int wx = ofs.x - anchor.x + j;
        if (wx >= 0 && wx < whole.width)
            xtab[j] = wx;
        else
            xtab[j] = borderType == BORDER_CONSTANT ? -1 : borderInterpolate(wx, whole.width, borderType);
    }
    base = src.data;
    step = src.step;
    x0 = ofs.x;
    y0 = ofs.y;

    if (dst && memOverlap(src, *dst)) {
        // Copy every source pixel the filter will read (FilterEngine reads rows ahead of
        // the rows it writes; cvlite simply works from a private copy).
        int minx = INT_MAX, maxx = -1, miny = INT_MAX, maxy = -1;
        for (int j = 0; j < W1; j++)
            if (xtab[j] >= 0) { minx = std::min(minx, xtab[j]); maxx = std::max(maxx, xtab[j]); }
        for (int vy = 0; vy < height + ksize.height - 1; vy++) {
            int wy = ofs.y - anchor.y + vy;
            if (wy < 0 || wy >= whole.height)
                wy = borderType == BORDER_CONSTANT ? -1 : borderInterpolate(wy, whole.height, borderType);
            if (wy >= 0) { miny = std::min(miny, wy); maxy = std::max(maxy, wy); }
        }
        if (maxx >= 0 && maxy >= 0) {
            holder.create(maxy - miny + 1, maxx - minx + 1, src.type());
            for (int r = 0; r < holder.rows; r++) std::memcpy(holder.ptr(r), pix(miny + r, minx), (size_t)holder.cols * esz);
            base = holder.data;
            step = holder.step;
            x0 = minx;
            y0 = miny;
        }
    }
}

void BorderedSource::row(int vy, uchar* out, int col0, int n) const {
    int W1 = width + ksize.width - 1;
    if (n < 0) n = W1 - col0;
    int wy = ofs.y - anchor.y + vy;
    if (wy < 0 || wy >= whole.height)
        wy = borderType == BORDER_CONSTANT ? -1 : borderInterpolate(wy, whole.height, borderType);
    if (wy < 0) {
        for (int j = 0; j < n; j++) std::memcpy(out + (size_t)j * esz, cpix.data(), esz);
        return;
    }
    // padded columns [a, b) map to consecutive parent columns
    int a = std::max(col0, anchor.x - ofs.x), b = std::min(col0 + n, whole.width - ofs.x + anchor.x);
    if (a > b) a = b = col0 + n;
    for (int j = col0; j < a; j++) {
        int wx = xtab[j];
        std::memcpy(out + (size_t)(j - col0) * esz, wx < 0 ? cpix.data() : pix(wy, wx), esz);
    }
    if (b > a) std::memcpy(out + (size_t)(a - col0) * esz, pix(wy, xtab[a]), (size_t)(b - a) * esz);
    for (int j = std::max(b, col0); j < col0 + n; j++) {
        int wx = xtab[j];
        std::memcpy(out + (size_t)(j - col0) * esz, wx < 0 ? cpix.data() : pix(wy, wx), esz);
    }
}

const uchar* BorderedSource::directRow(int vy, int col0, int n) const {
    int wy = ofs.y - anchor.y + vy;
    if (wy < 0 || wy >= whole.height) return nullptr;
    int jL = anchor.x - ofs.x, jR = whole.width - ofs.x + anchor.x;
    if (col0 < jL || col0 + n > jR) return nullptr;
    return pix(wy, xtab[col0]);
}

}  // namespace detail

namespace {

using detail::simd_fma;

enum { KERNEL_GENERAL = 0, KERNEL_SYMMETRICAL = 1, KERNEL_ASYMMETRICAL = 2, KERNEL_SMOOTH = 4, KERNEL_INTEGER = 8 };

// fused/plain multiply-add on the work type (integers are exact either way)
inline float madd(float a, float b, float c) { return simd_fma(a, b, c); }
inline double madd(double a, double b, double c) { return simd_fma(a, b, c); }
inline int madd(int a, int b, int c) { return a * b + c; }

inline double rawToDouble(uint64_t u) {
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

// =====================================================================================
// softdouble-exact Gaussian kernel (smooth.dispatch.cpp getGaussianKernelBitExact).
// softfloat's +,*,/, mulAdd and round-to-int are correctly rounded IEEE operations, so
// plain double arithmetic (compiled without contraction) reproduces them exactly; only
// exp() is OpenCV's own table/polynomial algorithm (softfloat.cpp f64_exp), ported here.
// =====================================================================================
static const uint64_t kExpTab[64] = {
    0x3ff0000000000000, 0x3ff02c9a3e778061, 0x3ff059b0d3158574, 0x3ff0874518759bc8, 0x3ff0b5586cf9890f,
    0x3ff0e3ec32d3d1a2, 0x3ff11301d0125b51, 0x3ff1429aaea92de0, 0x3ff172b83c7d517b, 0x3ff1a35beb6fcb75,
    0x3ff1d4873168b9aa, 0x3ff2063b88628cd6, 0x3ff2387a6e756238, 0x3ff26b4565e27cdd, 0x3ff29e9df51fdee1,
    0x3ff2d285a6e4030b, 0x3ff306fe0a31b715, 0x3ff33c08b26416ff, 0x3ff371a7373aa9cb, 0x3ff3a7db34e59ff7,
    0x3ff3dea64c123422, 0x3ff4160a21f72e2a, 0x3ff44e086061892d, 0x3ff486a2b5c13cd0, 0x3ff4bfdad5362a27,
    0x3ff4f9b2769d2ca7, 0x3ff5342b569d4f82, 0x3ff56f4736b527da, 0x3ff5ab07dd485429, 0x3ff5e76f15ad2148,
    0x3ff6247eb03a5585, 0x3ff6623882552225, 0x3ff6a09e667f3bcd, 0x3ff6dfb23c651a2f, 0x3ff71f75e8ec5f74,
    0x3ff75feb564267c9, 0x3ff7a11473eb0187, 0x3ff7e2f336cf4e62, 0x3ff82589994cce13, 0x3ff868d99b4492ed,
    0x3ff8ace5422aa0db, 0x3ff8f1ae99157736, 0x3ff93737b0cdc5e5, 0x3ff97d829fde4e50, 0x3ff9c49182a3f090,
    0x3ffa0c667b5de565, 0x3ffa5503b23e255d, 0x3ffa9e6b5579fdbf, 0x3ffae89f995ad3ad, 0x3ffb33a2b84f15fb,
    0x3ffb7f76f2fb5e47, 0x3ffbcc1e904bc1d2, 0x3ffc199bdd85529c, 0x3ffc67f12e57d14b, 0x3ffcb720dcef9069,
    0x3ffd072d4a07897c, 0x3ffd5818dcfba487, 0x3ffda9e603db3285, 0x3ffdfc97337b9b5f, 0x3ffe502ee78b3ff6,
    0x3ffea4afa2a490da, 0x3ffefa1bee615a27, 0x3fff50765b6e4540, 0x3fffa7c1819e90d8};

static double softExp(double x) {
    if (std::isnan(x)) return x;
    if (std::isinf(x)) return x > 0 ? x : 0.0;
    static const double PA0 = rawToDouble(0x3f83ce0f3e46f431);  // EXPPOLY_32F_A0
    static const double A5 = 1.0 / PA0, A4 = rawToDouble(0x3fe62e42fefa39f1) / PA0,
                        A3 = rawToDouble(0x3fcebfbdff82a45a) / PA0, A2 = rawToDouble(0x3fac6b08d81fec75) / PA0,
                        A1 = rawToDouble(0x3f83b2a72b4f3cd3) / PA0, A0 = rawToDouble(0x3f55e7aa1566c2a4) / PA0;
    static const double prescale = rawToDouble(0x3ff71547652b82fe) * 64.0;
    static const double postscale = 1.0 / 64.0;
    static const double maxval = 3000.0 * 64;
    uint64_t bits;
    std::memcpy(&bits, &x, 8);
    double x0;
    if ((int)((bits >> 52) & 0x7FF) > 1023 + 10)
        x0 = (bits >> 63) ? -maxval : maxval;
    else
        x0 = x * prescale;
    double r = std::nearbyint(x0);
    int val0 = (int)r;
    int t = (val0 >> 6) + 1023;
    t = t < 0 ? 0 : (t > 2047 ? 2047 : t);
    double buf = rawToDouble((uint64_t)t << 52);
    x0 = (x0 - r) * postscale;
    double poly = ((((A0 * x0 + A1) * x0 + A2) * x0 + A3) * x0 + A4) * x0 + A5;
    return buf * PA0 * rawToDouble(kExpTab[val0 & 63]) * poly;
}

static void gaussianKernelBitExact(std::vector<double>& result, int n, double sigma) {
    CV_Assert(n > 0);
    if (sigma <= 0) {
        static const double t1[] = {1.0};
        static const double t3[] = {0.25, 0.5, 0.25};
        static const double t5[] = {0.0625, 0.25, 0.375, 0.25, 0.0625};
        static const double t7[] = {0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125};
        static const double t9[] = {4 / 256., 13 / 256., 30 / 256., 51 / 256., 60 / 256., 51 / 256., 30 / 256., 13 / 256., 4 / 256.};
        const double* t = n == 1 ? t1 : n == 3 ? t3 : n == 5 ? t5 : n == 7 ? t7 : n == 9 ? t9 : nullptr;
        if (t) {
            result.assign(t, t + n);
            return;
        }
    }
    const double sd_0_15 = rawToDouble(0x3fc3333333333333), sd_0_35 = rawToDouble(0x3fd6666666666666);
    const double sd_minus_0_125 = rawToDouble(0xbfc0000000000000);
    double sigmaX = sigma > 0 ? sigma : std::fma((double)n, sd_0_15, sd_0_35);  // softfloat mulAdd
    double scale2X = sd_minus_0_125 / (sigmaX * sigmaX);
    int n2_ = (n - 1) / 2;
    std::vector<double> values(n2_ + 1);
    double sum = 0;
    for (int i = 0, x = 1 - n; i < n2_; i++, x += 2) {
        double t = softExp((double)(x * x) * scale2X);
        values[i] = t;
        sum += t;
    }
    sum *= 2.0;
    sum += 1.0;
    if ((n & 1) == 0) sum += 1.0;
    double mul1 = 1.0 / sum;
    result.resize(n);
    for (int i = 0; i < n2_; i++) {
        double t = values[i] * mul1;
        result[i] = t;
        result[n - 1 - i] = t;
    }
    result[n2_] = 1.0 * mul1;
    if ((n & 1) == 0) result[n2_ + 1] = result[n2_];
}

// getGaussianKernelFixedPoint_ED: error-diffusion quantisation to 'fractionBits'.
static void gaussianKernelFixedPoint(std::vector<int64_t>& result, const std::vector<double>& k, int fractionBits) {
    const int n = (int)k.size();
    CV_Assert((n & 1) == 1);
    int64_t fm = (int64_t)1 << fractionBits;
    double fmd = (double)fm;
    result.resize(n);
    int n2_ = n / 2;
    double err = 0;
    int64_t sum = 0;
    for (int i = 0; i < n2_; i++) {
        double adj_v = k[i] * fmd + err;
        int64_t v0 = (int64_t)std::nearbyint(adj_v);  // cvRound(softdouble): round half to even
        err = adj_v - (double)v0;
        result[i] = v0;
        result[n - 1 - i] = v0;
        sum += v0;
    }
    sum *= 2;
    result[n2_] = fm - sum;
}

static void createGaussianKernelSizes(int depth, Size& ksize, double& sigma1, double& sigma2) {
    if (sigma2 <= 0) sigma2 = sigma1;
    if (ksize.width <= 0 && sigma1 > 0) ksize.width = cvRound(sigma1 * (depth == CV_8U ? 3 : 4) * 2 + 1) | 1;
    if (ksize.height <= 0 && sigma2 > 0) ksize.height = cvRound(sigma2 * (depth == CV_8U ? 3 : 4) * 2 + 1) | 1;
    CV_Assert(ksize.width > 0 && ksize.width % 2 == 1 && ksize.height > 0 && ksize.height % 2 == 1);
    sigma1 = std::max(sigma1, 0.);
    sigma2 = std::max(sigma2, 0.);
}

// =====================================================================================
// Kernel analysis (filter.dispatch.cpp getKernelType)
// =====================================================================================
static int getKernelType(const Mat& _kernel, Point anchor) {
    CV_Assert(_kernel.channels() == 1);
    int sz = _kernel.rows * _kernel.cols;
    Mat kernel;
    _kernel.convertTo(kernel, CV_64F);
    const double* coeffs = kernel.ptr<double>();
    double sum = 0;
    int type = KERNEL_SMOOTH + KERNEL_INTEGER;
    if ((_kernel.rows == 1 || _kernel.cols == 1) && anchor.x * 2 + 1 == _kernel.cols && anchor.y * 2 + 1 == _kernel.rows)
        type |= (KERNEL_SYMMETRICAL + KERNEL_ASYMMETRICAL);
    for (int i = 0; i < sz; i++) {
        double a = coeffs[i], b = coeffs[sz - i - 1];
        if (a != b) type &= ~KERNEL_SYMMETRICAL;
        if (a != -b) type &= ~KERNEL_ASYMMETRICAL;
        if (a < 0) type &= ~KERNEL_SMOOTH;
        if (a != saturate_cast<int>(a)) type &= ~KERNEL_INTEGER;
        sum += a;
    }
    if (std::fabs(sum - 1) > FLT_EPSILON * (std::fabs(sum) + 1)) type &= ~KERNEL_SMOOTH;
    return type;
}

static bool createBitExactKernel_32S(const Mat& kernel, Mat& kernel_dst, int bits) {
    kernel.convertTo(kernel_dst, CV_32S, (1 << bits));
    Mat kernel_64f;
    kernel.convertTo(kernel_64f, CV_64F, (1 << bits));
    int ksize = (int)kernel.total();
    const double eps = 10 * FLT_EPSILON * (1 << bits);
    for (int i = 0; i < ksize; i++) {
        int bitExactValue = kernel_dst.at<int>(i);
        double approxValue = kernel_64f.at<double>(i);
        if (std::fabs(approxValue - bitExactValue) > eps) return false;
    }
    return true;
}

// =====================================================================================
// Row filters.  S points at the first padded source element (virtual column x-anchor.x)
// of the current segment, D receives W = segWidth*cn elements.
// =====================================================================================

// ---------------------------------------------------------------------------------
// Evaluation-order model of OpenCV's compiled scalar loops.
//
// OpenCV's row/column filter templates consist of a SIMD part (v_muladd/v_fma: fused), a
// 4-way unrolled scalar loop and a final scalar loop.  How the compiler evaluates the
// scalar loops determines the last bit of float results.  For the reference build (GCC,
// AVX2 dispatch, -ffp-contract=fast, generic tuning that avoids loop-carried FMA chains)
// the following was established by probing every instantiation and by disassembly:
//   * the first product with an addend (k0*S0 + delta) is fused,
//   * loop-carried accumulations  s += k*x  are NOT fused in the unrolled loops,
//   * in the final loop GCC may vectorise the k-loop by V lanes: the first
//     floor(n/V)*V terms are added in order without fusion, the remaining ones fused.
// 'plainTerms' below is the number of leading accumulation terms evaluated unfused.
// With CVLITE_FMA=0 every madd() is unfused anyway (SSE-only builds / ARMv7).
// ---------------------------------------------------------------------------------
enum AccRule { ACC_FUSED, ACC_PLAIN, ACC_V2, ACC_V4 };
static inline int plainTerms(AccRule r, int n) {
    switch (r) {
    case ACC_FUSED: return 0;
    case ACC_PLAIN: return n;
    case ACC_V2: return n / 2 * 2;
    default: return n / 4 * 4;
    }
}
template <typename T> static inline T accum(T s, T w, T x, bool plain) { return plain ? s + w * x : madd(w, x, s); }

// RowFilter<ST,DT,VecOp>:  s = k0*S0;  s (+)= k_k*S_k.   [0,iv): SIMD (fused),
// [iv,ue): 4-way unrolled loop, [ue,W): final loop.  Loops are ordered k-outer/i-inner so
// that the compiler can vectorise them; the per-element operation sequence is unchanged.
template <typename ST, typename DT>
static void rowGeneric(const ST* S, DT* D, int W, int cn, const DT* kx, int ksize, int iv, AccRule unrolledRule, AccRule finalRule) {
    int ue = iv;
    while (ue <= W - 4) ue += 4;
    int n = ksize - 1;
    const int ra[3] = {0, iv, ue}, rb[3] = {iv, ue, W}, rm[3] = {0, plainTerms(unrolledRule, n), plainTerms(finalRule, n)};
    for (int r = 0; r < 3; r++) {
        int a = ra[r], b = rb[r], m = rm[r];
        if (a >= b) continue;
        const DT k0 = kx[0];
        for (int i = a; i < b; i++) D[i] = k0 * (DT)S[i];
        for (int k = 1; k < ksize; k++) {
            const ST* sk = S + k * cn;
            const DT kk = kx[k];
            if (k - 1 < m)
                for (int i = a; i < b; i++) D[i] = D[i] + kk * (DT)sk[i];
            else
                for (int i = a; i < b; i++) D[i] = madd(kk, (DT)sk[i], D[i]);
        }
    }
}

// SymmRowSmallFilter<float,float,SymmRowSmallVec_32f>: the vector part and the scalar
// part use different (but individually well-defined) formulas.
static void rowSymmSmall32f(const float* Sp, float* D, int W, int cn, const float* kernel, int ksize, int symType, int lanes) {
    int ksize2 = ksize / 2;
    const float* kx = kernel + ksize2;
    const float* S = Sp + ksize2 * cn;  // S[i] = centre element
    bool symm = (symType & KERNEL_SYMMETRICAL) != 0;
    int i = 0;
    // ---- vector part (SymmRowSmallVec_32f) ----
    int iv = 0;
    if (ksize == 3 || ksize == 5) iv = (W / lanes) * lanes;
    if (ksize != 1) {
        if (symm) {
            if (ksize == 3) {
                if (std::fabs(kx[0]) == 2 && kx[1] == 1) {
                    for (; i < iv; i++) {
                        float x = S[i], a = S[i - cn] + S[i + cn];
                        if (detail::kFma) D[i] = simd_fma(x, kx[0], a);
                        else D[i] = kx[0] > 0 ? (a + x) + x : a - (x + x);
                    }
                } else {
                    for (; i < iv; i++) D[i] = madd(S[i], kx[0], (S[i - cn] + S[i + cn]) * kx[1]);
                }
            } else if (ksize == 5) {
                if (kx[0] == -2 && kx[1] == 0 && kx[2] == 1) {
                    for (; i < iv; i++) {
                        float x = S[i], a = S[i - 2 * cn] + S[i + 2 * cn];
                        D[i] = detail::kFma ? simd_fma(x, -2.f, a) : a - (x + x);
                    }
                } else {
                    for (; i < iv; i++)
                        D[i] = madd(S[i + 2 * cn] + S[i - 2 * cn], kx[2], madd(S[i], kx[0], (S[i - cn] + S[i + cn]) * kx[1]));
                }
            }
        } else {
            if (ksize == 3) {
                if (kx[0] == 0 && kx[1] == 1)
                    for (; i < iv; i++) D[i] = S[i + cn] - S[i - cn];
                else
                    for (; i < iv; i++) D[i] = (S[i + cn] - S[i - cn]) * kx[1];
            } else if (ksize == 5) {
                for (; i < iv; i++)
                    D[i] = madd(S[i + 2 * cn] - S[i - 2 * cn], kx[2], (S[i + cn] - S[i - cn]) * kx[1]);
            }
        }
    }
    // ---- scalar part (SymmRowSmallFilter) ----
    if (symm) {
        if (ksize == 1 && kx[0] == 1) {
            for (; i <= W - 2; i += 2) { D[i] = S[i]; D[i + 1] = S[i + 1]; }
        } else if (ksize == 3) {
            if (kx[0] == 2 && kx[1] == 1)
                for (; i <= W - 2; i += 2)
                    for (int t = 0; t < 2; t++) D[i + t] = madd(S[i + t], 2.f, S[i + t - cn]) + S[i + t + cn];
            else if (kx[0] == -2 && kx[1] == 1)
                for (; i <= W - 2; i += 2)
                    for (int t = 0; t < 2; t++) D[i + t] = madd(-S[i + t], 2.f, S[i + t - cn]) + S[i + t + cn];
            else {
                float k0 = kx[0], k1 = kx[1];
                for (; i <= W - 2; i += 2)
                    for (int t = 0; t < 2; t++) D[i + t] = madd(S[i + t], k0, (S[i + t - cn] + S[i + t + cn]) * k1);
            }
        } else if (ksize == 5) {
            float k0 = kx[0], k1 = kx[1], k2 = kx[2];
            if (k0 == -2 && k1 == 0 && k2 == 1)
                for (; i <= W - 2; i += 2)
                    for (int t = 0; t < 2; t++) D[i + t] = madd(-2.f, S[i + t], S[i + t - 2 * cn]) + S[i + t + 2 * cn];
            else
                for (; i <= W - 2; i += 2)
                    for (int t = 0; t < 2; t++) {
                        int j = i + t;
                        D[j] = madd(S[j - 2 * cn] + S[j + 2 * cn], k2, madd(S[j], k0, (S[j - cn] + S[j + cn]) * k1));
                    }
        }
        // final loop: GCC vectorises the k-loop by 2 (first floor(n/2)*2 terms unfused)
        int m = plainTerms(ACC_V2, ksize2);
        for (; i < W; i++) {
            float s0 = kx[0] * S[i];
            for (int k = 1, j = cn; k <= ksize2; k++, j += cn) s0 = accum(s0, kx[k], S[i + j] + S[i - j], k - 1 < m);
            D[i] = s0;
        }
    } else {
        if (ksize == 3) {
            if (kx[0] == 0 && kx[1] == 1)
                for (; i <= W - 2; i += 2) { D[i] = S[i + cn] - S[i - cn]; D[i + 1] = S[i + 1 + cn] - S[i + 1 - cn]; }
            else {
                float k1 = kx[1];
                for (; i <= W - 2; i += 2) { D[i] = (S[i + cn] - S[i - cn]) * k1; D[i + 1] = (S[i + 1 + cn] - S[i + 1 - cn]) * k1; }
            }
        } else if (ksize == 5) {
            float k1 = kx[1], k2 = kx[2];
            for (; i <= W - 2; i += 2)
                for (int t = 0; t < 2; t++) {
                    int j = i + t;
                    D[j] = madd(S[j + cn] - S[j - cn], k1, (S[j + 2 * cn] - S[j - 2 * cn]) * k2);
                }
        }
        int m = plainTerms(ACC_V2, ksize2);
        for (; i < W; i++) {
            float s0 = kx[0] * S[i];
            for (int k = 1, j = cn; k <= ksize2; k++, j += cn) s0 = accum(s0, kx[k], S[i + j] - S[i - j], k - 1 < m);
            D[i] = s0;
        }
    }
}

// =====================================================================================
// Column filters.  src[k] (k = 0..ksize-1) are buffer rows, D receives W elements.
// =====================================================================================
template <typename DT> struct CastF {  // Cast<float/double, DT>
    template <typename T> DT operator()(T v) const { return saturate_cast<DT>(v); }
};

// ColumnFilter (non-symmetric kernel, ColumnNoVec):  s = fma(k0, S0, delta);  s (+)= k_k*S_k
// [0,ue): 4-way unrolled loop, [ue,W): final loop.
template <typename ST, typename DT>
static void colGeneric(const ST* const* src, DT* D, int W, const ST* ky, int ksize, ST delta, AccRule unrolledRule, AccRule finalRule) {
    int ue = 0;
    while (ue <= W - 4) ue += 4;
    int n = ksize - 1;
    thread_local std::vector<ST> accbuf;
    accbuf.resize(W);
    ST* acc = accbuf.data();
    const int ra[2] = {0, ue}, rb[2] = {ue, W}, rm[2] = {plainTerms(unrolledRule, n), plainTerms(finalRule, n)};
    for (int r = 0; r < 2; r++) {
        int a = ra[r], b = rb[r], m = rm[r];
        if (a >= b) continue;
        const ST* s0 = src[0];
        for (int i = a; i < b; i++) acc[i] = madd(ky[0], s0[i], delta);
        for (int k = 1; k < ksize; k++) {
            const ST* sk = src[k];
            const ST kk = ky[k];
            if (k - 1 < m)
                for (int i = a; i < b; i++) acc[i] = acc[i] + kk * sk[i];
            else
                for (int i = a; i < b; i++) acc[i] = madd(kk, sk[i], acc[i]);
        }
    }
    for (int i = 0; i < W; i++) D[i] = saturate_cast<DT>(acc[i]);
}

// SymmColumnFilter: [0,iv) SIMD part (fused chain), then unrolled / final scalar loops.
//   symmetric : s = fma(k0, S0, delta);  s (+)= k_k*(S_k + S_-k)
//   asymmetric: s = delta;               s (+)= k_k*(S_k - S_-k)
template <typename ST, typename DT>
static void colSymm(const ST* const* src, DT* D, int W, const ST* kernel, int ksize, ST delta, bool symm, int iv, AccRule unrolledRule,
                    AccRule finalRule) {
    int ksize2 = ksize / 2;
    const ST* ky = kernel + ksize2;
    const ST* const* S = src + ksize2;
    int ue = iv;
    while (ue <= W - 4) ue += 4;
    int n = ksize2;
    thread_local std::vector<ST> accbuf;
    accbuf.resize(W);
    ST* acc = accbuf.data();
    const int ra[3] = {0, iv, ue}, rb[3] = {iv, ue, W}, rm[3] = {0, plainTerms(unrolledRule, n), plainTerms(finalRule, n)};
    for (int r = 0; r < 3; r++) {
        int a = ra[r], b = rb[r], m = rm[r];
        if (a >= b) continue;
        if (symm) {
            const ST* sc = S[0];
            for (int i = a; i < b; i++) acc[i] = madd(ky[0], sc[i], delta);
        } else {
            for (int i = a; i < b; i++) acc[i] = delta;
        }
        for (int k = 1; k <= ksize2; k++) {
            const ST* sp = S[k];
            const ST* sm = S[-k];
            const ST kk = ky[k];
            bool plain = k - 1 < m;
            if (symm) {
                if (plain) for (int i = a; i < b; i++) acc[i] = acc[i] + kk * (sp[i] + sm[i]);
                else for (int i = a; i < b; i++) acc[i] = madd(kk, sp[i] + sm[i], acc[i]);
            } else {
                if (plain) for (int i = a; i < b; i++) acc[i] = acc[i] + kk * (sp[i] - sm[i]);
                else for (int i = a; i < b; i++) acc[i] = madd(kk, sp[i] - sm[i], acc[i]);
            }
        }
    }
    for (int i = 0; i < W; i++) D[i] = saturate_cast<DT>(acc[i]);
}

// SymmColumnSmallFilter<Cast<float,float>, SymmColumnSmallVec_32f> (ksize == 3)
static void colSymmSmall32f(const float* const* src, float* D, int W, const float* kernel, float delta, bool symm, int lanes) {
    const float* ky = kernel + 1;
    const float* S0 = src[0];
    const float* S1 = src[1];
    const float* S2 = src[2];
    int iv = (W / lanes) * lanes, i = 0;
    // vector part
    if (symm) {
        if (std::fabs(ky[0]) == 2 && ky[1] == 1) {
            for (; i < iv; i++) {
                float x = S1[i], a = (S0[i] + S2[i]) + delta;
                if (detail::kFma) D[i] = simd_fma(x, ky[0], a);
                else D[i] = ky[0] > 0 ? (a + x) + x : a - (x + x);
            }
        } else {
            for (; i < iv; i++) D[i] = madd(S0[i] + S2[i], ky[1], madd(S1[i], ky[0], delta));
        }
    } else {
        const float *A = S0, *B = S2;
        if (std::fabs(ky[1]) == 1 && ky[1] == -ky[-1]) {
            if (ky[1] < 0) std::swap(A, B);
            for (; i < iv; i++) D[i] = (B[i] - A[i]) + delta;
        } else {
            for (; i < iv; i++) D[i] = madd(S2[i] - S0[i], ky[1], delta);
        }
    }
    // scalar part
    float f0 = ky[0], f1 = ky[1];
    if (symm) {
        if (f0 == 2 && f1 == 1)
            for (; i < W; i++) D[i] = (madd(S1[i], 2.f, S0[i]) + S2[i]) + delta;
        else if (f0 == -2 && f1 == 1)
            for (; i < W; i++) D[i] = (madd(-S1[i], 2.f, S0[i]) + S2[i]) + delta;
        else
            for (; i < W; i++) D[i] = madd(S0[i] + S2[i], f1, S1[i] * f0) + delta;
    } else {
        if (f0 == 0 && (f1 == 1 || f1 == -1)) {
            const float *A = S0, *B = S2;
            if (f1 < 0) std::swap(A, B);
            for (; i < W; i++) D[i] = (B[i] - A[i]) + delta;
        } else
            for (; i < W; i++) D[i] = madd(S2[i] - S0[i], f1, delta);
    }
}

// SymmColumnFilter / SymmColumnSmallFilter <FixedPtCastEx<int,uchar>, SymmColumnVec_32s8u>
// (bit-exact 8U path).  The vector part works in float and rounds half-to-even, the
// scalar part is exact integer with round-half-up.
static void col32s8u(const int* const* src, uchar* D, int W, const int* kernel, int ksize, int bits, double delta_scaled,
                     bool symm, int vbytes) {
    int ksize2 = ksize / 2;
    const int* ky = kernel + ksize2;
    const int* const* S = src + ksize2;
    int i = 0;
    if (ksize != 1) {
        // SymmColumnVec_32s8u: kernel/(1<<bits) in float, delta/(1<<bits)
        float kf[64];
        CV_Assert(ksize2 < 64);
        double inv = 1. / (1 << bits);
        for (int k = 0; k <= ksize2; k++) kf[k] = (float)ky[k] * (float)inv;  // cvt_32f: fma(x, a, 0) == x*a (exact)
        float d = (float)(delta_scaled / (1 << bits));
        int L8 = vbytes, L16 = vbytes / 2;
        int iv = 0;
        while (iv <= W - L8) iv += L8;
        if (iv <= W - L16) iv += L16;
        for (; i < iv; i++) {
            float s;
            if (symm) {
                s = madd((float)S[0][i], kf[0], d);
                for (int k = 1; k <= ksize2; k++) s = madd((float)(S[k][i] + S[-k][i]), kf[k], s);
            } else {
                s = madd((float)(S[1][i] - S[-1][i]), kf[1], d);
                for (int k = 2; k <= ksize2; k++) s = madd((float)(S[k][i] - S[-k][i]), kf[k], s);
            }
            D[i] = saturate_cast<uchar>(cvRound(s));
        }
    }
    int idelta = saturate_cast<int>(delta_scaled);
    int DELTA = bits ? 1 << (bits - 1) : 0;
    for (; i < W; i++) {
        int s0;
        if (symm) {
            s0 = ky[0] * S[0][i] + idelta;
            for (int k = 1; k <= ksize2; k++) s0 += ky[k] * (S[k][i] + S[-k][i]);
        } else {
            s0 = idelta;
            for (int k = 1; k <= ksize2; k++) s0 += ky[k] * (S[k][i] - S[-k][i]);
        }
        D[i] = saturate_cast<uchar>((s0 + DELTA) >> bits);
    }
}

// ColumnFilter<FixedPtCastEx<int,uchar>> for non-symmetric bit-exact kernels (all scalar)
static void colGeneric32s8u(const int* const* src, uchar* D, int W, const int* ky, int ksize, int bits, double delta_scaled) {
    int idelta = saturate_cast<int>(delta_scaled);
    int DELTA = bits ? 1 << (bits - 1) : 0;
    for (int i = 0; i < W; i++) {
        int s0 = ky[0] * src[0][i] + idelta;
        for (int k = 1; k < ksize; k++) s0 += ky[k] * src[k][i];
        D[i] = saturate_cast<uchar>((s0 + DELTA) >> bits);
    }
}

// SymmColumnSmallFilter<Cast<int,short>, SymmColumnSmallVec_32s16s> (8U->16S, ksize 3, integer kernel)
static void col32s16sSmall(const int* const* src, short* D, int W, const int* kernel, double delta, bool symm, int vbytes) {
    const int* ky = kernel + 1;
    const int* S0 = src[0];
    const int* S1 = src[1];
    const int* S2 = src[2];
    // vector op parameters
    float kf0 = (float)ky[0], kf1 = (float)ky[1], kfm1 = (float)ky[-1];
    float df = (float)delta;
    int d = cvRound(df);
    int L16 = vbytes / 2, L32 = vbytes / 4;
    int i = 0;
    auto sat16 = [](int v) { return saturate_cast<short>(v); };
    // chunk boundaries
    int e1 = 0;
    while (e1 <= W - 2 * L16) e1 += 2 * L16;
    int e2 = e1;
    if (e2 <= W - L16) e2 += L16;
    int e3 = e2;
    if (e3 <= W - L32) e3 += L32;
    if (symm) {
        if (kf0 == 2 && kf1 == 1) {
            for (; i < e2; i++) D[i] = sat16((int)sat16((S0[i] + S2[i]) + (S1[i] + S1[i])) + d);
            for (; i < e3; i++) D[i] = sat16(((S0[i] + S2[i]) + d) + (S1[i] + S1[i]));
        } else if (kf0 == -2 && kf1 == 1) {
            for (; i < e2; i++) D[i] = sat16((int)sat16((S0[i] + S2[i]) - (S1[i] + S1[i])) + d);
            for (; i < e3; i++) D[i] = sat16(((S0[i] + S2[i]) + d) - (S1[i] + S1[i]));
        } else {
#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)
            if (kf0 == (float)((int)kf0) && kf1 == (float)((int)kf1)) {
                for (; i < e3; i++) D[i] = sat16((S0[i] + S2[i]) * (int)kf1 + (S1[i] * (int)kf0 + d));
            } else
#endif
                for (; i < e3; i++)
                    D[i] = sat16(cvRound(madd((float)(S0[i] + S2[i]), kf1, madd((float)S1[i], kf0, df))));
        }
    } else {
        if (std::fabs(kf1) == 1 && kf1 == -kfm1) {
            const int *A = S0, *B = S2;
            if (kf1 < 0) std::swap(A, B);
            for (; i < e2; i++) D[i] = sat16((int)sat16(B[i] - A[i]) + d);
            for (; i < e3; i++) D[i] = sat16((B[i] - A[i]) + d);
        } else {
            for (; i < e3; i++) D[i] = sat16(cvRound(madd((float)(S2[i] - S0[i]), kf1, df)));
        }
    }
    // scalar part (integer)
    int idelta = saturate_cast<int>(delta);
    int f0 = ky[0], f1 = ky[1];
    if (symm) {
        if (f0 == 2 && f1 == 1)
            for (; i < W; i++) D[i] = sat16(S0[i] + S1[i] * 2 + S2[i] + idelta);
        else if (f0 == -2 && f1 == 1)
            for (; i < W; i++) D[i] = sat16(S0[i] - S1[i] * 2 + S2[i] + idelta);
        else
            for (; i < W; i++) D[i] = sat16((S0[i] + S2[i]) * f1 + S1[i] * f0 + idelta);
    } else {
        if (f0 == 0 && (f1 == 1 || f1 == -1)) {
            const int *A = S0, *B = S2;
            if (f1 < 0) std::swap(A, B);
            for (; i < W; i++) D[i] = sat16(B[i] - A[i] + idelta);
        } else
            for (; i < W; i++) D[i] = sat16((S2[i] - S0[i]) * f1 + idelta);
    }
}

// =====================================================================================
// Separable linear filter engine (createSeparableLinearFilter + FilterEngine::apply)
// =====================================================================================
enum RowKind { ROW_GENERIC, ROW_SYMM_SMALL_32F };
enum ColKind { COL_GENERIC, COL_SYMM, COL_SYMM_SMALL_32F, COL_32S8U, COL_32S8U_GENERIC, COL_32S16S_SMALL };

struct SepFilter {
    int stype, dtype, btype;
    int sdepth, ddepth, bdepth, cn;
    Mat rowKernel, columnKernel;  // converted kernels (bdepth)
    int kw, kh;
    Point anchor;
    int rtype, ctype;
    int bits;
    double delta;  // already scaled by (1<<bits) in bit-exact mode
    RowKind rowKind;
    ColKind colKind;
};

static SepFilter createSeparableLinearFilter(int _srcType, int _dstType, const Mat& _rowKernel, const Mat& _columnKernel,
                                             Point _anchor, double _delta) {
    SepFilter f;
    f.stype = CV_MAT_TYPE(_srcType);
    f.dtype = CV_MAT_TYPE(_dstType);
    f.sdepth = CV_MAT_DEPTH(f.stype);
    f.ddepth = CV_MAT_DEPTH(f.dtype);
    f.cn = CV_MAT_CN(f.stype);
    CV_Assert(f.cn == CV_MAT_CN(f.dtype));
    int rsize = _rowKernel.rows + _rowKernel.cols - 1;
    int csize = _columnKernel.rows + _columnKernel.cols - 1;
    if (_anchor.x < 0) _anchor.x = rsize / 2;
    if (_anchor.y < 0) _anchor.y = csize / 2;
    f.rtype = getKernelType(_rowKernel, _rowKernel.rows == 1 ? Point(_anchor.x, 0) : Point(0, _anchor.x));
    f.ctype = getKernelType(_columnKernel, _columnKernel.rows == 1 ? Point(_anchor.y, 0) : Point(0, _anchor.y));
    bool isBitExactMode = false;
    int bdepth = std::max(CV_32F, std::max(f.sdepth, f.ddepth));
    int bits = 0;
    if (f.sdepth == CV_8U &&
        ((f.rtype == KERNEL_SMOOTH + KERNEL_SYMMETRICAL && f.ctype == KERNEL_SMOOTH + KERNEL_SYMMETRICAL && f.ddepth == CV_8U) ||
         ((f.rtype & (KERNEL_SYMMETRICAL + KERNEL_ASYMMETRICAL)) && (f.ctype & (KERNEL_SYMMETRICAL + KERNEL_ASYMMETRICAL)) &&
          (f.rtype & f.ctype & KERNEL_INTEGER) && f.ddepth == CV_16S))) {
        int bits_ = f.ddepth == CV_8U ? 8 : 0;
        Mat rk, ck;
        bool okR = createBitExactKernel_32S(_rowKernel, rk, bits_);
        bool okC = createBitExactKernel_32S(_columnKernel, ck, bits_);
        if (okR && okC) {
            bdepth = CV_32S;
            bits = bits_ * 2;
            _delta *= (1 << bits);
            isBitExactMode = true;
            f.rowKernel = rk;
            f.columnKernel = ck;
        }
    }
    if (!isBitExactMode) {
        if (_rowKernel.type() != bdepth) _rowKernel.convertTo(f.rowKernel, bdepth);
        else f.rowKernel = _rowKernel;
        if (_columnKernel.type() != bdepth) _columnKernel.convertTo(f.columnKernel, bdepth);
        else f.columnKernel = _columnKernel;
    }
    if (!f.rowKernel.isContinuous()) f.rowKernel = f.rowKernel.clone();
    if (!f.columnKernel.isContinuous()) f.columnKernel = f.columnKernel.clone();
    f.bdepth = bdepth;
    f.btype = CV_MAKETYPE(bdepth, f.cn);
    f.bits = bits;
    f.delta = _delta;
    f.kw = rsize;
    f.kh = csize;
    f.anchor = _anchor;

    // ---- row filter selection (getLinearRowFilter) ----
    int sd = f.sdepth, bd = bdepth;
    bool supportedRow = (sd == CV_8U && (bd == CV_32S || bd == CV_32F || bd == CV_64F)) ||
                        (sd == CV_16U && (bd == CV_32F || bd == CV_64F)) || (sd == CV_16S && (bd == CV_32F || bd == CV_64F)) ||
                        (sd == CV_32F && (bd == CV_32F || bd == CV_64F)) || (sd == CV_64F && bd == CV_64F);
    if (!supportedRow) CV_Error(Error::StsNotImplemented, "Unsupported combination of source format and buffer format");
    f.rowKind = ROW_GENERIC;
    if ((f.rtype & (KERNEL_SYMMETRICAL | KERNEL_ASYMMETRICAL)) != 0 && rsize <= 5 && sd == CV_32F && bd == CV_32F)
        f.rowKind = ROW_SYMM_SMALL_32F;

    // ---- column filter selection (getLinearColumnFilter) ----
    int dd = f.ddepth;
    bool symmOrAsym = (f.ctype & (KERNEL_SYMMETRICAL | KERNEL_ASYMMETRICAL)) != 0;
    bool supportedCol;
    if (!symmOrAsym)
        supportedCol = (dd == CV_8U && (bd == CV_32S || bd == CV_32F || bd == CV_64F)) || (dd == CV_16U && (bd == CV_32F || bd == CV_64F)) ||
                       (dd == CV_16S && (bd == CV_32F || bd == CV_64F)) || (dd == CV_32F && bd == CV_32F) || (dd == CV_64F && bd == CV_64F);
    else
        supportedCol = (dd == CV_8U && (bd == CV_32S || bd == CV_32F || bd == CV_64F)) || (dd == CV_16U && (bd == CV_32F || bd == CV_64F)) ||
                       (dd == CV_16S && (bd == CV_32S || bd == CV_32F || bd == CV_64F)) || (dd == CV_32F && bd == CV_32F) ||
                       (dd == CV_64F && bd == CV_64F);
    if (!supportedCol) CV_Error(Error::StsNotImplemented, "Unsupported combination of buffer format and destination format");
    if (!symmOrAsym) {
        f.colKind = (dd == CV_8U && bd == CV_32S) ? COL_32S8U_GENERIC : COL_GENERIC;
    } else if (csize == 3 && dd == CV_8U && bd == CV_32S) {
        f.colKind = COL_32S8U;
    } else if (csize == 3 && dd == CV_16S && bd == CV_32S && bits == 0) {
        f.colKind = COL_32S16S_SMALL;
    } else if (csize == 3 && dd == CV_32F && bd == CV_32F) {
        f.colKind = COL_SYMM_SMALL_32F;
    } else if (dd == CV_8U && bd == CV_32S) {
        f.colKind = COL_32S8U;
    } else {
        f.colKind = COL_SYMM;  // includes 32S->16S (ColumnNoVec, integer)
    }
    return f;
}

// End of the SIMD part of the row vector ops (RowVec_8u32f, RowVec_16s32f, RowVec_32f).
static int rowVecEnd(int sdepth, int bdepth, int W, int vbytes) {
    int L8 = vbytes, L16 = vbytes / 2, L32 = vbytes / 4, i = 0;
    if (sdepth == CV_8U && bdepth == CV_32F) return W / L8 * L8;
    if (sdepth == CV_16S && bdepth == CV_32F) {
        while (i <= W - 2 * L16) i += 2 * L16;
        if (i <= W - L16) i += L16;
        if (i <= W - L32) i += L32;
        return i;
    }
    if (sdepth == CV_32F && bdepth == CV_32F) return W / L32 * L32;
    return 0;  // RowNoVec
}

// Applies the row filter to one padded source segment.
static void applyRow(const SepFilter& f, const uchar* S, uchar* D, int segW) {
    int W = segW * f.cn, cn = f.cn;
    int vbytes = detail::simdBytes(detail::SIMD_FILTER);
    if (f.rowKind == ROW_SYMM_SMALL_32F) {
        rowSymmSmall32f((const float*)S, (float*)D, W, cn, f.rowKernel.ptr<float>(), f.kw, f.rtype, vbytes / 4);
        return;
    }
    int iv = rowVecEnd(f.sdepth, f.bdepth, W, vbytes);
    AccRule ru = ACC_PLAIN, rf = ACC_PLAIN;
    if (f.sdepth == CV_32F && f.bdepth == CV_32F) rf = ACC_V4;
    if (f.sdepth == CV_64F) ru = rf = ACC_V2;
    switch (f.sdepth * 8 + f.bdepth) {
    case CV_8U * 8 + CV_32S: rowGeneric((const uchar*)S, (int*)D, W, cn, f.rowKernel.ptr<int>(), f.kw, 0, ru, rf); break;
    case CV_8U * 8 + CV_32F: rowGeneric((const uchar*)S, (float*)D, W, cn, f.rowKernel.ptr<float>(), f.kw, iv, ru, rf); break;
    case CV_8U * 8 + CV_64F: rowGeneric((const uchar*)S, (double*)D, W, cn, f.rowKernel.ptr<double>(), f.kw, iv, ru, rf); break;
    case CV_16U * 8 + CV_32F: rowGeneric((const ushort*)S, (float*)D, W, cn, f.rowKernel.ptr<float>(), f.kw, iv, ru, rf); break;
    case CV_16U * 8 + CV_64F: rowGeneric((const ushort*)S, (double*)D, W, cn, f.rowKernel.ptr<double>(), f.kw, iv, ru, rf); break;
    case CV_16S * 8 + CV_32F: rowGeneric((const short*)S, (float*)D, W, cn, f.rowKernel.ptr<float>(), f.kw, iv, ru, rf); break;
    case CV_16S * 8 + CV_64F: rowGeneric((const short*)S, (double*)D, W, cn, f.rowKernel.ptr<double>(), f.kw, iv, ru, rf); break;
    case CV_32F * 8 + CV_32F: rowGeneric((const float*)S, (float*)D, W, cn, f.rowKernel.ptr<float>(), f.kw, iv, ru, rf); break;
    case CV_32F * 8 + CV_64F: rowGeneric((const float*)S, (double*)D, W, cn, f.rowKernel.ptr<double>(), f.kw, iv, ru, rf); break;
    case CV_64F * 8 + CV_64F: rowGeneric((const double*)S, (double*)D, W, cn, f.rowKernel.ptr<double>(), f.kw, iv, ru, rf); break;
    default: CV_Error(Error::StsNotImplemented, "row filter");
    }
}

// End of the SIMD part of the column vector ops.
static int colVecEnd(int bdepth, int ddepth, int ksize, int W, int vbytes) {
    int L8 = vbytes, L16 = vbytes / 2, L32 = vbytes / 4, i = 0;
    if (bdepth == CV_32F && ddepth == CV_32F) return W / L32 * L32;                 // SymmColumnVec_32f
    if (bdepth == CV_32F && ddepth == CV_8U) return ksize == 1 ? 0 : W / L8 * L8;   // SymmColumnVec_32f8u
    if (bdepth == CV_32F && ddepth == CV_16S) {                                     // SymmColumnVec_32f16s
        if (ksize == 1) return 0;
        while (i <= W - 2 * L16) i += 2 * L16;
        if (i <= W - L16) i += L16;
        if (i <= W - L32) i += L32;
        return i;
    }
    return 0;  // ColumnNoVec
}

template <typename ST, typename DT>
static void applyColT(const SepFilter& f, const uchar* const* rows, uchar* D, int W) {
    const ST* const* src = (const ST* const*)rows;
    ST delta = saturate_cast<ST>(f.delta);
    // Per-instantiation rules of the reference build (see "Evaluation-order model" above):
    //   float -> float      : unrolled plain, final plain
    //   float -> 8U/16U/16S : unrolled fused (conversion prevents SLP vectorisation), final plain
    //   double              : unrolled plain, final k-loop vectorised (x4 generic, x2 symmetric)
    bool isDouble = sizeof(ST) == 8, intDst = f.ddepth < CV_32F;
    AccRule ru = (!isDouble && intDst) ? ACC_FUSED : ACC_PLAIN;
    if (f.colKind == COL_GENERIC)
        colGeneric<ST, DT>(src, (DT*)D, W, f.columnKernel.ptr<ST>(), f.kh, delta, ru, isDouble ? ACC_V4 : ACC_PLAIN);
    else {
        int iv = colVecEnd(f.bdepth, f.ddepth, f.kh, W, detail::simdBytes(detail::SIMD_FILTER));
        colSymm<ST, DT>(src, (DT*)D, W, f.columnKernel.ptr<ST>(), f.kh, delta, (f.ctype & KERNEL_SYMMETRICAL) != 0, iv, ru,
                        isDouble ? ACC_V2 : ACC_PLAIN);
    }
}

static void applyCol(const SepFilter& f, const uchar* const* rows, uchar* D, int segW) {
    int W = segW * f.cn;
    int vbytes = detail::simdBytes(detail::SIMD_FILTER);
    bool symm = (f.ctype & KERNEL_SYMMETRICAL) != 0;
    switch (f.colKind) {
    case COL_SYMM_SMALL_32F:
        colSymmSmall32f((const float* const*)rows, (float*)D, W, f.columnKernel.ptr<float>(), (float)f.delta, symm, vbytes / 4);
        return;
    case COL_32S8U:
        col32s8u((const int* const*)rows, D, W, f.columnKernel.ptr<int>(), f.kh, f.bits, f.delta, symm, vbytes);
        return;
    case COL_32S8U_GENERIC:
        colGeneric32s8u((const int* const*)rows, D, W, f.columnKernel.ptr<int>(), f.kh, f.bits, f.delta);
        return;
    case COL_32S16S_SMALL:
        col32s16sSmall((const int* const*)rows, (short*)D, W, f.columnKernel.ptr<int>(), f.delta, symm, vbytes);
        return;
    default: break;
    }
    switch (f.bdepth * 8 + f.ddepth) {
    case CV_32S * 8 + CV_16S: applyColT<int, short>(f, rows, D, W); break;
    case CV_32F * 8 + CV_8U: applyColT<float, uchar>(f, rows, D, W); break;
    case CV_32F * 8 + CV_16U: applyColT<float, ushort>(f, rows, D, W); break;
    case CV_32F * 8 + CV_16S: applyColT<float, short>(f, rows, D, W); break;
    case CV_32F * 8 + CV_32F: applyColT<float, float>(f, rows, D, W); break;
    case CV_64F * 8 + CV_8U: applyColT<double, uchar>(f, rows, D, W); break;
    case CV_64F * 8 + CV_16U: applyColT<double, ushort>(f, rows, D, W); break;
    case CV_64F * 8 + CV_16S: applyColT<double, short>(f, rows, D, W); break;
    case CV_64F * 8 + CV_64F: applyColT<double, double>(f, rows, D, W); break;
    default: CV_Error(Error::StsNotImplemented, "column filter");
    }
}

// FilterEngine::apply.  OpenCV processes large images (>= 1 MPix with >1 thread) in
// 128x128 (or 64x64) tiles; the SIMD/scalar split of each row restarts at each tile.
// cvlite reproduces that split along x and runs independent row blocks in parallel.
static void runSepFilter(const SepFilter& f, const Mat& src, Mat& dst, int borderType, bool isolated) {
    CV_Assert(borderType != BORDER_WRAP);
    uchar zero[64] = {0};
    detail::BorderedSource bs(src, Size(f.kw, f.kh), f.anchor, borderType, isolated, zero, &dst);
    int width = src.cols, height = src.rows;
    int nthreads = detail::defaultNumThreads();
    int tile = 0;
    size_t total = (size_t)width * height;
    if (nthreads > 1 && total >= std::max((size_t)1024 * 1024, (size_t)nthreads * 64 * 1024))
        tile = (total < (size_t)nthreads * 128 * 128 * 4) ? 64 : 128;
    const int segStep = tile ? tile : width;
    const size_t sesz = CV_ELEM_SIZE(f.stype), besz = CV_ELEM_SIZE(f.btype);
    const int kh = f.kh, kw = f.kw;
    int minRows = std::max(16, (int)(65536 / std::max(1, width)));
    detail::parallelFor(0, height, minRows, [&](int y0, int y1) {
        std::vector<uchar> srow((size_t)(segStep + kw - 1) * sesz + 64);
        std::vector<uchar> ring((size_t)kh * segStep * besz + 64);
        std::vector<const uchar*> rows(kh);
        for (int x0 = 0; x0 < width; x0 += segStep) {
            int segW = std::min(segStep, width - x0);
            for (int vy = y0; vy < y1 + kh - 1; vy++) {
                uchar* brow = ring.data() + (size_t)((vy - y0) % kh) * segStep * besz;
                const uchar* S = bs.directRow(vy, x0, segW + kw - 1);
                if (!S) {
                    bs.row(vy, srow.data(), x0, segW + kw - 1);
                    S = srow.data();
                }
                applyRow(f, S, brow, segW);
                if (vy - y0 >= kh - 1) {
                    int y = vy - (kh - 1);
                    for (int j = 0; j < kh; j++) rows[j] = ring.data() + (size_t)((y - y0 + j) % kh) * segStep * besz;
                    applyCol(f, rows.data(), dst.ptr(y) + (size_t)x0 * dst.elemSize(), segW);
                }
            }
        }
    });
}

// =====================================================================================
// Bit-exact fixed point Gaussian (smooth.simd.hpp fixedSmoothInvoker).  The arithmetic
// is exact integer arithmetic, so a direct evaluation gives identical results:
//   8U : h = sum kx*p (8.8),  out = sat_u8 ((sum ky*h + 2^15) >> 16)
//   16U: h = sum kx*p (16.16), out = sat_u16((sum ky*h + 2^31) >> 32)
// =====================================================================================
template <typename ET, typename HT, typename VT, int SHIFT>
static void gaussianFixedPoint(const Mat& src, Mat& dst, const std::vector<int64_t>& kx, const std::vector<int64_t>& ky,
                               int borderType) {
    const int width = src.cols, height = src.rows, cn = src.channels(), W = width * cn;
    const int kxlen = (int)kx.size(), kylen = (int)ky.size();
    const int ax = kxlen / 2, ay = kylen / 2;
    std::vector<HT> kxv(kx.begin(), kx.end());
    std::vector<VT> kyv(ky.begin(), ky.end());
    // horizontal source index table on the (isolated) image
    std::vector<int> xt(width + kxlen - 1);
    for (int j = 0; j < (int)xt.size(); j++) {
        int x = j - ax;
        xt[j] = (x >= 0 && x < width) ? x : (borderType == BORDER_CONSTANT ? -1 : borderInterpolate(x, width, borderType));
    }
    // pixels whose taps are all inside the row: x in [xi0, xi1)
    const int xi0 = std::min(ax, width), xi1 = std::max(xi0, width - (kxlen - 1 - ax));
    auto hline = [&](int y, HT* h) {
        const ET* s = src.ptr<ET>(y);
        for (int i = xi0 * cn; i < xi1 * cn; i++) h[i] = 0;
        for (int k = 0; k < kxlen; k++) {
            const HT kk = kxv[k];
            const ET* sk = s + (k - ax) * cn;
            for (int i = xi0 * cn; i < xi1 * cn; i++) h[i] += kk * (HT)sk[i];
        }
        for (int x = 0; x < width; x++) {
            if (x >= xi0 && x < xi1) continue;
            for (int c = 0; c < cn; c++) {
                HT acc = 0;
                for (int k = 0; k < kxlen; k++) {
                    int sx = xt[x + k];
                    if (sx >= 0) acc += kxv[k] * (HT)s[sx * cn + c];
                }
                h[x * cn + c] = acc;
            }
        }
    };
    const VT DELTA = (VT)1 << (SHIFT - 1);
    int minRows = std::max(8, (int)(65536 / std::max(1, W)));
    detail::parallelFor(0, height, minRows, [&](int y0, int y1) {
        // source rows needed by this block (including reflected ones)
        std::vector<int> slot(height, -1);
        std::vector<int> needed;
        for (int y = y0; y < y1; y++)
            for (int k = 0; k < kylen; k++) {
                int sy = y - ay + k;
                if (sy < 0 || sy >= height) sy = borderType == BORDER_CONSTANT ? -1 : borderInterpolate(sy, height, borderType);
                if (sy >= 0 && slot[sy] < 0) {
                    slot[sy] = (int)needed.size();
                    needed.push_back(sy);
                }
            }
        std::vector<HT> H((size_t)needed.size() * W);
        for (size_t r = 0; r < needed.size(); r++) hline(needed[r], &H[r * W]);
        std::vector<VT> acc(W);
        for (int y = y0; y < y1; y++) {
            std::fill(acc.begin(), acc.end(), (VT)0);
            for (int k = 0; k < kylen; k++) {
                int sy = y - ay + k;
                if (sy < 0 || sy >= height) sy = borderType == BORDER_CONSTANT ? -1 : borderInterpolate(sy, height, borderType);
                if (sy < 0) continue;
                const HT* h = &H[(size_t)slot[sy] * W];
                const VT kk = kyv[k];
                for (int i = 0; i < W; i++) acc[i] += kk * (VT)h[i];
            }
            ET* d = dst.ptr<ET>(y);
            for (int i = 0; i < W; i++) d[i] = saturate_cast<ET>((acc[i] + DELTA) >> SHIFT);
        }
    });
}

}  // namespace

// =====================================================================================
// Public API
// =====================================================================================
Mat getGaussianKernel(int n, double sigma, int ktype) {
    CV_Assert(ktype == CV_32F || ktype == CV_64F);
    Mat kernel(n, 1, ktype);
    std::vector<double> k;
    gaussianKernelBitExact(k, n, sigma);
    for (int i = 0; i < n; i++) {
        if (ktype == CV_32F) kernel.at<float>(i) = (float)k[i];
        else kernel.at<double>(i) = k[i];
    }
    return kernel;
}

void sepFilter2D(InputArray _src, OutputArray _dst, int ddepth, InputArray _kernelX, InputArray _kernelY, Point anchor,
                 double delta, int borderType) {
    CV_Assert(!_src.empty() && !_kernelX.empty() && !_kernelY.empty());
    Mat src = _src.getMat(), kernelX = _kernelX.getMat(), kernelY = _kernelY.getMat();
    if (ddepth < 0) ddepth = src.depth();
    _dst.create(src.rows, src.cols, CV_MAKETYPE(ddepth, src.channels()));
    Mat dst = _dst.getMat();
    CV_Assert(kernelX.type() == kernelY.type() && (kernelX.cols == 1 || kernelX.rows == 1) && (kernelY.cols == 1 || kernelY.rows == 1));
    // hal::sepFilter2D wraps the kernels as 1xN rows
    Mat kx = (kernelX.isContinuous() ? kernelX : kernelX.clone()).reshape(1, 1);
    Mat ky = (kernelY.isContinuous() ? kernelY : kernelY.clone()).reshape(1, 1);
    SepFilter f = createSeparableLinearFilter(src.type(), dst.type(), kx, ky, anchor, delta);
    runSepFilter(f, src, dst, borderType & ~BORDER_ISOLATED, (borderType & BORDER_ISOLATED) != 0);
}

static void getScharrKernels(OutputArray _kx, OutputArray _ky, int dx, int dy, bool normalize, int ktype) {
    const int ksize = 3;
    CV_Assert(ktype == CV_32F || ktype == CV_64F);
    _kx.create(ksize, 1, ktype, -1, true);
    _ky.create(ksize, 1, ktype, -1, true);
    Mat kx = _kx.getMat(), ky = _ky.getMat();
    CV_Assert(dx >= 0 && dy >= 0 && dx + dy == 1);
    for (int k = 0; k < 2; k++) {
        Mat* kernel = k == 0 ? &kx : &ky;
        int order = k == 0 ? dx : dy;
        int kerI[3];
        if (order == 0) { kerI[0] = 3; kerI[1] = 10; kerI[2] = 3; }
        else { kerI[0] = -1; kerI[1] = 0; kerI[2] = 1; }
        Mat temp(kernel->rows, kernel->cols, CV_32S, &kerI[0]);
        double scale = !normalize || order == 1 ? 1. : 1. / 32;
        temp.convertTo(*kernel, ktype, scale);
    }
}

static void getSobelKernels(OutputArray _kx, OutputArray _ky, int dx, int dy, int _ksize, bool normalize, int ktype) {
    int ksizeX = _ksize, ksizeY = _ksize;
    if (ksizeX == 1 && dx > 0) ksizeX = 3;
    if (ksizeY == 1 && dy > 0) ksizeY = 3;
    CV_Assert(ktype == CV_32F || ktype == CV_64F);
    _kx.create(ksizeX, 1, ktype, -1, true);
    _ky.create(ksizeY, 1, ktype, -1, true);
    Mat kx = _kx.getMat(), ky = _ky.getMat();
    if (_ksize % 2 == 0 || _ksize > 31) CV_Error(Error::StsOutOfRange, "The kernel size must be odd and not larger than 31");
    std::vector<int> kerI(std::max(ksizeX, ksizeY) + 1);
    CV_Assert(dx >= 0 && dy >= 0 && dx + dy > 0);
    for (int k = 0; k < 2; k++) {
        Mat* kernel = k == 0 ? &kx : &ky;
        int order = k == 0 ? dx : dy;
        int ksize = k == 0 ? ksizeX : ksizeY;
        CV_Assert(ksize > order);
        if (ksize == 1)
            kerI[0] = 1;
        else if (ksize == 3) {
            if (order == 0) { kerI[0] = 1; kerI[1] = 2; kerI[2] = 1; }
            else if (order == 1) { kerI[0] = -1; kerI[1] = 0; kerI[2] = 1; }
            else { kerI[0] = 1; kerI[1] = -2; kerI[2] = 1; }
        } else {
            int oldval, newval;
            kerI[0] = 1;
            for (int i = 0; i < ksize; i++) kerI[i + 1] = 0;
            for (int i = 0; i < ksize - order - 1; i++) {
                oldval = kerI[0];
                for (int j = 1; j <= ksize; j++) {
                    newval = kerI[j] + kerI[j - 1];
                    kerI[j - 1] = oldval;
                    oldval = newval;
                }
            }
            for (int i = 0; i < order; i++) {
                oldval = -kerI[0];
                for (int j = 1; j <= ksize; j++) {
                    newval = kerI[j - 1] - kerI[j];
                    kerI[j - 1] = oldval;
                    oldval = newval;
                }
            }
        }
        Mat temp(kernel->rows, kernel->cols, CV_32S, &kerI[0]);
        double scale = !normalize ? 1. : 1. / (1 << (ksize - order - 1));
        temp.convertTo(*kernel, ktype, scale);
    }
}

void getDerivKernels(OutputArray kx, OutputArray ky, int dx, int dy, int ksize, bool normalize, int ktype) {
    if (ksize <= 0) getScharrKernels(kx, ky, dx, dy, normalize, ktype);
    else getSobelKernels(kx, ky, dx, dy, ksize, normalize, ktype);
}

void Sobel(InputArray _src, OutputArray _dst, int ddepth, int dx, int dy, int ksize, double scale, double delta, int borderType) {
    CV_Assert(!_src.empty());
    int stype = _src.type(), sdepth = CV_MAT_DEPTH(stype), cn = CV_MAT_CN(stype);
    if (ddepth < 0) ddepth = sdepth;
    Mat src = _src.getMat();
    _dst.create(src.rows, src.cols, CV_MAKETYPE(ddepth, cn));
    Mat dst = _dst.getMat();
    int ktype = std::max(CV_32F, std::max(ddepth, sdepth));
    Mat kx, ky;
    getDerivKernels(kx, ky, dx, dy, ksize, false, ktype);
    if (scale != 1) {
        // OpenCV scales the smoothing part (kx *= scale is a MatExpr -> convertTo)
        if (dx == 0) kx.convertTo(kx, -1, scale, 0);
        else ky.convertTo(ky, -1, scale, 0);
    }
    sepFilter2D(src, dst, ddepth, kx, ky, Point(-1, -1), delta, borderType);
}

void Scharr(InputArray _src, OutputArray _dst, int ddepth, int dx, int dy, double scale, double delta, int borderType) {
    CV_Assert(!_src.empty());
    int stype = _src.type(), sdepth = CV_MAT_DEPTH(stype), cn = CV_MAT_CN(stype);
    if (ddepth < 0) ddepth = sdepth;
    Mat src = _src.getMat();
    _dst.create(src.rows, src.cols, CV_MAKETYPE(ddepth, cn));
    Mat dst = _dst.getMat();
    int ktype = std::max(CV_32F, std::max(ddepth, sdepth));
    Mat kx, ky;
    getScharrKernels(kx, ky, dx, dy, false, ktype);
    if (scale != 1) {
        if (dx == 0) kx.convertTo(kx, -1, scale, 0);
        else ky.convertTo(ky, -1, scale, 0);
    }
    sepFilter2D(src, dst, ddepth, kx, ky, Point(-1, -1), delta, borderType);
}

void GaussianBlur(InputArray _src, OutputArray _dst, Size ksize, double sigma1, double sigma2, int borderType, AlgorithmHint) {
    CV_Assert(!_src.empty());
    int type = _src.type();
    Mat src = _src.getMat();
    Size size(src.cols, src.rows);
    _dst.create(size.height, size.width, type);
    Mat dst = _dst.getMat();
    bool isSub = src.isSubmatrix();
    if ((borderType & ~BORDER_ISOLATED) != BORDER_CONSTANT && ((borderType & BORDER_ISOLATED) != 0 || !isSub)) {
        if (size.height == 1) ksize.height = 1;
        if (size.width == 1) ksize.width = 1;
    }
    if (ksize.width == 1 && ksize.height == 1) {
        src.copyTo(dst);
        return;
    }
    if (sigma2 <= 0) sigma2 = sigma1;
    int sdepth = CV_MAT_DEPTH(type);
    double s1 = sigma1, s2 = sigma2;
    createGaussianKernelSizes(sdepth, ksize, s1, s2);
    bool sameKernel = ksize.height == ksize.width && std::abs(s1 - s2) < DBL_EPSILON;

    if ((sdepth == CV_8U || sdepth == CV_16U) && ((borderType & BORDER_ISOLATED) || !isSub)) {
        int fbits = sdepth == CV_8U ? 8 : 16;
        std::vector<double> kxd, kyd;
        std::vector<int64_t> fkx, fky;
        gaussianKernelBitExact(kxd, ksize.width, s1);
        gaussianKernelFixedPoint(fkx, kxd, fbits);
        if (sameKernel) fky = fkx;
        else {
            gaussianKernelBitExact(kyd, ksize.height, s2);
            gaussianKernelFixedPoint(fky, kyd, fbits);
        }
        Mat s = src;
        if (s.data == dst.data) s = s.clone();
        int bt = borderType & ~BORDER_ISOLATED;
        if (sdepth == CV_8U) gaussianFixedPoint<uchar, uint32_t, uint32_t, 16>(s, dst, fkx, fky, bt);
        else gaussianFixedPoint<ushort, uint64_t, uint64_t, 32>(s, dst, fkx, fky, bt);
        return;
    }
    int ktype = std::max(sdepth, CV_32F);
    Mat kx = getGaussianKernel(ksize.width, s1, ktype);
    Mat ky = sameKernel ? kx : getGaussianKernel(ksize.height, s2, ktype);
    sepFilter2D(src, dst, sdepth, kx, ky, Point(-1, -1), 0, borderType);
}

// =====================================================================================
// Box filter
// =====================================================================================
namespace {

// RowSum<T,ST>
template <typename T, typename ST>
static void rowSum(const T* S, ST* D, int width, int cn, int ksize) {
    int ksz_cn = ksize * cn;
    int w = (width - 1) * cn;
    if (ksize == 3) {
        for (int i = 0; i < w + cn; i++) D[i] = (ST)S[i] + (ST)S[i + cn] + (ST)S[i + cn * 2];
    } else if (ksize == 5) {
        for (int i = 0; i < w + cn; i++) D[i] = (ST)S[i] + (ST)S[i + cn] + (ST)S[i + cn * 2] + (ST)S[i + cn * 3] + (ST)S[i + cn * 4];
    } else {
        // cn == 1, 3, 4 and the generic case are the same per-channel running sum
        for (int k = 0; k < cn; k++) {
            ST s = 0;
            for (int i = 0; i < ksz_cn; i += cn) s += (ST)S[i + k];
            D[k] = s;
            for (int i = 0; i < w; i += cn) {
                s += (ST)S[i + k + ksz_cn] - (ST)S[i + k];
                D[i + k + cn] = s;
            }
        }
    }
}

// Direct row sum (BlockSumCore / BlockSumCoreRow / BlockSumBorder)
template <typename T, typename ST>
static void rowSumDirect(const T* S, ST* D, int W, int cn, int ksize) {
    for (int i = 0; i < W; i++) {
        ST s;
        if (ksize == 3) s = (ST)S[i] + (ST)S[i + cn] + (ST)S[i + 2 * cn];
        else if (ksize == 5) s = (ST)S[i] + (ST)S[i + cn] + (ST)S[i + 2 * cn] + (ST)S[i + 3 * cn] + (ST)S[i + 4 * cn];
        else {
            s = 0;
            for (int k = 0; k < ksize; k++) s += (ST)S[i + k * cn];
        }
        D[i] = s;
    }
}

struct BoxPlan {
    int sumDepth;
    double scale;
    bool blockSum;
};

// Output of the column sums with the vector/scalar split of box_filter.simd.hpp.
// 'vlanes' = lanes of the main vector loop, 'lanes128' = lanes of the extra 128-bit loop
// (0 when the SIMD width is 128 bit).
template <typename DT>
static inline DT boxScaleVec(int s, float scalef);
template <> inline uchar boxScaleVec<uchar>(int s, float sf) {
    int r = cvRound((float)s * sf);
    return (unsigned)r > 255u ? (uchar)255 : (uchar)r;  // reinterpret_as_u32 + unsigned packs
}
template <> inline short boxScaleVec<short>(int s, float sf) { return saturate_cast<short>(cvRound((float)s * sf)); }
template <> inline ushort boxScaleVec<ushort>(int s, float sf) {
    int r = cvRound((float)s * sf);
    return (unsigned)r > 65535u ? (ushort)65535 : (ushort)r;
}
template <> inline int boxScaleVec<int>(int s, float sf) { return cvRound((float)s * sf); }
template <> inline float boxScaleVec<float>(int s, float sf) { return (float)s * sf; }

template <typename DT> static int boxVecLanes(int vbytes) {
    // <int,uchar>/<int,ushort> use v_uint16, <int,short> v_int16, <int,int>/<int,float> v_int32
    return (sizeof(DT) <= 2) ? vbytes / 2 : vbytes / 4;
}
template <typename DT> static int boxVec128Lanes() { return sizeof(DT) <= 2 ? 8 : 4; }

}  // namespace

void boxFilter(InputArray _src, OutputArray _dst, int ddepth, Size ksize, Point anchor, bool normalize, int borderType) {
    CV_Assert(!_src.empty());
    CV_Assert(ksize.width > 0 && ksize.height > 0);
    Mat src = _src.getMat();
    int stype = src.type(), sdepth = CV_MAT_DEPTH(stype), cn = CV_MAT_CN(stype);
    if (ddepth < 0) ddepth = sdepth;
    _dst.create(src.rows, src.cols, CV_MAKETYPE(ddepth, cn));
    Mat dst = _dst.getMat();
    if (borderType != BORDER_CONSTANT && normalize && (borderType & BORDER_ISOLATED) != 0) {
        if (src.rows == 1) ksize.height = 1;
        if (src.cols == 1) ksize.width = 1;
    }
    bool isolated = (borderType & BORDER_ISOLATED) != 0;
    borderType &= ~BORDER_ISOLATED;
    if (anchor.x < 0) anchor.x = ksize.width / 2;
    if (anchor.y < 0) anchor.y = ksize.height / 2;
    const double scale = normalize ? 1. / (ksize.width * ksize.height) : 1;
    const int kw = ksize.width, kh = ksize.height;
    const int width = src.cols, height = src.rows, W = width * cn;
    const size_t esz = src.elemSize();
    uchar zero[64] = {0};
    detail::BorderedSource bs(src, ksize, anchor, borderType, isolated, zero, &dst);

    if (sdepth >= CV_32F && src.type() == dst.type() && kh <= 5 && kw <= 5) {
        // BlockSum (box_filter.simd.hpp): direct double row sums, running double column sum
        //   s0 = SUM + Sp_r;  out = s0 [*scale];  SUM = s0 - Sp_{r-kh+1}
        // The running sum carries rounding history down each column, so only x is split.
        detail::parallelFor(0, width, std::max(32, 1 + 65536 / std::max(1, height)), [&](int p0, int p1) {
            const int npx = p1 - p0, Wc = npx * cn;
            std::vector<uchar> srow((size_t)(npx + kw - 1) * esz + 64);
            std::vector<double> SUM(Wc, 0.0), Sp(Wc);
            std::vector<double> ring((size_t)kh * Wc, 0.0);
            for (int rc = 0; rc < height + kh - 1; rc++) {
                bs.row(rc, srow.data(), p0, npx + kw - 1);
                if (sdepth == CV_32F) {
                    const float* S = (const float*)srow.data();
                    for (int i = 0; i < Wc; i++) Sp[i] = (double)S[i];
                    for (int k = 1; k < kw; k++)
                        for (int i = 0; i < Wc; i++) Sp[i] += (double)S[i + k * cn];
                } else {
                    const double* S = (const double*)srow.data();
                    for (int i = 0; i < Wc; i++) Sp[i] = S[i];
                    for (int k = 1; k < kw; k++)
                        for (int i = 0; i < Wc; i++) Sp[i] += S[i + k * cn];
                }
                // slot r % kh holds the row sums of row r; row rc-kh+1 lives in slot (rc+1) % kh
                // (still zero for rc < kh-1, exactly like BlockSum's zero-filled buffer)
                double* oldest = kh == 1 ? Sp.data() : &ring[(size_t)((rc + 1) % kh) * Wc];
                double* cur = &ring[(size_t)(rc % kh) * Wc];
                if (rc >= kh - 1) {
                    uchar* drow = dst.ptr(rc - (kh - 1)) + (size_t)p0 * esz;
                    if (sdepth == CV_32F) {
                        float* D = (float*)drow;
                        if (scale != 1)
                            for (int i = 0; i < Wc; i++) D[i] = (float)((SUM[i] + Sp[i]) * scale);
                        else
                            for (int i = 0; i < Wc; i++) D[i] = (float)(SUM[i] + Sp[i]);
                    } else {
                        double* D = (double*)drow;
                        if (scale != 1)
                            for (int i = 0; i < Wc; i++) D[i] = (SUM[i] + Sp[i]) * scale;
                        else
                            for (int i = 0; i < Wc; i++) D[i] = SUM[i] + Sp[i];
                    }
                }
                for (int i = 0; i < Wc; i++) SUM[i] = (SUM[i] + Sp[i]) - oldest[i];
                if (kh > 1) std::copy(Sp.begin(), Sp.end(), cur);
            }
        });
        return;
    }

    int sumDepth = CV_64F;
    if (sdepth == CV_8U && ddepth == CV_8U && kw * kh <= 256) sumDepth = CV_16U;
    else if (sdepth <= CV_32S && (!normalize || kw * kh <= (sdepth == CV_8U ? (1 << 23) : sdepth == CV_16U ? (1 << 15) : (1 << 16))))
        sumDepth = CV_32S;
    // validate combinations like getRowSumFilter / getColumnSumFilter
    bool rowOk = (sdepth == CV_8U && (sumDepth == CV_32S || sumDepth == CV_16U || sumDepth == CV_64F)) ||
                 (sdepth == CV_16U && (sumDepth == CV_32S || sumDepth == CV_64F)) || (sdepth == CV_16S && (sumDepth == CV_32S || sumDepth == CV_64F)) ||
                 (sdepth == CV_32S && sumDepth == CV_32S) || (sdepth == CV_32F && sumDepth == CV_64F) || (sdepth == CV_64F && sumDepth == CV_64F);
    if (!rowOk) CV_Error(Error::StsNotImplemented, "Unsupported combination of source format and buffer format");
    bool colOk = (ddepth == CV_8U && (sumDepth == CV_32S || sumDepth == CV_16U || sumDepth == CV_64F)) ||
                 (ddepth == CV_16U && (sumDepth == CV_32S || sumDepth == CV_64F)) || (ddepth == CV_16S && (sumDepth == CV_32S || sumDepth == CV_64F)) ||
                 (ddepth == CV_32S && sumDepth == CV_32S) || (ddepth == CV_32F && (sumDepth == CV_32S || sumDepth == CV_64F)) ||
                 (ddepth == CV_64F && (sumDepth == CV_32S || sumDepth == CV_64F));
    if (!colOk) CV_Error(Error::StsNotImplemented, "Unsupported combination of sum format and destination format");

    const int vbytes = detail::simdBytes(detail::SIMD_BOXFILTER);
    const float scalef = (float)scale;
    const size_t sumEsz = CV_ELEM_SIZE1(sumDepth);
    const bool haveScale = scale != 1;
    // ColumnSum<ushort,uchar> integer division constants
    int ds = 1, dd = 0;
    if (sumDepth == CV_16U && haveScale) {
        const int SHIFT = 23;
        int d = cvRound(1. / scale);
        double scalef2 = ((double)(1 << SHIFT)) / d;
        ds = cvFloor(scalef2);
        scalef2 -= ds;
        dd = d / 2;
        if (scalef2 < 0.5) dd++;
        else ds++;
    }
    // ColumnSum<int, T> with a scale: elements [0, ivEnd) of a row are produced by the SIMD
    // loop (float multiply, round-half-even), the rest by the scalar loop (double).
    auto intVecEnd = [&](int dsize) {
        if (!haveScale || ddepth == CV_64F) return 0;
        int L = dsize <= 2 ? vbytes / 2 : vbytes / 4, L128 = vbytes > 16 ? (dsize <= 2 ? 8 : 4) : 0, iv = 0;
        while (iv <= W - L) iv += L;
        if (L128)
            while (iv <= W - L128) iv += L128;
        return iv;
    };
    const int ivEnd = intVecEnd((int)CV_ELEM_SIZE1(ddepth));

    // RowSum running sums and ColumnSum running sums are sequential along x and y; integer
    // sums are exact so x-chunks can run in parallel, double sums must run in one piece.
    int minChunk = sumDepth == CV_64F ? INT_MAX : std::max(32, 1 + 65536 / std::max(1, height));
    detail::parallelFor(0, width, minChunk, [&](int p0, int p1) {
        const int npx = p1 - p0, Wc = npx * cn, gofs = p0 * cn;
        std::vector<uchar> srow((size_t)(npx + kw - 1) * esz + 64);
        std::vector<uchar> SUMbuf((size_t)Wc * sumEsz + 64, 0);
        std::vector<uchar> ring((size_t)kh * Wc * sumEsz + 64, 0);
        auto rowSumAny = [&](const uchar* S, uchar* D) {
            switch (sdepth * 8 + sumDepth) {
            case CV_8U * 8 + CV_32S: rowSum((const uchar*)S, (int*)D, npx, cn, kw); break;
            case CV_8U * 8 + CV_16U: rowSum((const uchar*)S, (ushort*)D, npx, cn, kw); break;
            case CV_8U * 8 + CV_64F: rowSum((const uchar*)S, (double*)D, npx, cn, kw); break;
            case CV_16U * 8 + CV_32S: rowSum((const ushort*)S, (int*)D, npx, cn, kw); break;
            case CV_16U * 8 + CV_64F: rowSum((const ushort*)S, (double*)D, npx, cn, kw); break;
            case CV_16S * 8 + CV_32S: rowSum((const short*)S, (int*)D, npx, cn, kw); break;
            case CV_16S * 8 + CV_64F: rowSum((const short*)S, (double*)D, npx, cn, kw); break;
            case CV_32S * 8 + CV_32S: rowSum((const int*)S, (int*)D, npx, cn, kw); break;
            case CV_32F * 8 + CV_64F: rowSum((const float*)S, (double*)D, npx, cn, kw); break;
            case CV_64F * 8 + CV_64F: rowSum((const double*)S, (double*)D, npx, cn, kw); break;
            }
        };
        // ColumnSum: SUM = sum of the first kh-1 rows; then s0 = SUM + Sp; out; SUM = s0 - Sm
        for (int vy = 0; vy < height + kh - 1; vy++) {
            bs.row(vy, srow.data(), p0, npx + kw - 1);
            uchar* Sp = &ring[(size_t)(vy % kh) * Wc * sumEsz];
            rowSumAny(srow.data(), Sp);
            if (vy < kh - 1) {
                switch (sumDepth) {
                case CV_16U: for (int i = 0; i < Wc; i++) ((ushort*)SUMbuf.data())[i] += ((ushort*)Sp)[i]; break;
                case CV_32S: for (int i = 0; i < Wc; i++) ((int*)SUMbuf.data())[i] += ((int*)Sp)[i]; break;
                default: for (int i = 0; i < Wc; i++) ((double*)SUMbuf.data())[i] += ((double*)Sp)[i]; break;
                }
                continue;
            }
            int y = vy - (kh - 1);
            const uchar* Sm = &ring[(size_t)(y % kh) * Wc * sumEsz];  // oldest row of the window
            uchar* D = dst.ptr(y) + (size_t)p0 * dst.elemSize();
            if (sumDepth == CV_16U) {
                ushort* SUM = (ushort*)SUMbuf.data();
                const ushort* sp = (const ushort*)Sp;
                const ushort* sm = (const ushort*)Sm;
                for (int i = 0; i < Wc; i++) {
                    int s0 = SUM[i] + sp[i];
                    D[i] = haveScale ? (uchar)((s0 + dd) * ds >> 23) : saturate_cast<uchar>(s0);
                    SUM[i] = (ushort)(s0 - sm[i]);
                }
            } else if (sumDepth == CV_32S) {
                int* SUM = (int*)SUMbuf.data();
                const int* sp = (const int*)Sp;
                const int* sm = (const int*)Sm;
                auto runInt = [&](auto* Dt) {
                    typedef typename std::remove_pointer<decltype(Dt)>::type DT;
                    for (int i = 0; i < Wc; i++) {
                        int s0 = SUM[i] + sp[i];
                        if (!haveScale) Dt[i] = saturate_cast<DT>(s0);
                        else if (gofs + i < ivEnd) Dt[i] = boxScaleVec<DT>(s0, scalef);
                        else Dt[i] = saturate_cast<DT>(s0 * scale);
                        SUM[i] = s0 - sm[i];
                    }
                };
                switch (ddepth) {
                case CV_8U: runInt((uchar*)D); break;
                case CV_16U: runInt((ushort*)D); break;
                case CV_16S: runInt((short*)D); break;
                case CV_32S: runInt((int*)D); break;
                case CV_32F: {
                    float* Dt = (float*)D;
                    for (int i = 0; i < Wc; i++) {
                        int s0 = SUM[i] + sp[i];
                        if (!haveScale) Dt[i] = (float)s0;
                        else if (gofs + i < ivEnd) Dt[i] = (float)s0 * scalef;
                        else Dt[i] = (float)(s0 * scale);
                        SUM[i] = s0 - sm[i];
                    }
                    break;
                }
                default: {  // CV_64F
                    double* Dt = (double*)D;
                    for (int i = 0; i < Wc; i++) {
                        int s0 = SUM[i] + sp[i];
                        Dt[i] = haveScale ? saturate_cast<double>(s0 * scale) : saturate_cast<double>(s0);
                        SUM[i] = s0 - sm[i];
                    }
                    break;
                }
                }
            } else {
                double* SUM = (double*)SUMbuf.data();
                const double* sp = (const double*)Sp;
                const double* sm = (const double*)Sm;
                for (int i = 0; i < Wc; i++) {
                    double s0 = SUM[i] + sp[i];
                    double v = haveScale ? s0 * scale : s0;
                    switch (ddepth) {
                    case CV_8U: D[i] = saturate_cast<uchar>(v); break;
                    case CV_16U: ((ushort*)D)[i] = saturate_cast<ushort>(v); break;
                    case CV_16S: ((short*)D)[i] = saturate_cast<short>(v); break;
                    case CV_32F: ((float*)D)[i] = (float)v; break;
                    default: ((double*)D)[i] = v; break;
                    }
                    SUM[i] = s0 - sm[i];
                }
            }
        }
    });
}

}  // namespace CVLITE_NAMESPACE
