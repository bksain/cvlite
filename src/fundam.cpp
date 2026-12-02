// cvlite findHomography (method 0 / RANSAC / LMEDS).
//
// Port of OpenCV 4.14 modules/calib3d/src/{fundam.cpp,ptsetreg.cpp,levmarq.cpp,precomp.hpp}
// (Apache-2.0).  Bit-exactness requires reproducing, in the same order:
//   * cv::RNG((uint64)-1) sampling in RANSACPointSetRegistrator::getSubset,
//   * HomographyEstimatorCallback::checkSubset (collinearity + orientation test),
//   * runKernel: Hartley-style normalisation, 9x9 LtL, Jacobi eigen-solver, de-normalisation
//     with two 3x3 GEMMs, scaling so that H(2,2) = 1,
//   * computeError in float, RANSACUpdateNumIters,
//   * the Levenberg-Marquardt refinement (LMSolverImpl, 10 iterations) whose numerics depend on
//     OpenCV's CPU-dispatched kernels (matmul / norm).  Those kernels are reproduced below with
//     the lane count and FMA behaviour OpenCV selects at run time on the current CPU
//     (AVX-512: 8 doubles, AVX2: 4, SSE/NEON: 2), including OPENCV_CPU_DISABLE.
#include "cvlite/calib3d.hpp"
#include "cvlite/private.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace CVLITE_NAMESPACE {

namespace fundam_detail {

// ------------------------------------------------------------------------------------
// Model of OpenCV's runtime CPU dispatch for the double-precision kernels used here
// (matmul.simd.hpp: SSE2 SSE4_1 AVX2 AVX512_SKX, norm.simd.hpp: ... AVX2 AVX512_SKX).
// ------------------------------------------------------------------------------------
struct DispatchModel {
    int lanes;     // number of doubles per vector register
    bool fma;      // v_fma/v_muladd and compiler-contracted scalar code are fused
    int gemmEpi;   // GCC-vectorised epilogue width of the scalar tail in GEMMSingleMul
    int normEpi;   // ... and in NormL2_SIMD<double>
};
// The scalar tail loops  `s += a[k]*b[k]`  of the dispatched kernels are compiled by GCC as an
// in-order ("fold-left") vectorised epilogue: products of a whole vector chunk are rounded
// separately and added in order, the remaining elements are contracted into FMAs.  The chunk
// widths below were determined empirically against OpenCV 4.14 built with GCC 13 (100% match
// on 4800 random vectors per dispatch level).

static bool cpuFeatureDisabled(const char* name) {
    const char* env = std::getenv("OPENCV_CPU_DISABLE");
    if (!env) return false;
    std::string s(env);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t e = s.find_first_of(",; ", pos);
        if (e == std::string::npos) e = s.size();
        if (s.compare(pos, e - pos, name) == 0) return true;
        pos = e + 1;
    }
    return false;
}

static DispatchModel detectDispatch() {
    DispatchModel m{2, false, 0, 0};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(__GNUC__)
    __builtin_cpu_init();
    bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && !cpuFeatureDisabled("AVX2") &&
                !cpuFeatureDisabled("FMA3") && !cpuFeatureDisabled("AVX");
    bool skx = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") &&
               __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
               !cpuFeatureDisabled("AVX512-SKX") && !cpuFeatureDisabled("AVX512-COMMON") && !cpuFeatureDisabled("AVX512F") &&
               !cpuFeatureDisabled("AVX512BW") && !cpuFeatureDisabled("AVX512DQ") && !cpuFeatureDisabled("AVX512VL") &&
               !cpuFeatureDisabled("AVX512CD");
#else
    bool avx2 = detail::kFma, skx = false;
#endif
    if (skx) m = {8, true, 4, 4};
    else if (avx2) m = {4, true, 2, 4};
    else m = {2, false, 0, 0};
#elif defined(__aarch64__) || defined(_M_ARM64)
    m = {2, true, 0, 0};
#else
    m = {2, false, 0, 0};
#endif
    return m;
}

static const DispatchModel& dispatchModel() {
    static const DispatchModel m = detectDispatch();
    return m;
}

static inline double madd(bool fused, double a, double b, double c) { return fused ? std::fma(a, b, c) : a * b + c; }

// v_reduce_sum for v_float64 of the given width (intrin_sse/avx/avx512.hpp)
static inline double reduceSum(const double* v, int lanes) {
    if (lanes == 8) {
        double h0 = v[0] + v[4], h1 = v[1] + v[5], h2 = v[2] + v[6], h3 = v[3] + v[7];
        double q0 = h0 + h2, q1 = h1 + h3;
        return q0 + q1;
    }
    if (lanes == 4) return (v[0] + v[1]) + (v[2] + v[3]);
    return v[0] + v[1];
}

// Scalar tail `for(; k < n; k++) s += a[k]*b[k]` as compiled in the dispatched OpenCV kernels.
static inline double tailAcc(double s, const double* a, const double* b, int k, int n, int epi, bool fused) {
    while (epi > 0 && n - k >= epi) {
        for (int l = 0; l < epi; l++) s = s + a[k + l] * b[k + l];
        k += epi;
    }
    for (; k < n; k++) s = madd(fused, a[k], b[k], s);
    return s;
}

// matmul.simd.hpp simdDotProduct<double> + the scalar tail of GEMMSingleMul (A*Bt branch)
static double gemmDot(const double* a, const double* b, int n) {
    const DispatchModel& dm = dispatchModel();
    const int L = dm.lanes, stride4 = L * 4;
    double vs[4][8] = {{0}};
    int k = 0;
    for (; k <= n - stride4; k += stride4)
        for (int q = 0; q < 4; q++)
            for (int l = 0; l < L; l++) vs[q][l] = madd(dm.fma, a[k + q * L + l], b[k + q * L + l], vs[q][l]);
    double v0[8];
    for (int l = 0; l < L; l++) v0[l] = (vs[0][l] + vs[1][l]) + (vs[2][l] + vs[3][l]);
    for (; k <= n - L; k += L)
        for (int l = 0; l < L; l++) v0[l] = madd(dm.fma, a[k + l], b[k + l], v0[l]);
    double s0 = reduceSum(v0, L);
    return tailAcc(s0, a, b, k, n, dm.gemmEpi, dm.fma);
}

// gemm(A, b, alpha, c, beta, dst) for a column vector b (OpenCV turns it into the A*Bt path).
// A: rows x n (row-major, step in elements), result d[i] = (dot*alpha) + c[i]*beta.
static void gemvRows(const double* A, size_t astep, int rows, int n, const double* b, double alpha, const double* c,
                     double beta, double* d) {
    const DispatchModel& dm = dispatchModel();
    for (int i = 0; i < rows; i++) {
        double s0 = gemmDot(A + i * astep, b, n);
        if (!c) {
            s0 = s0 * alpha;
            d[i] = s0;
        } else {
            // T(s0*alpha + c*beta): contracted as fma(s0, alpha, c*beta) in the dispatched code
            d[i] = madd(dm.fma, s0, alpha, c[i] * beta);
        }
    }
}

// gemm(J, r, 1, noArray(), 0, v, GEMM_1_T): column i of J is gathered into a buffer first.
static void gemvTransposed(const Mat& J, const Mat& r, Mat& v) {
    int rows = J.rows, cols = J.cols;
    v.create(cols, 1, CV_64F);
    std::vector<double> col(rows);
    const double* rp = r.ptr<double>();
    for (int i = 0; i < cols; i++) {
        for (int k = 0; k < rows; k++) col[k] = J.at<double>(k, i);
        double s0 = gemmDot(col.data(), rp, rows);
        v.at<double>(i) = s0 * 1.0;
    }
}

// mulTransposed(J, A, true): MulTransposedR<double,double> is baseline-only (SSE2 lanes,
// v_add(v_mul) - never fused), i.e. plain sequential accumulation per element.
static void mulTransposedATA(const Mat& src, Mat& dst) {
    int n = src.cols, m = src.rows;
    dst.create(n, n, CV_64F);
    const double* S = src.ptr<double>();
    const size_t sstep = src.step / sizeof(double);
    double* D = dst.ptr<double>();
    const size_t dstep = dst.step / sizeof(double);
    std::vector<double> col(m);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < m; k++) col[k] = S[k * sstep + i];
        for (int j = i; j < n; j++) {
            double s = 0;
            const double* t = S + j;
            for (int k = 0; k < m; k++, t += sstep) s += col[k] * t[0];
            D[i * dstep + j] = s * 1.0;
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++) D[i * dstep + j] = D[j * dstep + i];
}

// norm(src, NORM_L2SQR) for a continuous CV_64F vector (NormL2_SIMD<double,double>)
static double normL2Sqr(const Mat& src) {
    const DispatchModel& dm = dispatchModel();
    const double* p = src.ptr<double>();
    int n = (int)src.total();
    const int L = dm.lanes;
    double r[4][8] = {{0}};
    int j = 0;
    for (; j <= n - 4 * L; j += 4 * L)
        for (int q = 0; q < 4; q++)
            for (int l = 0; l < L; l++) {
                double v = p[j + q * L + l];
                r[q][l] = madd(dm.fma, v, v, r[q][l]);
            }
    double v0[8];
    for (int l = 0; l < L; l++) v0[l] = ((r[0][l] + r[1][l]) + r[2][l]) + r[3][l];
    double s = 0.f;
    s += reduceSum(v0, L);
    return tailAcc(s, p, p, j, n, dm.normEpi, dm.fma);
}

static double normInf(const Mat& src) {
    const double* p = src.ptr<double>();
    double s = 0;
    for (size_t i = 0; i < src.total(); i++) s = std::max(s, std::abs(p[i]));
    return s;
}

// Mat::dot for CV_64F (dotProd_ with CV_ENABLE_UNROLLED, compiled in a dispatched TU)
static double dot64(const Mat& a, const Mat& b) {
    const DispatchModel& dm = dispatchModel();
    const double* s1 = a.ptr<double>();
    const double* s2 = b.ptr<double>();
    int len = (int)a.total(), i = 0;
    double result = 0;
    for (; i <= len - 4; i += 4) {
        double t;
        if (dm.fma) {
            t = std::fma(s1[i], s2[i], s1[i + 1] * s2[i + 1]);
            t = std::fma(s1[i + 2], s2[i + 2], t);
            t = std::fma(s1[i + 3], s2[i + 3], t);
        } else {
            t = s1[i] * s2[i] + s1[i + 1] * s2[i + 1] + s1[i + 2] * s2[i + 2] + s1[i + 3] * s2[i + 3];
        }
        result += t;
    }
    for (; i < len; i++) result = madd(dm.fma, s1[i], s2[i], result);
    return result;
}

// 3x3 * 3x3 product exactly as the small-matrix path of OpenCV's dispatched gemm: GCC contracts
// a0*b0 + a1*b1 + a2*b2 into fma(a2,b2, fma(a0,b0, a1*b1)) when FMA is available.
static void mul33(const double* a, const double* b, double* d) {
    const bool f = dispatchModel().fma;
    double r[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double a0 = a[i * 3], a1 = a[i * 3 + 1], a2 = a[i * 3 + 2];
            double b0 = b[j], b1 = b[3 + j], b2 = b[6 + j];
            double t = f ? std::fma(a2, b2, std::fma(a0, b0, a1 * b1)) : a0 * b0 + a1 * b1 + a2 * b2;
            r[i * 3 + j] = f ? std::fma(t, 1.0, 0.0 * 0.0) : t * 1.0 + 0.0 * 0.0;  // t*alpha + c*beta
        }
    std::memcpy(d, r, sizeof(r));
}

// ------------------------------------------------------------------------------------
// calib3d/src/precomp.hpp helpers
// ------------------------------------------------------------------------------------
template <typename T> static int compressElems(T* ptr, const uchar* mask, int mstep, int count) {
    int i, j;
    for (i = j = 0; i < count; i++)
        if (mask[i * mstep]) {
            if (i > j) ptr[j] = ptr[i];
            j++;
        }
    return j;
}

static bool haveCollinearPoints(const Mat& m, int count) {
    int j, k, i = count - 1;
    const Point2f* ptr = m.ptr<Point2f>();
    // the i-th selected point must not lie on a line through previously selected points
    for (j = 0; j < i; j++) {
        double dx1 = ptr[j].x - ptr[i].x;
        double dy1 = ptr[j].y - ptr[i].y;
        for (k = 0; k < j; k++) {
            double dx2 = ptr[k].x - ptr[i].x;
            double dy2 = ptr[k].y - ptr[i].y;
            if (std::fabs(dx2 * dy1 - dy2 * dx1) <= FLT_EPSILON * (std::fabs(dx1) + std::fabs(dy1) + std::fabs(dx2) + std::fabs(dy2)))
                return true;
        }
    }
    return false;
}

static inline double scaleFor(double x) { return (std::fabs(x) > (double)FLT_EPSILON) ? 1. / x : 1.; }
static inline float scaleFor(float x) { return (std::fabs(x) > FLT_EPSILON) ? 1.f / x : 1.f; }

// Matx<double,3,3> determinant (matx.inl.hpp Matx_DetOp<_Tp,3>)
static inline double det33(const double a[9]) {
    return a[0] * (a[4] * a[8] - a[7] * a[5]) - a[1] * (a[3] * a[8] - a[6] * a[5]) + a[2] * (a[3] * a[7] - a[6] * a[4]);
}

// ------------------------------------------------------------------------------------
// HomographyEstimatorCallback (fundam.cpp)
// ------------------------------------------------------------------------------------
struct HomographyEstimator {
    bool checkSubset(const Mat& ms1, const Mat& ms2, int count) const {
        if (haveCollinearPoints(ms1, count) || haveCollinearPoints(ms2, count)) return false;
        // Every triple of the minimal set must have the same orientation in both images
        // (Marquez-Neila et al., "Speeding-up homography estimation in mobile devices", 2013).
        if (count == 4) {
            static const int tt[][3] = {{0, 1, 2}, {1, 2, 3}, {0, 2, 3}, {0, 1, 3}};
            const Point2f* src = ms1.ptr<Point2f>();
            const Point2f* dst = ms2.ptr<Point2f>();
            int negative = 0;
            for (int i = 0; i < 4; i++) {
                const int* t = tt[i];
                double A[9] = {src[t[0]].x, src[t[0]].y, 1., src[t[1]].x, src[t[1]].y, 1., src[t[2]].x, src[t[2]].y, 1.};
                double B[9] = {dst[t[0]].x, dst[t[0]].y, 1., dst[t[1]].x, dst[t[1]].y, 1., dst[t[2]].x, dst[t[2]].y, 1.};
                negative += det33(A) * det33(B) < 0;
            }
            if (negative != 0 && negative != 4) return false;
        }
        return true;
    }

    // DLT with normalisation; model: 3x3 CV_64F with H(2,2) = 1
    int runKernel(const Mat& m1, const Mat& m2, Mat& model) const {
        int i, count = m1.checkVector(2);
        const Point2f* M = m1.ptr<Point2f>();
        const Point2f* m = m2.ptr<Point2f>();

        double LtL[9][9], W[9][1], V[9][9];
        Mat _LtL(9, 9, CV_64F, &LtL[0][0]);
        Mat matW(9, 1, CV_64F, W);
        Mat matV(9, 9, CV_64F, V);
        Mat _H0(3, 3, CV_64F, V[8]);
        Mat _Htemp(3, 3, CV_64F, V[7]);
        Point2d cM(0, 0), cm(0, 0), sM(0, 0), sm(0, 0);

        for (i = 0; i < count; i++) {
            cm.x += m[i].x; cm.y += m[i].y;
            cM.x += M[i].x; cM.y += M[i].y;
        }
        cm.x /= count; cm.y /= count;
        cM.x /= count; cM.y /= count;

        for (i = 0; i < count; i++) {
            sm.x += std::fabs(m[i].x - cm.x);
            sm.y += std::fabs(m[i].y - cm.y);
            sM.x += std::fabs(M[i].x - cM.x);
            sM.y += std::fabs(M[i].y - cM.y);
        }

        if (std::fabs(sm.x) < DBL_EPSILON || std::fabs(sm.y) < DBL_EPSILON || std::fabs(sM.x) < DBL_EPSILON || std::fabs(sM.y) < DBL_EPSILON)
            return 0;
        sm.x = count / sm.x; sm.y = count / sm.y;
        sM.x = count / sM.x; sM.y = count / sM.y;

        double invHnorm[9] = {1. / sm.x, 0, cm.x, 0, 1. / sm.y, cm.y, 0, 0, 1};
        double Hnorm2[9] = {sM.x, 0, -cM.x * sM.x, 0, sM.y, -cM.y * sM.y, 0, 0, 1};
        Mat _invHnorm(3, 3, CV_64FC1, invHnorm);
        Mat _Hnorm2(3, 3, CV_64FC1, Hnorm2);

        std::memset(&LtL[0][0], 0, sizeof(LtL));  // == _LtL.setTo(Scalar::all(0))
        for (i = 0; i < count; i++) {
            double x = (m[i].x - cm.x) * sm.x, y = (m[i].y - cm.y) * sm.y;
            double X = (M[i].x - cM.x) * sM.x, Y = (M[i].y - cM.y) * sM.y;
            double Lx[] = {X, Y, 1, 0, 0, 0, -x * X, -x * Y, -x};
            double Ly[] = {0, 0, 0, X, Y, 1, -y * X, -y * Y, -y};
            for (int j = 0; j < 9; j++)
                for (int k = j; k < 9; k++) LtL[j][k] += Lx[j] * Lx[k] + Ly[j] * Ly[k];
        }
        completeSymm(_LtL);

        eigen(_LtL, matW, matV);
        mul33(invHnorm, V[8], V[7]);  // _Htemp = _invHnorm*_H0
        mul33(V[7], Hnorm2, V[8]);    // _H0 = _Htemp*_Hnorm2
        _H0.convertTo(model, _H0.type(), scaleFor(_H0.at<double>(2, 2)));
        return 1;
    }

    // err[i] = |H*M_i - m_i|^2, computed in float exactly like OpenCV
    void computeError(const Mat& m1, const Mat& m2, const Mat& model, Mat& _err) const {
        int i, count = m1.checkVector(2);
        const Point2f* M = m1.ptr<Point2f>();
        const Point2f* m = m2.ptr<Point2f>();
        const double* H = model.ptr<double>();
        float Hf[] = {(float)H[0], (float)H[1], (float)H[2], (float)H[3], (float)H[4], (float)H[5], (float)H[6], (float)H[7], (float)H[8]};

        _err.create(count, 1, CV_32F);
        float* err = _err.ptr<float>();
        for (i = 0; i < count; i++) {
            float ww = 1.f / (Hf[6] * M[i].x + Hf[7] * M[i].y + Hf[8]);
            float dx = (Hf[0] * M[i].x + Hf[1] * M[i].y + Hf[2]) * ww - m[i].x;
            float dy = (Hf[3] * M[i].x + Hf[4] * M[i].y + Hf[5]) * ww - m[i].y;
            err[i] = dx * dx + dy * dy;
        }
    }
};

// ------------------------------------------------------------------------------------
// ptsetreg.cpp
// ------------------------------------------------------------------------------------
static int RANSACUpdateNumIters(double p, double ep, int modelPoints, int maxIters) {
    if (modelPoints <= 0) CV_Error(Error::StsOutOfRange, "the number of model points should be positive");
    p = std::max(p, 0.);
    p = std::min(p, 1.);
    ep = std::max(ep, 0.);
    ep = std::min(ep, 1.);
    // avoid inf's & nan's
    double num = std::max(1. - p, DBL_MIN);
    double denom = 1. - std::pow(1. - ep, modelPoints);
    if (denom < DBL_MIN) return 0;
    num = std::log(num);
    denom = std::log(denom);
    return denom >= 0 || -num >= maxIters * (-denom) ? maxIters : cvRound(num / denom);
}

struct RANSACRegistrator {
    const HomographyEstimator& cb;
    int modelPoints;
    double threshold, confidence;
    int maxIters;

    int findInliers(const Mat& m1, const Mat& m2, const Mat& model, Mat& err, Mat& mask, double thresh) const {
        cb.computeError(m1, m2, model, err);
        mask.create(err.rows, err.cols, CV_8U);
        const float* errptr = err.ptr<float>();
        uchar* maskptr = mask.ptr<uchar>();
        float t = (float)(thresh * thresh);
        int i, n = (int)err.total(), nz = 0;
        for (i = 0; i < n; i++) {
            int f = errptr[i] <= t;
            maskptr[i] = (uchar)f;
            nz += f;
        }
        return nz;
    }

    bool getSubset(const Mat& m1, const Mat& m2, Mat& ms1, Mat& ms2, RNG& rng, int maxAttempts = 1000) const {
        std::vector<int> _idx(modelPoints);
        int* idx = _idx.data();
        const int d1 = m1.channels() > 1 ? m1.channels() : m1.cols;
        const int d2 = m2.channels() > 1 ? m2.channels() : m2.cols;
        int esz1 = (int)m1.elemSize1() * d1;
        int esz2 = (int)m2.elemSize1() * d2;
        esz1 /= sizeof(int);
        esz2 /= sizeof(int);
        const int count = m1.checkVector(d1);
        const int count2 = m2.checkVector(d2);
        CV_Assert(count >= modelPoints && count == count2);
        const int* m1ptr = m1.ptr<int>();
        const int* m2ptr = m2.ptr<int>();
        ms1.create(modelPoints, 1, CV_MAKETYPE(m1.depth(), d1));
        ms2.create(modelPoints, 1, CV_MAKETYPE(m2.depth(), d2));
        int* ms1ptr = ms1.ptr<int>();
        int* ms2ptr = ms2.ptr<int>();

        for (int iters = 0; iters < maxAttempts; ++iters) {
            int i;
            for (i = 0; i < modelPoints; ++i) {
                int idx_i;
                for (idx_i = rng.uniform(0, count); std::find(idx, idx + i, idx_i) != idx + i; idx_i = rng.uniform(0, count)) {
                }
                idx[i] = idx_i;
                for (int k = 0; k < esz1; ++k) ms1ptr[i * esz1 + k] = m1ptr[idx_i * esz1 + k];
                for (int k = 0; k < esz2; ++k) ms2ptr[i * esz2 + k] = m2ptr[idx_i * esz2 + k];
            }
            if (cb.checkSubset(ms1, ms2, i)) return true;
        }
        return false;
    }

    bool run(const Mat& m1, const Mat& m2, Mat& _model, Mat& bestMask) const {
        bool result = false;
        Mat err, mask, model, bestModel, ms1, ms2;
        int iter, niters = std::max(maxIters, 1);
        int d1 = m1.channels() > 1 ? m1.channels() : m1.cols;
        int d2 = m2.channels() > 1 ? m2.channels() : m2.cols;
        int count = m1.checkVector(d1), count2 = m2.checkVector(d2), maxGoodCount = 0;

        RNG rng((uint64)-1);

        CV_Assert(confidence > 0 && confidence < 1);
        CV_Assert(count >= 0 && count2 == count);
        if (count < modelPoints) return false;

        bestMask.create(count, 1, CV_8U);
        Mat bestMask0 = bestMask;

        if (count == modelPoints) {
            if (cb.runKernel(m1, m2, bestModel) <= 0) return false;
            bestModel.copyTo(_model);
            bestMask.setTo(Scalar::all(1));
            return true;
        }

        for (iter = 0; iter < niters; iter++) {
            if (count > modelPoints) {
                bool found = getSubset(m1, m2, ms1, ms2, rng, 10000);
                if (!found) {
                    if (iter == 0) return false;
                    break;
                }
            }
            int nmodels = cb.runKernel(ms1, ms2, model);
            if (nmodels <= 0) continue;
            int goodCount = findInliers(m1, m2, model, err, mask, threshold);
            if (goodCount > std::max(maxGoodCount, modelPoints - 1)) {
                std::swap(mask, bestMask);
                model.copyTo(bestModel);
                maxGoodCount = goodCount;
                niters = RANSACUpdateNumIters(confidence, (double)(count - goodCount) / count, modelPoints, niters);
            }
        }

        if (maxGoodCount > 0) {
            if (bestMask.data != bestMask0.data) bestMask.copyTo(bestMask0);
            bestMask = bestMask0;
            bestModel.copyTo(_model);
            result = true;
        } else {
            _model.release();
        }
        return result;
    }
};

struct LMeDSRegistrator : RANSACRegistrator {
    bool run(const Mat& m1, const Mat& m2, Mat& _model, Mat& mask) const {
        const double outlierRatio = 0.45;
        bool result = false;
        Mat ms1, ms2, err, errf, model, bestModel;
        int d1 = m1.channels() > 1 ? m1.channels() : m1.cols;
        int d2 = m2.channels() > 1 ? m2.channels() : m2.cols;
        int count = m1.checkVector(d1), count2 = m2.checkVector(d2);
        double minMedian = DBL_MAX;

        RNG rng((uint64)-1);

        CV_Assert(confidence > 0 && confidence < 1);
        CV_Assert(count >= 0 && count2 == count);
        if (count < modelPoints) return false;

        mask.create(count, 1, CV_8U);
        Mat mask0 = mask;

        if (count == modelPoints) {
            if (cb.runKernel(m1, m2, bestModel) <= 0) return false;
            bestModel.copyTo(_model);
            mask.setTo(Scalar::all(1));
            return true;
        }

        int iter, niters = RANSACUpdateNumIters(confidence, outlierRatio, modelPoints, maxIters);
        niters = std::max(niters, 3);

        for (iter = 0; iter < niters; iter++) {
            if (count > modelPoints) {
                bool found = getSubset(m1, m2, ms1, ms2, rng);
                if (!found) {
                    if (iter == 0) return false;
                    break;
                }
            }
            int nmodels = cb.runKernel(ms1, ms2, model);
            if (nmodels <= 0) continue;
            cb.computeError(m1, m2, model, err);
            errf = err;
            // non-negative floats order like their bit patterns (OpenCV sorts them as ints)
            int* e = errf.ptr<int>();
            std::nth_element(e, e + count / 2, e + count);
            double median = errf.at<float>(count / 2);
            if (median < minMedian) {
                minMedian = median;
                model.copyTo(bestModel);
            }
        }

        if (minMedian < DBL_MAX) {
            double sigma = 2.5 * 1.4826 * (1 + 5. / (count - modelPoints)) * std::sqrt(minMedian);
            sigma = std::max(sigma, 0.001);
            count = findInliers(m1, m2, bestModel, err, mask, sigma);
            if (mask0.data != mask.data) mask.copyTo(mask0);
            mask = mask0;
            bestModel.copyTo(_model);
            result = count >= modelPoints;
        } else {
            _model.release();
        }
        return result;
    }
};

// ------------------------------------------------------------------------------------
// HomographyRefineCallback + LMSolverImpl (levmarq.cpp)
// ------------------------------------------------------------------------------------
struct HomographyRefine {
    Mat src, dst;
    // r = H(M) - m (2N x 1), J = dr/dh (2N x 9) if requested
    void compute(const Mat& param, Mat& err, Mat* Jac) const {
        int i, count = src.checkVector(2);
        err.create(count * 2, 1, CV_64F);
        Mat J;
        if (Jac) {
            Jac->create(count * 2, param.rows, CV_64F);
            std::memset(Jac->data, 0, Jac->total() * sizeof(double));  // == setTo(0.)
            J = *Jac;
        }
        const Point2f* M = src.ptr<Point2f>();
        const Point2f* m = dst.ptr<Point2f>();
        const double* h = param.ptr<double>();
        double* errptr = err.ptr<double>();
        double* Jptr = J.data ? J.ptr<double>() : 0;

        for (i = 0; i < count; i++) {
            double Mx = M[i].x, My = M[i].y;
            double ww = h[6] * Mx + h[7] * My + h[8];
            ww = std::fabs(ww) > DBL_EPSILON ? 1. / ww : 0;
            double xi = (h[0] * Mx + h[1] * My + h[2]) * ww;
            double yi = (h[3] * Mx + h[4] * My + h[5]) * ww;
            errptr[i * 2] = xi - m[i].x;
            errptr[i * 2 + 1] = yi - m[i].y;
            if (Jptr) {
                Jptr[0] = Mx * ww; Jptr[1] = My * ww; Jptr[2] = ww;
                Jptr[6] = -Mx * ww * xi; Jptr[7] = -My * ww * xi; Jptr[8] = -ww * xi;
                Jptr[12] = Mx * ww; Jptr[13] = My * ww; Jptr[14] = ww;
                Jptr[15] = -Mx * ww * yi; Jptr[16] = -My * ww * yi; Jptr[17] = -ww * yi;
                Jptr += 18;
            }
        }
    }
};

static int runLM(const HomographyRefine& cb, Mat& param0, int maxIters) {
    const double epsx = FLT_EPSILON, epsf = FLT_EPSILON;
    Mat x, xd, r, rd, J, A, Ap, v, temp_d, d;
    int lx = param0.rows + param0.cols - 1;
    param0.convertTo(x, CV_64F);
    if (x.cols != 1) transpose(x, x);

    cb.compute(x, r, &J);
    double S = normL2Sqr(r);
    mulTransposedATA(J, A);
    gemvTransposed(J, r, v);

    Mat D(lx, 1, CV_64F);
    for (int i = 0; i < lx; i++) D.at<double>(i) = A.at<double>(i, i);

    const double Rlo = 0.25, Rhi = 0.75;
    double lambda = 1, lc = 0.75;
    int i, iter = 0;

    for (;;) {
        A.copyTo(Ap);
        for (i = 0; i < lx; i++) Ap.at<double>(i, i) += lambda * D.at<double>(i);
        solve(Ap, v, d, DECOMP_EIG);
        subtract(x, d, xd);
        cb.compute(xd, rd, nullptr);
        double Sd = normL2Sqr(rd);
        // temp_d = -A*d + 2*v
        temp_d.create(lx, 1, CV_64F);
        gemvRows(A.ptr<double>(), A.step / sizeof(double), lx, lx, d.ptr<double>(), -1, v.ptr<double>(), 2, temp_d.ptr<double>());
        double dS = dot64(d, temp_d);
        double R = (S - Sd) / (std::fabs(dS) > DBL_EPSILON ? dS : 1);

        if (R > Rhi) {
            lambda *= 0.5;
            if (lambda < lc) lambda = 0;
        } else if (R < Rlo) {
            // find new nu if R too low
            double t = dot64(d, v);
            double nu = (Sd - S) / (std::fabs(t) > DBL_EPSILON ? t : 1) + 2;
            nu = std::min(std::max(nu, 2.), 10.);
            if (lambda == 0) {
                invert(A, Ap, DECOMP_EIG);
                double maxval = DBL_EPSILON;
                for (i = 0; i < lx; i++) maxval = std::max(maxval, std::abs(Ap.at<double>(i, i)));
                lambda = lc = 1. / maxval;
                nu *= 0.5;
            }
            lambda *= nu;
        }

        if (Sd < S) {
            S = Sd;
            std::swap(x, xd);
            cb.compute(x, r, &J);
            mulTransposedATA(J, A);
            gemvTransposed(J, r, v);
        }

        iter++;
        bool proceed = iter < maxIters && normInf(d) >= epsx && normInf(r) >= epsf;
        if (!proceed) break;
    }

    if (param0.rows != x.rows || param0.cols != x.cols) transpose(x, x);
    x.convertTo(param0, param0.type());
    if (iter == maxIters) iter = -iter;
    return iter;
}

// cv::convertPointsFromHomogeneous for 3-channel point sets -> 2D (CV_32F or CV_64F)
static Mat fromHomogeneous(const Mat& p, int npoints) {
    Mat src = p.reshape(3, npoints);
    int depth = src.depth();
    Mat dst;
    if (depth == CV_32S || depth == CV_32F) {
        dst.create(npoints, 1, CV_32FC2);
        Point2f* d = dst.ptr<Point2f>();
        for (int i = 0; i < npoints; i++) {
            if (depth == CV_32S) {
                const int* s = src.ptr<int>() + i * 3;
                float scale = s[2] != 0 ? 1.f / s[2] : 1.f;
                d[i] = Point2f(s[0] * scale, s[1] * scale);
            } else {
                const float* s = src.ptr<float>() + i * 3;
                float scale = scaleFor(s[2]);
                d[i] = Point2f(s[0] * scale, s[1] * scale);
            }
        }
    } else if (depth == CV_64F) {
        dst.create(npoints, 1, CV_64FC2);
        Point2d* d = dst.ptr<Point2d>();
        for (int i = 0; i < npoints; i++) {
            const double* s = src.ptr<double>() + i * 3;
            double scale = scaleFor(s[2]);
            d[i] = Point2d(s[0] * scale, s[1] * scale);
        }
    } else
        CV_Error(Error::StsUnsupportedFormat, "convertPointsFromHomogeneous: unsupported depth");
    return dst;
}

}  // namespace fundam_detail

using namespace fundam_detail;

Mat findHomography(InputArray _points1, InputArray _points2, int method, double ransacReprojThreshold, OutputArray _mask,
                   const int maxIters, const double confidence) {
    const double defaultRANSACReprojThreshold = 3;
    bool result = false;

    Mat points1 = _points1.getMat(), points2 = _points2.getMat();
    Mat src, dst, H, tempMask;
    int npoints = -1;

    for (int i = 1; i <= 2; i++) {
        Mat& p = i == 1 ? points1 : points2;
        Mat& m = i == 1 ? src : dst;
        npoints = p.checkVector(2, -1, false);
        if (npoints < 0) {
            npoints = p.checkVector(3, -1, false);
            if (npoints < 0) CV_Error(Error::StsBadArg, "The input arrays should be 2D or 3D point sets");
            if (npoints == 0) return Mat();
            p = fromHomogeneous(p, npoints);
        }
        // Need at least 4 point correspondences to calculate Homography
        if (npoints < 4)
            CV_Error(Error::StsVecLengthErr, "The input arrays should have at least 4 corresponding point sets to calculate Homography");
        p.reshape(2, npoints).convertTo(m, CV_32F);
    }

    CV_Assert(src.checkVector(2) == dst.checkVector(2));

    if (ransacReprojThreshold <= 0) ransacReprojThreshold = defaultRANSACReprojThreshold;

    HomographyEstimator cb;

    if (method == 0 || npoints == 4) {
        tempMask = Mat::ones(npoints, 1, CV_8U);
        result = cb.runKernel(src, dst, H) > 0;
    } else if (method == RANSAC) {
        RANSACRegistrator reg{cb, 4, ransacReprojThreshold, confidence, maxIters};
        result = reg.run(src, dst, H, tempMask);
    } else if (method == LMEDS) {
        LMeDSRegistrator reg{{cb, 4, 0, confidence, maxIters}};
        result = reg.run(src, dst, H, tempMask);
    } else if (method == RHO) {
        CV_Error(Error::StsNotImplemented, "findHomography: RHO is not supported by cvlite");
    } else
        CV_Error(Error::StsBadArg, "Unknown estimation method");

    if (result && npoints > 4) {
        // save the original points before compressing
        const int npoints_input = npoints;
        const Mat src_input = src.clone();
        const Mat dst_input = dst.clone();

        compressElems(src.ptr<Point2f>(), tempMask.ptr<uchar>(), 1, npoints);
        npoints = compressElems(dst.ptr<Point2f>(), tempMask.ptr<uchar>(), 1, npoints);
        if (npoints > 0) {
            Mat src1 = src.rowRange(0, npoints);
            Mat dst1 = dst.rowRange(0, npoints);
            src = src1;
            dst = dst1;
            if (method == RANSAC || method == LMEDS) cb.runKernel(src, dst, H);
            Mat H8(9, 1, CV_64F, H.ptr<double>());
            HomographyRefine refine{src, dst};
            runLM(refine, H8, 10);
            H.convertTo(H, H.type(), scaleFor(H.at<double>(2, 2)));

            // find new inliers on all input points
            const float thr_sqr = static_cast<float>(ransacReprojThreshold * ransacReprojThreshold);
            Mat errors;
            cb.computeError(src_input, dst_input, H, errors);
            uchar* maskptr = tempMask.ptr<uchar>();
            const float* const errors_ptr = errors.ptr<float>();
            for (int i = 0; i < npoints_input; i++) maskptr[i] = static_cast<uchar>(errors_ptr[i] <= thr_sqr);
        }
    }

    if (result) {
        if (_mask.needed()) tempMask.copyTo(_mask);
    } else {
        H.release();
        if (_mask.needed()) {
            tempMask = Mat::zeros(npoints >= 0 ? npoints : 0, 1, CV_8U);
            tempMask.copyTo(_mask);
        }
    }
    return H;
}

Mat findHomography(InputArray _points1, InputArray _points2, OutputArray _mask, int method, double ransacReprojThreshold) {
    return findHomography(_points1, _points2, method, ransacReprojThreshold, _mask);
}

}  // namespace CVLITE_NAMESPACE
