// cvlite linear algebra: invert / solve / determinant / eigen / SVD.
//
// Port of the generic code paths of OpenCV 4.14 modules/core/src/lapack.cpp and
// modules/core/src/matrix_decomp.cpp (Apache-2.0). The arithmetic is kept in exactly
// the same order as OpenCV so that results are bit-identical:
//   * LU with partial pivoting (hal::LU32f/LU64f), Cholesky, Householder QR,
//   * cyclic Jacobi eigen-solver for symmetric matrices (JacobiImpl_),
//   * one-sided Jacobi SVD (JacobiSVDImpl_) incl. the random completion of the left
//     singular basis (cv::RNG seeded with 0x12345678),
//   * the closed-form 2x2 / 3x3 inverse and solve used by OpenCV for small matrices.
// lapack.cpp/matrix_decomp.cpp are not CPU-dispatched in OpenCV, so on x86 they run
// with SSE2/SSE3 only (no fused multiply-add).  The few explicit universal-intrinsic
// v_fma() sites are fused only on AArch64 (CVLITE_BASELINE_FMA below).
#include "cvlite/core.hpp"
#include "cvlite/private.hpp"

#include <limits>
#include <vector>

// OpenCV's *baseline* (non-dispatched) SIMD code uses fused multiply-add only where the
// baseline ISA has it: AArch64 NEON yes, x86 SSE2/SSE3 no.
#ifndef CVLITE_BASELINE_FMA
#if defined(__aarch64__) || defined(_M_ARM64)
#define CVLITE_BASELINE_FMA 1
#else
#define CVLITE_BASELINE_FMA 0
#endif
#endif

namespace CVLITE_NAMESPACE {

namespace lapack_detail {

// ------------------------------------------------------------------------------------
// LU / Cholesky / QR (matrix_decomp.cpp)
// ------------------------------------------------------------------------------------
template <typename _Tp>
static int LUImpl(_Tp* A, size_t astep, int m, _Tp* b, size_t bstep, int n, _Tp eps) {
    int i, j, k, p = 1;
    astep /= sizeof(A[0]);
    bstep /= sizeof(b[0]);

    for (i = 0; i < m; i++) {
        k = i;
        for (j = i + 1; j < m; j++)
            if (std::abs(A[j * astep + i]) > std::abs(A[k * astep + i])) k = j;

        if (std::abs(A[k * astep + i]) < eps) return 0;

        if (k != i) {
            for (j = i; j < m; j++) std::swap(A[i * astep + j], A[k * astep + j]);
            if (b)
                for (j = 0; j < n; j++) std::swap(b[i * bstep + j], b[k * bstep + j]);
            p = -p;
        }

        _Tp d = -1 / A[i * astep + i];

        for (j = i + 1; j < m; j++) {
            _Tp alpha = A[j * astep + i] * d;
            for (k = i + 1; k < m; k++) A[j * astep + k] += alpha * A[i * astep + k];
            if (b)
                for (k = 0; k < n; k++) b[j * bstep + k] += alpha * b[i * bstep + k];
        }
    }

    if (b) {
        for (i = m - 1; i >= 0; i--)
            for (j = 0; j < n; j++) {
                _Tp s = b[i * bstep + j];
                for (k = i + 1; k < m; k++) s -= A[i * astep + k] * b[k * bstep + j];
                b[i * bstep + j] = s / A[i * astep + i];
            }
    }
    return p;
}

int LU32f(float* A, size_t astep, int m, float* b, size_t bstep, int n) { return LUImpl(A, astep, m, b, bstep, n, FLT_EPSILON * 10); }
int LU64f(double* A, size_t astep, int m, double* b, size_t bstep, int n) { return LUImpl(A, astep, m, b, bstep, n, DBL_EPSILON * 100); }

template <typename _Tp>
static bool CholImpl(_Tp* A, size_t astep, int m, _Tp* b, size_t bstep, int n) {
    _Tp* L = A;
    int i, j, k;
    double s;
    astep /= sizeof(A[0]);
    bstep /= sizeof(b[0]);

    for (i = 0; i < m; i++) {
        for (j = 0; j < i; j++) {
            s = A[i * astep + j];
            for (k = 0; k < j; k++) s -= L[i * astep + k] * L[j * astep + k];
            L[i * astep + j] = (_Tp)(s * L[j * astep + j]);
        }
        s = A[i * astep + i];
        for (k = 0; k < j; k++) {
            double t = L[i * astep + k];
            s -= t * t;
        }
        if (s < std::numeric_limits<_Tp>::epsilon()) return false;
        L[i * astep + i] = (_Tp)(1. / std::sqrt(s));
    }

    if (!b) {
        for (i = 0; i < m; i++) L[i * astep + i] = 1 / L[i * astep + i];
        return true;
    }

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            s = b[i * bstep + j];
            for (k = 0; k < i; k++) s -= L[i * astep + k] * b[k * bstep + j];
            b[i * bstep + j] = (_Tp)(s * L[i * astep + i]);
        }
    }

    for (i = m - 1; i >= 0; i--) {
        for (j = 0; j < n; j++) {
            s = b[i * bstep + j];
            for (k = m - 1; k > i; k--) s -= L[k * astep + i] * b[k * bstep + j];
            b[i * bstep + j] = (_Tp)(s * L[i * astep + i]);
        }
    }
    for (i = 0; i < m; i++) L[i * astep + i] = 1 / L[i * astep + i];
    return true;
}

bool Cholesky32f(float* A, size_t astep, int m, float* b, size_t bstep, int n) { return CholImpl(A, astep, m, b, bstep, n); }
bool Cholesky64f(double* A, size_t astep, int m, double* b, size_t bstep, int n) { return CholImpl(A, astep, m, b, bstep, n); }

template <typename _Tp> static inline int signOf(_Tp x) { return x >= (_Tp)0 ? 1 : -1; }

template <typename _Tp>
static int QRImpl(_Tp* A, size_t astep, int m, int n, int k, _Tp* b, size_t bstep, _Tp* hFactors, _Tp eps) {
    astep /= sizeof(_Tp);
    bstep /= sizeof(_Tp);
    size_t buf_size = m ? m + n : hFactors != NULL;
    std::vector<_Tp> buffer(buf_size);
    _Tp* vl = buffer.data();
    if (hFactors == NULL) hFactors = vl + m;

    for (int l = 0; l < n; l++) {
        int vlSize = m - l;
        _Tp vlNorm = (_Tp)0;
        for (int i = 0; i < vlSize; i++) {
            vl[i] = A[(l + i) * astep + l];
            vlNorm += vl[i] * vl[i];
        }
        _Tp tmpV = vl[0];
        vl[0] = vl[0] + signOf(vl[0]) * std::sqrt(vlNorm);
        vlNorm = std::sqrt(vlNorm + vl[0] * vl[0] - tmpV * tmpV);
        for (int i = 0; i < vlSize; i++) vl[i] /= vlNorm;
        for (int j = l; j < n; j++) {
            _Tp v_lA = (_Tp)0;
            for (int i = l; i < m; i++) v_lA += vl[i - l] * A[i * astep + j];
            for (int i = l; i < m; i++) A[i * astep + j] -= 2 * vl[i - l] * v_lA;
        }
        hFactors[l] = vl[0] * vl[0];
        for (int i = 1; i < vlSize; i++) A[(l + i) * astep + l] = vl[i] / vl[0];
    }

    if (b) {
        for (int l = 0; l < n; l++) {
            vl[0] = (_Tp)1;
            for (int j = 1; j < m - l; j++) vl[j] = A[(j + l) * astep + l];
            for (int j = 0; j < k; j++) {
                _Tp v_lB = (_Tp)0;
                for (int i = l; i < m; i++) v_lB += vl[i - l] * b[i * bstep + j];
                for (int i = l; i < m; i++) b[i * bstep + j] -= 2 * vl[i - l] * v_lB * hFactors[l];
            }
        }
        for (int i = n - 1; i >= 0; i--) {
            for (int j = n - 1; j > i; j--)
                for (int p = 0; p < k; p++) b[i * bstep + p] -= b[j * bstep + p] * A[i * astep + j];
            if (std::abs(A[i * astep + i]) < eps) return 0;
            for (int p = 0; p < k; p++) b[i * bstep + p] /= A[i * astep + i];
        }
    }
    return 1;
}

// ------------------------------------------------------------------------------------
// Jacobi eigenvalue algorithm (lapack.cpp JacobiImpl_)
// ------------------------------------------------------------------------------------
template <typename _Tp> static inline _Tp hypotT(_Tp a, _Tp b) {
    a = std::abs(a);
    b = std::abs(b);
    if (a > b) {
        b /= a;
        return a * std::sqrt(1 + b * b);
    }
    if (b > 0) {
        a /= b;
        return b * std::sqrt(1 + a * a);
    }
    return 0;
}

template <typename _Tp>
static bool JacobiImpl_(_Tp* A, size_t astep, _Tp* W, _Tp* V, size_t vstep, int n) {
    const _Tp eps = std::numeric_limits<_Tp>::epsilon();
    int i, j, k, m;

    astep /= sizeof(A[0]);
    if (V) {
        vstep /= sizeof(V[0]);
        for (i = 0; i < n; i++) {
            for (j = 0; j < n; j++) V[i * vstep + j] = (_Tp)0;
            V[i * vstep + i] = (_Tp)1;
        }
    }

    int iters, maxIters = n * n * 30;
    std::vector<int> ind(2 * (size_t)n + 2);
    int* indR = ind.data();
    int* indC = indR + n;
    _Tp mv = (_Tp)0;

    for (k = 0; k < n; k++) {
        W[k] = A[(astep + 1) * k];
        if (k < n - 1) {
            for (m = k + 1, mv = std::abs(A[astep * k + m]), i = k + 2; i < n; i++) {
                _Tp val = std::abs(A[astep * k + i]);
                if (mv < val) mv = val, m = i;
            }
            indR[k] = m;
        }
        if (k > 0) {
            for (m = 0, mv = std::abs(A[k]), i = 1; i < k; i++) {
                _Tp val = std::abs(A[astep * i + k]);
                if (mv < val) mv = val, m = i;
            }
            indC[k] = m;
        }
    }

    if (n > 1)
        for (iters = 0; iters < maxIters; iters++) {
            // find index (k,l) of pivot p
            for (k = 0, mv = std::abs(A[indR[0]]), i = 1; i < n - 1; i++) {
                _Tp val = std::abs(A[astep * i + indR[i]]);
                if (mv < val) mv = val, k = i;
            }
            int l = indR[k];
            for (i = 1; i < n; i++) {
                _Tp val = std::abs(A[astep * indC[i] + i]);
                if (mv < val) mv = val, k = indC[i], l = i;
            }

            _Tp p = A[astep * k + l];
            if (std::abs(p) <= eps) break;
            _Tp y = (_Tp)((W[l] - W[k]) * 0.5);
            _Tp t = std::abs(y) + hypotT(p, y);
            _Tp s = hypotT(p, t);
            _Tp c = t / s;
            s = p / s;
            t = (p / t) * p;
            if (y < 0) s = -s, t = -t;
            A[astep * k + l] = 0;

            W[k] -= t;
            W[l] += t;

            _Tp a0, b0;
#define CVLITE_ROTATE(v0, v1) a0 = v0, b0 = v1, v0 = a0 * c - b0 * s, v1 = a0 * s + b0 * c
            for (i = 0; i < k; i++) CVLITE_ROTATE(A[astep * i + k], A[astep * i + l]);
            for (i = k + 1; i < l; i++) CVLITE_ROTATE(A[astep * k + i], A[astep * i + l]);
            for (i = l + 1; i < n; i++) CVLITE_ROTATE(A[astep * k + i], A[astep * l + i]);
            if (V)
                for (i = 0; i < n; i++) CVLITE_ROTATE(V[vstep * k + i], V[vstep * l + i]);
#undef CVLITE_ROTATE

            for (j = 0; j < 2; j++) {
                int idx = j == 0 ? k : l;
                if (idx < n - 1) {
                    for (m = idx + 1, mv = std::abs(A[astep * idx + m]), i = idx + 2; i < n; i++) {
                        _Tp val = std::abs(A[astep * idx + i]);
                        if (mv < val) mv = val, m = i;
                    }
                    indR[idx] = m;
                }
                if (idx > 0) {
                    for (m = 0, mv = std::abs(A[idx]), i = 1; i < idx; i++) {
                        _Tp val = std::abs(A[astep * i + idx]);
                        if (mv < val) mv = val, m = i;
                    }
                    indC[idx] = m;
                }
            }
        }

    // sort eigenvalues & eigenvectors
    for (k = 0; k < n - 1; k++) {
        m = k;
        for (i = k + 1; i < n; i++)
            if (W[m] < W[i]) m = i;
        if (k != m) {
            std::swap(W[m], W[k]);
            if (V)
                for (i = 0; i < n; i++) std::swap(V[vstep * m + i], V[vstep * k + i]);
        }
    }
    return true;
}

bool Jacobi(float* S, size_t sstep, float* e, float* E, size_t estep, int n) { return JacobiImpl_(S, sstep, e, E, estep, n); }
bool Jacobi(double* S, size_t sstep, double* e, double* E, size_t estep, int n) { return JacobiImpl_(S, sstep, e, E, estep, n); }

// ------------------------------------------------------------------------------------
// One-sided Jacobi SVD (lapack.cpp JacobiSVDImpl_)
// ------------------------------------------------------------------------------------
// VBLAS<T>::givens: OpenCV rotates the rows of Vt with universal intrinsics:
//   t0 = v_fma(a, c, b*s);  t1 = v_fma(a, -s, b*c)
// for the first floor(n/lanes)*lanes elements (128-bit baseline: 4 floats / 2 doubles;
// for float only when n >= 4).  On x86 v_fma is mul+add which equals the scalar code.
template <typename _Tp> static int givensVec(_Tp* a, _Tp* b, int n, _Tp c, _Tp s) {
#if CVLITE_BASELINE_FMA
    const int lanes = (int)(16 / sizeof(_Tp));
    if (sizeof(_Tp) == sizeof(float) && n < lanes) return 0;
    int k = 0;
    for (; k <= n - lanes; k += lanes)
        for (int q = 0; q < lanes; q++) {
            _Tp a0 = a[k + q], b0 = b[k + q];
            _Tp t0 = std::fma(a0, c, b0 * s);
            _Tp t1 = std::fma(a0, -s, b0 * c);
            a[k + q] = t0;
            b[k + q] = t1;
        }
    return k;
#else
    (void)a; (void)b; (void)n; (void)c; (void)s;
    return 0;
#endif
}

template <typename _Tp>
static void JacobiSVDImpl_(_Tp* At, size_t astep, _Tp* _W, _Tp* Vt, size_t vstep, int m, int n, int n1, double minval, _Tp eps) {
    std::vector<double> Wbuf(n);
    double* W = Wbuf.data();
    int i, j, k, iter, max_iter = std::max(m, 30);
    _Tp c, s;
    double sd;
    astep /= sizeof(At[0]);
    vstep /= sizeof(Vt[0]);

    for (i = 0; i < n; i++) {
        for (k = 0, sd = 0; k < m; k++) {
            _Tp t = At[i * astep + k];
            sd += (double)t * t;
        }
        W[i] = sd;
        if (Vt) {
            for (k = 0; k < n; k++) Vt[i * vstep + k] = 0;
            Vt[i * vstep + i] = 1;
        }
    }

    for (iter = 0; iter < max_iter; iter++) {
        bool changed = false;
        for (i = 0; i < n - 1; i++)
            for (j = i + 1; j < n; j++) {
                _Tp *Ai = At + i * astep, *Aj = At + j * astep;
                double a = W[i], p = 0, b = W[j];
                for (k = 0; k < m; k++) p += (double)Ai[k] * Aj[k];

                if (std::abs(p) <= eps * std::sqrt((double)a * b)) continue;

                p *= 2;
                double beta = a - b, gamma = hypotT((double)p, beta);
                if (beta < 0) {
                    double delta = (gamma - beta) * 0.5;
                    s = (_Tp)std::sqrt(delta / gamma);
                    c = (_Tp)(p / (gamma * s * 2));
                } else {
                    c = (_Tp)std::sqrt((gamma + beta) / (gamma * 2));
                    s = (_Tp)(p / (gamma * c * 2));
                }

                a = b = 0;
                for (k = 0; k < m; k++) {
                    _Tp t0 = c * Ai[k] + s * Aj[k];
                    _Tp t1 = -s * Ai[k] + c * Aj[k];
                    Ai[k] = t0;
                    Aj[k] = t1;
                    a += (double)t0 * t0;
                    b += (double)t1 * t1;
                }
                W[i] = a;
                W[j] = b;
                changed = true;

                if (Vt) {
                    _Tp *Vi = Vt + i * vstep, *Vj = Vt + j * vstep;
                    k = givensVec(Vi, Vj, n, c, s);
                    for (; k < n; k++) {
                        _Tp t0 = c * Vi[k] + s * Vj[k];
                        _Tp t1 = -s * Vi[k] + c * Vj[k];
                        Vi[k] = t0;
                        Vj[k] = t1;
                    }
                }
            }
        if (!changed) break;
    }

    for (i = 0; i < n; i++) {
        for (k = 0, sd = 0; k < m; k++) {
            _Tp t = At[i * astep + k];
            sd += (double)t * t;
        }
        W[i] = std::sqrt(sd);
    }

    for (i = 0; i < n - 1; i++) {
        j = i;
        for (k = i + 1; k < n; k++)
            if (W[j] < W[k]) j = k;
        if (i != j) {
            std::swap(W[i], W[j]);
            if (Vt) {
                for (k = 0; k < m; k++) std::swap(At[i * astep + k], At[j * astep + k]);
                for (k = 0; k < n; k++) std::swap(Vt[i * vstep + k], Vt[j * vstep + k]);
            }
        }
    }

    for (i = 0; i < n; i++) _W[i] = (_Tp)W[i];

    if (!Vt) return;

    RNG rng(0x12345678);
    for (i = 0; i < n1; i++) {
        sd = i < n ? W[i] : 0;

        for (int ii = 0; ii < 100 && sd <= minval; ii++) {
            // zero singular value: complete the left basis with a random vector orthogonalised
            // against the previous ones (Gram-Schmidt, twice)
            const _Tp val0 = (_Tp)(1. / m);
            for (k = 0; k < m; k++) {
                _Tp val = (rng.next() & 256) != 0 ? val0 : -val0;
                At[i * astep + k] = val;
            }
            for (iter = 0; iter < 2; iter++) {
                for (j = 0; j < i; j++) {
                    sd = 0;
                    for (k = 0; k < m; k++) sd += At[i * astep + k] * At[j * astep + k];
                    _Tp asum = 0;
                    for (k = 0; k < m; k++) {
                        _Tp t = (_Tp)(At[i * astep + k] - sd * At[j * astep + k]);
                        At[i * astep + k] = t;
                        asum += std::abs(t);
                    }
                    asum = asum > eps * 100 ? 1 / asum : 0;
                    for (k = 0; k < m; k++) At[i * astep + k] *= asum;
                }
            }
            sd = 0;
            for (k = 0; k < m; k++) {
                _Tp t = At[i * astep + k];
                sd += (double)t * t;
            }
            sd = std::sqrt(sd);
        }

        s = (_Tp)(sd > minval ? 1 / sd : 0.);
        for (k = 0; k < m; k++) At[i * astep + k] *= s;
    }
}

void JacobiSVD(float* At, size_t astep, float* W, float* Vt, size_t vstep, int m, int n, int n1 = -1) {
    JacobiSVDImpl_(At, astep, W, Vt, vstep, m, n, !Vt ? 0 : n1 < 0 ? n : n1, FLT_MIN, FLT_EPSILON * 2);
}
void JacobiSVD(double* At, size_t astep, double* W, double* Vt, size_t vstep, int m, int n, int n1 = -1) {
    JacobiSVDImpl_(At, astep, W, Vt, vstep, m, n, !Vt ? 0 : n1 < 0 ? n : n1, DBL_MIN, DBL_EPSILON * 10);
}

// ------------------------------------------------------------------------------------
// SVD back substitution (lapack.cpp SVBkSbImpl_)
// ------------------------------------------------------------------------------------
template <typename T1, typename T2, typename T3>
static void MatrAXPY(int m, int n, const T1* x, int dx, const T2* a, int inca, T3* y, int dy) {
    int i;
    for (i = 0; i < m; i++, x += dx, y += dy) {
        T2 s = a[i * inca];
        int j = 0;
        for (; j <= n - 4; j += 4) {
            T3 t0 = (T3)(y[j] + s * x[j]);
            T3 t1 = (T3)(y[j + 1] + s * x[j + 1]);
            y[j] = t0;
            y[j + 1] = t1;
            t0 = (T3)(y[j + 2] + s * x[j + 2]);
            t1 = (T3)(y[j + 3] + s * x[j + 3]);
            y[j + 2] = t0;
            y[j + 3] = t1;
        }
        for (; j < n; j++) y[j] = (T3)(y[j] + s * x[j]);
    }
}

template <typename T>
static void SVBkSbImpl_(int m, int n, const T* w, int incw, const T* u, int ldu, bool uT, const T* v, int ldv, bool vT,
                        const T* b, int ldb, int nb, T* x, int ldx, double* buffer, T eps) {
    double threshold = 0;
    int udelta0 = uT ? ldu : 1, udelta1 = uT ? 1 : ldu;
    int vdelta0 = vT ? ldv : 1, vdelta1 = vT ? 1 : ldv;
    int i, j, nm = std::min(m, n);

    if (!b) nb = m;

    for (i = 0; i < n; i++)
        for (j = 0; j < nb; j++) x[i * ldx + j] = 0;

    for (i = 0; i < nm; i++) threshold += w[i * incw];
    threshold *= eps;

    // v * inv(w) * uT * b
    for (i = 0; i < nm; i++, u += udelta0, v += vdelta0) {
        double wi = w[i * incw];
        if ((double)std::abs(wi) <= threshold) continue;
        wi = 1 / wi;

        if (nb == 1) {
            double s = 0;
            if (b)
                for (j = 0; j < m; j++) s += u[j * udelta1] * b[j * ldb];
            else
                s = u[0];
            s *= wi;
            for (j = 0; j < n; j++) x[j * ldx] = (T)(x[j * ldx] + s * v[j * vdelta1]);
        } else {
            if (b) {
                for (j = 0; j < nb; j++) buffer[j] = 0;
                MatrAXPY(m, nb, b, ldb, u, udelta1, buffer, 0);
                for (j = 0; j < nb; j++) buffer[j] *= wi;
            } else {
                for (j = 0; j < nb; j++) buffer[j] = u[j * udelta1] * wi;
            }
            MatrAXPY(n, nb, buffer, 0, v, vdelta1, x, ldx);
        }
    }
}

static void SVBkSb(int m, int n, const float* w, size_t wstep, const float* u, size_t ustep, bool uT, const float* v,
                   size_t vstep, bool vT, const float* b, size_t bstep, int nb, float* x, size_t xstep, double* buffer) {
    SVBkSbImpl_(m, n, w, wstep ? (int)(wstep / sizeof(w[0])) : 1, u, (int)(ustep / sizeof(u[0])), uT, v,
                (int)(vstep / sizeof(v[0])), vT, b, (int)(bstep / sizeof(b[0])), nb, x, (int)(xstep / sizeof(x[0])), buffer,
                (float)(DBL_EPSILON * 2));
}
static void SVBkSb(int m, int n, const double* w, size_t wstep, const double* u, size_t ustep, bool uT, const double* v,
                   size_t vstep, bool vT, const double* b, size_t bstep, int nb, double* x, size_t xstep, double* buffer) {
    SVBkSbImpl_(m, n, w, wstep ? (int)(wstep / sizeof(w[0])) : 1, u, (int)(ustep / sizeof(u[0])), uT, v,
                (int)(vstep / sizeof(v[0])), vT, b, (int)(bstep / sizeof(b[0])), nb, x, (int)(xstep / sizeof(x[0])), buffer,
                DBL_EPSILON * 2);
}

static inline size_t alignSize(size_t sz, int n) { return (sz + n - 1) & -n; }

// SVD::compute (lapack.cpp _SVDcompute)
enum { SVD_MODIFY_A = 1, SVD_NO_UV = 2, SVD_FULL_UV = 4 };
static void SVDcompute(InputArray _aarr, OutputArray _w, OutputArray _u, OutputArray _vt, int flags) {
    Mat src = _aarr.getMat();
    int m = src.rows, n = src.cols;
    int type = src.type();
    bool compute_uv = _u.needed() || _vt.needed();
    bool full_uv = (flags & SVD_FULL_UV) != 0;

    CV_Assert(type == CV_32F || type == CV_64F);

    if (flags & SVD_NO_UV) {
        _u.release();
        _vt.release();
        compute_uv = full_uv = false;
    }

    bool at = false;
    if (m < n) {
        std::swap(m, n);
        at = true;
    }

    int urows = full_uv ? m : n;
    size_t esz = src.elemSize(), astep = alignSize(m * esz, 16), vstep = alignSize(n * esz, 16);
    std::vector<double> bufv((urows * astep + n * vstep + n * esz + 32) / sizeof(double) + 8);
    uchar* buf = (uchar*)bufv.data();
    Mat temp_a(n, m, type, buf, astep);
    Mat temp_w(n, 1, type, buf + urows * astep);
    Mat temp_u(urows, m, type, buf, astep), temp_v;

    if (compute_uv) {
        size_t off = urows * astep + n * esz;
        off = alignSize(off, 16);
        temp_v = Mat(n, n, type, buf + off, vstep);
    }

    if (urows > n) temp_u = Scalar::all(0);

    if (!at)
        transpose(src, temp_a);
    else
        src.copyTo(temp_a);

    if (type == CV_32F)
        JacobiSVD(temp_a.ptr<float>(), temp_u.step, temp_w.ptr<float>(), compute_uv ? temp_v.ptr<float>() : nullptr, temp_v.step, m, n,
                  compute_uv ? urows : 0);
    else
        JacobiSVD(temp_a.ptr<double>(), temp_u.step, temp_w.ptr<double>(), compute_uv ? temp_v.ptr<double>() : nullptr, temp_v.step, m,
                  n, compute_uv ? urows : 0);
    temp_w.copyTo(_w);
    if (compute_uv) {
        if (!at) {
            if (_u.needed()) transpose(temp_u, _u);
            if (_vt.needed()) temp_v.copyTo(_vt);
        } else {
            if (_u.needed()) transpose(temp_v, _u);
            if (_vt.needed()) temp_u.copyTo(_vt);
        }
    }
}

static void SVDbackSubst(InputArray _w, InputArray _u, InputArray _vt, InputArray _rhs, OutputArray _dst) {
    Mat w = _w.getMat(), u = _u.getMat(), vt = _vt.getMat(), rhs = _rhs.getMat();
    int type = w.type(), esz = (int)w.elemSize();
    int m = u.rows, n = vt.cols, nb = rhs.data ? rhs.cols : m, nm = std::min(m, n);
    size_t wstep = w.rows == 1 ? (size_t)esz : w.cols == 1 ? (size_t)w.step : (size_t)w.step + esz;
    std::vector<double> buffer(nb + 2);
    CV_Assert(w.type() == u.type() && u.type() == vt.type() && u.data && vt.data && w.data);
    CV_Assert(u.cols >= nm && vt.rows >= nm &&
              (w.sizeOf() == Size(nm, 1) || w.sizeOf() == Size(1, nm) || w.sizeOf() == Size(vt.rows, u.cols)));
    CV_Assert(rhs.data == 0 || (rhs.type() == type && rhs.rows == m));

    _dst.create(n, nb, type);
    Mat dst = _dst.getMat();
    if (type == CV_32F)
        SVBkSb(m, n, w.ptr<float>(), wstep, u.ptr<float>(), u.step, false, vt.ptr<float>(), vt.step, true,
               rhs.data ? rhs.ptr<float>() : nullptr, rhs.step, nb, dst.ptr<float>(), dst.step, buffer.data());
    else if (type == CV_64F)
        SVBkSb(m, n, w.ptr<double>(), wstep, u.ptr<double>(), u.step, false, vt.ptr<double>(), vt.step, true,
               rhs.data ? rhs.ptr<double>() : nullptr, rhs.step, nb, dst.ptr<double>(), dst.step, buffer.data());
    else
        CV_Error(Error::StsUnsupportedFormat, "");
}

}  // namespace lapack_detail

using namespace lapack_detail;

// ====================================================================================
// determinant
// ====================================================================================
#define det2(m) ((double)m(0, 0) * m(1, 1) - (double)m(0, 1) * m(1, 0))
#define det3(m)                                                       \
    (m(0, 0) * ((double)m(1, 1) * m(2, 2) - (double)m(1, 2) * m(2, 1)) - \
     m(0, 1) * ((double)m(1, 0) * m(2, 2) - (double)m(1, 2) * m(2, 0)) + \
     m(0, 2) * ((double)m(1, 0) * m(2, 1) - (double)m(1, 1) * m(2, 0)))

double determinant(InputArray _mat) {
    Mat mat = _mat.getMat();
    double result = 0;
    int type = mat.type(), rows = mat.rows;
    size_t step = mat.step;
    const uchar* m = mat.ptr();

    CV_Assert(!mat.empty());
    CV_Assert(mat.rows == mat.cols && (type == CV_32F || type == CV_64F));

#define Mf(y, x) ((float*)(m + y * step))[x]
#define Md(y, x) ((double*)(m + y * step))[x]
    if (type == CV_32F) {
        if (rows == 2)
            result = det2(Mf);
        else if (rows == 3)
            result = det3(Mf);
        else if (rows == 1)
            result = Mf(0, 0);
        else {
            Mat a(rows, rows, CV_32F);
            mat.copyTo(a);
            result = LU32f(a.ptr<float>(), a.step, rows, 0, 0, 0);
            if (result)
                for (int i = 0; i < rows; i++) result *= a.at<float>(i, i);
        }
    } else {
        if (rows == 2)
            result = det2(Md);
        else if (rows == 3)
            result = det3(Md);
        else if (rows == 1)
            result = Md(0, 0);
        else {
            Mat a(rows, rows, CV_64F);
            mat.copyTo(a);
            result = LU64f(a.ptr<double>(), a.step, rows, 0, 0, 0);
            if (result)
                for (int i = 0; i < rows; i++) result *= a.at<double>(i, i);
        }
    }
#undef Mf
#undef Md
    return result;
}

// ====================================================================================
// invert
// ====================================================================================
#define Sf(y, x) ((float*)(srcdata + y * srcstep))[x]
#define Sd(y, x) ((double*)(srcdata + y * srcstep))[x]
#define Df(y, x) ((float*)(dstdata + y * dststep))[x]
#define Dd(y, x) ((double*)(dstdata + y * dststep))[x]

// OpenCV returns a double (0 on failure; for SVD/EIG the inverse condition number).
static double invertImpl(InputArray _src, OutputArray _dst, int method) {
    bool result = false;
    Mat src = _src.getMat();
    int type = src.type();

    CV_Assert(type == CV_32F || type == CV_64F);

    size_t esz = CV_ELEM_SIZE(type);
    int m = src.rows, n = src.cols;

    if (method == DECOMP_SVD) {
        int nm = std::min(m, n);
        // same contiguous u|w|vt layout as OpenCV (the return value reads w[n-1], which for
        // m < n lies inside vt - kept identical on purpose)
        std::vector<double> buf(((size_t)(m * nm + nm + nm * n) * esz) / sizeof(double) + 2);
        uchar* p = (uchar*)buf.data();
        Mat u(m, nm, type, p);
        Mat w(nm, 1, type, u.ptr() + m * nm * esz);
        Mat vt(nm, n, type, w.ptr() + nm * esz);
        SVDcompute(src, w, u, vt, 0);
        SVDbackSubst(w, u, vt, Mat(), _dst);
        return type == CV_32F ? (w.ptr<float>()[0] >= FLT_EPSILON ? w.ptr<float>()[n - 1] / w.ptr<float>()[0] : 0)
                              : (w.ptr<double>()[0] >= DBL_EPSILON ? w.ptr<double>()[n - 1] / w.ptr<double>()[0] : 0);
    }

    CV_Assert(m == n);

    if (method == DECOMP_EIG) {
        std::vector<double> buf(((size_t)(n * n * 2 + n) * esz) / sizeof(double) + 2);
        uchar* p = (uchar*)buf.data();
        Mat u(n, n, type, p);
        Mat w(n, 1, type, u.ptr() + n * n * esz);
        Mat vt(n, n, type, w.ptr() + n * esz);
        eigen(src, w, vt);
        transpose(vt, u);
        SVDbackSubst(w, u, vt, Mat(), _dst);
        return type == CV_32F ? (w.ptr<float>()[0] >= FLT_EPSILON ? w.ptr<float>()[n - 1] / w.ptr<float>()[0] : 0)
                              : (w.ptr<double>()[0] >= DBL_EPSILON ? w.ptr<double>()[n - 1] / w.ptr<double>()[0] : 0);
    }

    CV_Assert(method == DECOMP_LU || method == DECOMP_CHOLESKY);

    // keep the source alive / unaliased if dst is the same matrix
    Mat srcKeep = src;
    _dst.create(n, n, type);
    Mat dst = _dst.getMat();
    if (dst.data == src.data) src = src.clone();
    (void)esz;

    if (n <= 3) {
        const uchar* srcdata = src.ptr();
        uchar* dstdata = dst.ptr();
        size_t srcstep = src.step;
        size_t dststep = dst.step;

        if (n == 2) {
            if (type == CV_32FC1) {
                double d = det2(Sf);
                if (d != 0.) {
                    result = true;
                    d = 1. / d;
                    // OpenCV uses the CV_SIMD128 branch here: the products are computed in float
                    const float d_32f = (float)d;
                    float s0 = Sf(0, 0) * d_32f, s1 = Sf(0, 1) * -d_32f, s2 = Sf(1, 0) * -d_32f, s3 = Sf(1, 1) * d_32f;
                    Df(0, 0) = s3;
                    Df(0, 1) = s1;
                    Df(1, 0) = s2;
                    Df(1, 1) = s0;
                }
            } else {
                double d = det2(Sd);
                if (d != 0.) {
                    result = true;
                    d = 1. / d;
                    // CV_SIMD128_64F branch: off-diagonal terms are 0 - a*d
                    double s00 = Sd(0, 0) * d, s01 = Sd(0, 1) * d, s10 = Sd(1, 0) * d, s11 = Sd(1, 1) * d;
                    Dd(0, 0) = s11;
                    Dd(0, 1) = 0 - s01;
                    Dd(1, 0) = 0 - s10;
                    Dd(1, 1) = s00;
                }
            }
        } else if (n == 3) {
            if (type == CV_32FC1) {
                double d = det3(Sf);
                if (d != 0.) {
                    double t[12];
                    result = true;
                    d = 1. / d;
                    t[0] = (((double)Sf(1, 1) * Sf(2, 2) - (double)Sf(1, 2) * Sf(2, 1)) * d);
                    t[1] = (((double)Sf(0, 2) * Sf(2, 1) - (double)Sf(0, 1) * Sf(2, 2)) * d);
                    t[2] = (((double)Sf(0, 1) * Sf(1, 2) - (double)Sf(0, 2) * Sf(1, 1)) * d);
                    t[3] = (((double)Sf(1, 2) * Sf(2, 0) - (double)Sf(1, 0) * Sf(2, 2)) * d);
                    t[4] = (((double)Sf(0, 0) * Sf(2, 2) - (double)Sf(0, 2) * Sf(2, 0)) * d);
                    t[5] = (((double)Sf(0, 2) * Sf(1, 0) - (double)Sf(0, 0) * Sf(1, 2)) * d);
                    t[6] = (((double)Sf(1, 0) * Sf(2, 1) - (double)Sf(1, 1) * Sf(2, 0)) * d);
                    t[7] = (((double)Sf(0, 1) * Sf(2, 0) - (double)Sf(0, 0) * Sf(2, 1)) * d);
                    t[8] = (((double)Sf(0, 0) * Sf(1, 1) - (double)Sf(0, 1) * Sf(1, 0)) * d);
                    Df(0, 0) = (float)t[0]; Df(0, 1) = (float)t[1]; Df(0, 2) = (float)t[2];
                    Df(1, 0) = (float)t[3]; Df(1, 1) = (float)t[4]; Df(1, 2) = (float)t[5];
                    Df(2, 0) = (float)t[6]; Df(2, 1) = (float)t[7]; Df(2, 2) = (float)t[8];
                }
            } else {
                double d = det3(Sd);
                if (d != 0.) {
                    result = true;
                    d = 1. / d;
                    double t[9];
                    t[0] = (Sd(1, 1) * Sd(2, 2) - Sd(1, 2) * Sd(2, 1)) * d;
                    t[1] = (Sd(0, 2) * Sd(2, 1) - Sd(0, 1) * Sd(2, 2)) * d;
                    t[2] = (Sd(0, 1) * Sd(1, 2) - Sd(0, 2) * Sd(1, 1)) * d;
                    t[3] = (Sd(1, 2) * Sd(2, 0) - Sd(1, 0) * Sd(2, 2)) * d;
                    t[4] = (Sd(0, 0) * Sd(2, 2) - Sd(0, 2) * Sd(2, 0)) * d;
                    t[5] = (Sd(0, 2) * Sd(1, 0) - Sd(0, 0) * Sd(1, 2)) * d;
                    t[6] = (Sd(1, 0) * Sd(2, 1) - Sd(1, 1) * Sd(2, 0)) * d;
                    t[7] = (Sd(0, 1) * Sd(2, 0) - Sd(0, 0) * Sd(2, 1)) * d;
                    t[8] = (Sd(0, 0) * Sd(1, 1) - Sd(0, 1) * Sd(1, 0)) * d;
                    Dd(0, 0) = t[0]; Dd(0, 1) = t[1]; Dd(0, 2) = t[2];
                    Dd(1, 0) = t[3]; Dd(1, 1) = t[4]; Dd(1, 2) = t[5];
                    Dd(2, 0) = t[6]; Dd(2, 1) = t[7]; Dd(2, 2) = t[8];
                }
            }
        } else {
            CV_Assert(n == 1);
            if (type == CV_32FC1) {
                double d = Sf(0, 0);
                if (d != 0.) {
                    result = true;
                    Df(0, 0) = (float)(1. / d);
                }
            } else {
                double d = Sd(0, 0);
                if (d != 0.) {
                    result = true;
                    Dd(0, 0) = 1. / d;
                }
            }
        }
        if (!result) dst = Scalar(0);
        return result;
    }

    Mat src1(n, n, type);
    src.copyTo(src1);
    setIdentity(dst);

    if (method == DECOMP_LU && type == CV_32F)
        result = LU32f(src1.ptr<float>(), src1.step, n, dst.ptr<float>(), dst.step, n) != 0;
    else if (method == DECOMP_LU && type == CV_64F)
        result = LU64f(src1.ptr<double>(), src1.step, n, dst.ptr<double>(), dst.step, n) != 0;
    else if (method == DECOMP_CHOLESKY && type == CV_32F)
        result = Cholesky32f(src1.ptr<float>(), src1.step, n, dst.ptr<float>(), dst.step, n);
    else
        result = Cholesky64f(src1.ptr<double>(), src1.step, n, dst.ptr<double>(), dst.step, n);

    if (!result) dst = Scalar(0);
    return result;
}

bool invert(InputArray src, OutputArray dst, int method) { return invertImpl(src, dst, method) != 0; }

// ====================================================================================
// solve
// ====================================================================================
bool solve(InputArray _src, InputArray _src2arg, OutputArray _dst, int method) {
    bool result = true;
    Mat src = _src.getMat(), _src2 = _src2arg.getMat();
    int type = src.type();
    bool is_normal = (method & DECOMP_NORMAL) != 0;

    CV_Assert(type == _src2.type() && (type == CV_32F || type == CV_64F));

    method &= ~DECOMP_NORMAL;
    CV_Assert(method == DECOMP_LU || method == DECOMP_SVD || method == DECOMP_EIG || method == DECOMP_CHOLESKY || method == DECOMP_QR);
    CV_Assert((method != DECOMP_LU && method != DECOMP_CHOLESKY) || is_normal || src.rows == src.cols);

    // single equation and small matrix
    if ((method == DECOMP_LU || method == DECOMP_CHOLESKY) && !is_normal && src.rows <= 3 && src.rows == src.cols && _src2.cols == 1) {
        _dst.create(src.cols, _src2.cols, src.type());
        Mat dst = _dst.getMat();
#define bf(y) ((float*)(bdata + y * src2step))[0]
#define bd(y) ((double*)(bdata + y * src2step))[0]
        const uchar* srcdata = src.ptr();
        const uchar* bdata = _src2.ptr();
        uchar* dstdata = dst.ptr();
        size_t srcstep = src.step;
        size_t src2step = _src2.step;
        size_t dststep = dst.step;

        if (src.rows == 2) {
            if (type == CV_32FC1) {
                double d = det2(Sf);
                if (d != 0.) {
                    double t;
                    d = 1. / d;
                    t = (float)(((double)bf(0) * Sf(1, 1) - (double)bf(1) * Sf(0, 1)) * d);
                    Df(1, 0) = (float)(((double)bf(1) * Sf(0, 0) - (double)bf(0) * Sf(1, 0)) * d);
                    Df(0, 0) = (float)t;
                } else
                    result = false;
            } else {
                double d = det2(Sd);
                if (d != 0.) {
                    double t;
                    d = 1. / d;
                    t = (bd(0) * Sd(1, 1) - bd(1) * Sd(0, 1)) * d;
                    Dd(1, 0) = (bd(1) * Sd(0, 0) - bd(0) * Sd(1, 0)) * d;
                    Dd(0, 0) = t;
                } else
                    result = false;
            }
        } else if (src.rows == 3) {
            if (type == CV_32FC1) {
                double d = det3(Sf);
                if (d != 0.) {
                    float t[3];
                    d = 1. / d;
                    t[0] = (float)(d * (bf(0) * ((double)Sf(1, 1) * Sf(2, 2) - (double)Sf(1, 2) * Sf(2, 1)) -
                                        Sf(0, 1) * ((double)bf(1) * Sf(2, 2) - (double)Sf(1, 2) * bf(2)) +
                                        Sf(0, 2) * ((double)bf(1) * Sf(2, 1) - (double)Sf(1, 1) * bf(2))));
                    t[1] = (float)(d * (Sf(0, 0) * (double)(bf(1) * Sf(2, 2) - (double)Sf(1, 2) * bf(2)) -
                                        bf(0) * ((double)Sf(1, 0) * Sf(2, 2) - (double)Sf(1, 2) * Sf(2, 0)) +
                                        Sf(0, 2) * ((double)Sf(1, 0) * bf(2) - (double)bf(1) * Sf(2, 0))));
                    t[2] = (float)(d * (Sf(0, 0) * ((double)Sf(1, 1) * bf(2) - (double)bf(1) * Sf(2, 1)) -
                                        Sf(0, 1) * ((double)Sf(1, 0) * bf(2) - (double)bf(1) * Sf(2, 0)) +
                                        bf(0) * ((double)Sf(1, 0) * Sf(2, 1) - (double)Sf(1, 1) * Sf(2, 0))));
                    Df(0, 0) = t[0];
                    Df(1, 0) = t[1];
                    Df(2, 0) = t[2];
                } else
                    result = false;
            } else {
                double d = det3(Sd);
                if (d != 0.) {
                    double t[9];
                    d = 1. / d;
                    t[0] = ((Sd(1, 1) * Sd(2, 2) - Sd(1, 2) * Sd(2, 1)) * bd(0) + (Sd(0, 2) * Sd(2, 1) - Sd(0, 1) * Sd(2, 2)) * bd(1) +
                            (Sd(0, 1) * Sd(1, 2) - Sd(0, 2) * Sd(1, 1)) * bd(2)) * d;
                    t[1] = ((Sd(1, 2) * Sd(2, 0) - Sd(1, 0) * Sd(2, 2)) * bd(0) + (Sd(0, 0) * Sd(2, 2) - Sd(0, 2) * Sd(2, 0)) * bd(1) +
                            (Sd(0, 2) * Sd(1, 0) - Sd(0, 0) * Sd(1, 2)) * bd(2)) * d;
                    t[2] = ((Sd(1, 0) * Sd(2, 1) - Sd(1, 1) * Sd(2, 0)) * bd(0) + (Sd(0, 1) * Sd(2, 0) - Sd(0, 0) * Sd(2, 1)) * bd(1) +
                            (Sd(0, 0) * Sd(1, 1) - Sd(0, 1) * Sd(1, 0)) * bd(2)) * d;
                    Dd(0, 0) = t[0];
                    Dd(1, 0) = t[1];
                    Dd(2, 0) = t[2];
                } else
                    result = false;
            }
        } else {
            CV_Assert(src.rows == 1);
            if (type == CV_32FC1) {
                double d = Sf(0, 0);
                if (d != 0.) Df(0, 0) = (float)(bf(0) / d);
                else result = false;
            } else {
                double d = Sd(0, 0);
                if (d != 0.) Dd(0, 0) = (bd(0) / d);
                else result = false;
            }
        }
#undef bf
#undef bd
        return result;
    }

    int m = src.rows, m_ = m, n = src.cols, nb = _src2.cols;
    size_t esz = CV_ELEM_SIZE(type);
    size_t vstep = alignSize(n * esz, 16);
    size_t astep = method == DECOMP_SVD && !is_normal ? alignSize(m * esz, 16) : vstep;

    Mat src2 = _src2;
    Mat srcKeep = src, src2Keep = _src2;
    _dst.create(src.cols, src2.cols, src.type());
    Mat dst = _dst.getMat();
    if (dst.data == src.data) src = src.clone();
    if (dst.data == src2.data) src2 = src2.clone();

    if (m < n) CV_Error(Error::StsBadArg, "The function can not solve under-determined linear systems");

    if (m == n)
        is_normal = false;
    else if (is_normal) {
        m_ = n;
        if (method == DECOMP_SVD) method = DECOMP_EIG;
    }

    std::vector<double> abuf((astep * (method == DECOMP_SVD || is_normal ? n : m)) / sizeof(double) + 4);
    Mat a(m_, n, type, abuf.data(), astep);

    if (is_normal)
        mulTransposed(src, a, true);
    else if (method != DECOMP_SVD)
        src.copyTo(a);
    else {
        a = Mat(n, m_, type, abuf.data(), astep);
        transpose(src, a);
    }

    if (!is_normal) {
        if (method == DECOMP_LU || method == DECOMP_CHOLESKY) src2.copyTo(dst);
    } else {
        if (method == DECOMP_LU || method == DECOMP_CHOLESKY)
            gemm(src, src2, 1, Mat(), 0, dst, GEMM_1_T);
        else {
            Mat tmp(n, nb, type);
            gemm(src, src2, 1, Mat(), 0, tmp, GEMM_1_T);
            src2 = tmp;
        }
    }

    if (method == DECOMP_LU) {
        if (type == CV_32F)
            result = LU32f(a.ptr<float>(), a.step, n, dst.ptr<float>(), dst.step, nb) != 0;
        else
            result = LU64f(a.ptr<double>(), a.step, n, dst.ptr<double>(), dst.step, nb) != 0;
    } else if (method == DECOMP_CHOLESKY) {
        if (type == CV_32F)
            result = Cholesky32f(a.ptr<float>(), a.step, n, dst.ptr<float>(), dst.step, nb);
        else
            result = Cholesky64f(a.ptr<double>(), a.step, n, dst.ptr<double>(), dst.step, nb);
    } else if (method == DECOMP_QR) {
        Mat rhsMat;
        if (is_normal || m == n) {
            src2.copyTo(dst);
            rhsMat = dst;
        } else {
            rhsMat = Mat(m, nb, type);
            src2.copyTo(rhsMat);
        }
        if (type == CV_32F)
            result = QRImpl(a.ptr<float>(), a.step, a.rows, a.cols, rhsMat.cols, rhsMat.ptr<float>(), rhsMat.step, (float*)NULL, FLT_EPSILON * 10) != 0;
        else
            result = QRImpl(a.ptr<double>(), a.step, a.rows, a.cols, rhsMat.cols, rhsMat.ptr<double>(), rhsMat.step, (double*)NULL, DBL_EPSILON * 100) != 0;
        if (rhsMat.rows != dst.rows) rhsMat.rowRange(0, dst.rows).copyTo(dst);
    } else {
        std::vector<double> vbuf((vstep * n) / sizeof(double) + 4);
        Mat v(n, n, type, vbuf.data(), vstep), w(n, 1, type), u;
        std::vector<double> buffer(nb + 2);

        if (method == DECOMP_EIG) {
            if (type == CV_32F)
                Jacobi(a.ptr<float>(), a.step, w.ptr<float>(), v.ptr<float>(), v.step, n);
            else
                Jacobi(a.ptr<double>(), a.step, w.ptr<double>(), v.ptr<double>(), v.step, n);
            u = v;
        } else {
            if (type == CV_32F)
                JacobiSVD(a.ptr<float>(), a.step, w.ptr<float>(), v.ptr<float>(), v.step, m_, n);
            else
                JacobiSVD(a.ptr<double>(), a.step, w.ptr<double>(), v.ptr<double>(), v.step, m_, n);
            u = a;
        }

        if (type == CV_32F)
            SVBkSb(m_, n, w.ptr<float>(), 0, u.ptr<float>(), u.step, true, v.ptr<float>(), v.step, true, src2.ptr<float>(), src2.step, nb,
                   dst.ptr<float>(), dst.step, buffer.data());
        else
            SVBkSb(m_, n, w.ptr<double>(), 0, u.ptr<double>(), u.step, true, v.ptr<double>(), v.step, true, src2.ptr<double>(), src2.step,
                   nb, dst.ptr<double>(), dst.step, buffer.data());
        result = true;
    }

    if (!result) dst = Scalar(0);
    return result;
}

#undef Sf
#undef Sd
#undef Df
#undef Dd
#undef det2
#undef det3

// ====================================================================================
// eigen (symmetric, Jacobi; OpenCV built without Eigen)
// ====================================================================================
bool eigen(InputArray _src, OutputArray _evals, OutputArray _evects) {
    Mat src = _src.getMat();
    int type = src.type();
    int n = src.rows;

    CV_Assert(src.rows == src.cols);
    CV_Assert(type == CV_32F || type == CV_64F);

    Mat v;
    if (_evects.needed()) {
        _evects.create(n, n, type);
        v = _evects.getMat();
    }

    Mat a(n, n, type), w(n, 1, type);
    src.copyTo(a);
    bool ok = type == CV_32F ? Jacobi(a.ptr<float>(), a.step, w.ptr<float>(), v.data ? v.ptr<float>() : nullptr, v.step, n)
                             : Jacobi(a.ptr<double>(), a.step, w.ptr<double>(), v.data ? v.ptr<double>() : nullptr, v.step, n);
    w.copyTo(_evals);
    return ok;
}

// ====================================================================================
// SVD
// ====================================================================================
void SVDecomp(InputArray src, OutputArray w, OutputArray u, OutputArray vt, int flags) { SVDcompute(src, w, u, vt, flags); }

void SVBackSubst(InputArray w, InputArray u, InputArray vt, InputArray rhs, OutputArray dst) { SVDbackSubst(w, u, vt, rhs, dst); }

}  // namespace CVLITE_NAMESPACE
