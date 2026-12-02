// cvlite DFT: dft / idft / mulSpectrums / getOptimalDFTSize / magnitude.
//
// Port of OpenCV 4.14 modules/core/src/dxt.cpp (Apache-2.0), the non-IPP code path:
// mixed-radix complex FFT (radix 4/2 with bit-reversal permutation, radix 3, radix 5 and a
// generic odd radix), real-input FFT via a half-length complex FFT ("RealDFT"), the inverse
// for CCS-packed spectra ("CCSIDFT") and the 2-D row/column driver (OcvDftImpl) including the
// CCS packing of the first/last columns.  Twiddle factors are generated exactly as OpenCV does
// (DFTTab for powers of two, sin() + complex recurrence otherwise).
//
// The SSE3 radix-2/3/4 kernels that OpenCV uses for float on x86 perform the same IEEE
// operations as the scalar kernels (verified operation by operation), so one implementation
// reproduces both.  dxt.cpp is not CPU-dispatched in OpenCV (no FMA on x86).
//
// NOTE: an OpenCV build with Intel IPP (default on x86) routes many sizes to ippsDFT/ippiDFT,
// whose results differ from OpenCV's own algorithm in the last bits.  cvlite always uses
// OpenCV's own algorithm (= what OpenCV produces with cv::ipp::setUseIPP(false), on ARM, or in
// builds without IPP).
#include "cvlite/core.hpp"
#include "cvlite/private.hpp"

#include <cstring>
#include <vector>

namespace CVLITE_NAMESPACE {

namespace dxt_detail {

template <typename T> struct Complex {
    T re, im;
    Complex() : re(0), im(0) {}
    Complex(T r, T i) : re(r), im(i) {}
};
typedef Complex<float> Complexf;
typedef Complex<double> Complexd;

static const unsigned char bitrevTab[] = {
    0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0, 0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8,
    0x68, 0xe8, 0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8, 0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4, 0x14, 0x94, 0x54, 0xd4,
    0x34, 0xb4, 0x74, 0xf4, 0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec, 0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc, 0x02, 0x82,
    0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2, 0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2, 0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea,
    0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa, 0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6, 0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6,
    0x76, 0xf6, 0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee, 0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe, 0x01, 0x81, 0x41, 0xc1,
    0x21, 0xa1, 0x61, 0xe1, 0x11, 0x91, 0x51, 0xd1, 0x31, 0xb1, 0x71, 0xf1, 0x09, 0x89, 0x49, 0xc9, 0x29, 0xa9, 0x69, 0xe9, 0x19, 0x99,
    0x59, 0xd9, 0x39, 0xb9, 0x79, 0xf9, 0x05, 0x85, 0x45, 0xc5, 0x25, 0xa5, 0x65, 0xe5, 0x15, 0x95, 0x55, 0xd5, 0x35, 0xb5, 0x75, 0xf5,
    0x0d, 0x8d, 0x4d, 0xcd, 0x2d, 0xad, 0x6d, 0xed, 0x1d, 0x9d, 0x5d, 0xdd, 0x3d, 0xbd, 0x7d, 0xfd, 0x03, 0x83, 0x43, 0xc3, 0x23, 0xa3,
    0x63, 0xe3, 0x13, 0x93, 0x53, 0xd3, 0x33, 0xb3, 0x73, 0xf3, 0x0b, 0x8b, 0x4b, 0xcb, 0x2b, 0xab, 0x6b, 0xeb, 0x1b, 0x9b, 0x5b, 0xdb,
    0x3b, 0xbb, 0x7b, 0xfb, 0x07, 0x87, 0x47, 0xc7, 0x27, 0xa7, 0x67, 0xe7, 0x17, 0x97, 0x57, 0xd7, 0x37, 0xb7, 0x77, 0xf7, 0x0f, 0x8f,
    0x4f, 0xcf, 0x2f, 0xaf, 0x6f, 0xef, 0x1f, 0x9f, 0x5f, 0xdf, 0x3f, 0xbf, 0x7f, 0xff};

static const double DFTTab[][2] = {{1.00000000000000000, 0.00000000000000000}, {-1.00000000000000000, 0.00000000000000000},
                                   {0.00000000000000000, 1.00000000000000000}, {0.70710678118654757, 0.70710678118654746},
                                   {0.92387953251128674, 0.38268343236508978}, {0.98078528040323043, 0.19509032201612825},
                                   {0.99518472667219693, 0.09801714032956060}, {0.99879545620517241, 0.04906767432741802},
                                   {0.99969881869620425, 0.02454122852291229}, {0.99992470183914450, 0.01227153828571993},
                                   {0.99998117528260111, 0.00613588464915448}, {0.99999529380957619, 0.00306795676296598},
                                   {0.99999882345170188, 0.00153398018628477}, {0.99999970586288223, 0.00076699031874270},
                                   {0.99999992646571789, 0.00038349518757140}, {0.99999998161642933, 0.00019174759731070},
                                   {0.99999999540410733, 0.00009587379909598}, {0.99999999885102686, 0.00004793689960307},
                                   {0.99999999971275666, 0.00002396844980842}, {0.99999999992818922, 0.00001198422490507},
                                   {0.99999999998204725, 0.00000599211245264}, {0.99999999999551181, 0.00000299605622633},
                                   {0.99999999999887801, 0.00000149802811317}, {0.99999999999971945, 0.00000074901405658},
                                   {0.99999999999992983, 0.00000037450702829}, {0.99999999999998246, 0.00000018725351415},
                                   {0.99999999999999567, 0.00000009362675707}, {0.99999999999999889, 0.00000004681337854},
                                   {0.99999999999999978, 0.00000002340668927}, {0.99999999999999989, 0.00000001170334463},
                                   {1.00000000000000000, 0.00000000585167232}, {1.00000000000000000, 0.00000000292583616}};

template <typename T> struct Constants {
    static constexpr T sin_120 = (T)0.86602540378443864676372317075294;
    static constexpr T fft5_2 = (T)0.559016994374947424102293417182819;
    static constexpr T fft5_3 = (T)-0.951056516295153572116439333379382;
    static constexpr T fft5_4 = (T)-1.538841768587626701285145288018455;
    static constexpr T fft5_5 = (T)0.363271264002680442947733378740309;
};

#define CVLITE_BITREV(i, shift)                                                                                       \
    ((int)((((unsigned)bitrevTab[(i)&255] << 24) + ((unsigned)bitrevTab[((i) >> 8) & 255] << 16) +                    \
            ((unsigned)bitrevTab[((i) >> 16) & 255] << 8) + ((unsigned)bitrevTab[((i) >> 24)])) >> (shift)))

static int DFTFactorize(int n, int* factors) {
    int nf = 0, f, i, j;
    if (n <= 5) {
        factors[0] = n;
        return 1;
    }
    f = (((n - 1) ^ n) + 1) >> 1;
    if (f > 1) {
        factors[nf++] = f;
        n = f == n ? 1 : n / f;
    }
    for (f = 3; n > 1;) {
        int d = n / f;
        if (d * f == n) {
            factors[nf++] = f;
            n = d;
        } else {
            f += 2;
            if (f * f > n) break;
        }
    }
    if (n > 1) factors[nf++] = n;
    f = (factors[0] & 1) == 0;
    for (i = f; i < (nf + f) / 2; i++) {
        j = factors[i];
        factors[i] = factors[nf - i - 1 + f];
        factors[nf - i - 1 + f] = j;
    }
    return nf;
}

static void DFTInit(int n0, int nf, const int* factors, int* itab, int elem_size, void* _wave, int inv_itab) {
    int digits[34], radix[34];
    int n = factors[0], m = 0;
    int* itab0 = itab;
    int i, j, k;
    Complex<double> w, w1;
    double t;

    if (n0 <= 5) {
        itab[0] = 0;
        itab[n0 - 1] = n0 - 1;
        if (n0 != 4) {
            for (i = 1; i < n0 - 1; i++) itab[i] = i;
        } else {
            itab[1] = 2;
            itab[2] = 1;
        }
        if (n0 == 5) {
            if (elem_size == sizeof(Complex<double>))
                ((Complex<double>*)_wave)[0] = Complex<double>(1., 0.);
            else
                ((Complex<float>*)_wave)[0] = Complex<float>(1.f, 0.f);
        }
        if (n0 != 4) return;
        m = 2;
    } else {
        CV_Assert(nf < 34);
        radix[nf] = 1;
        digits[nf] = 0;
        for (i = 0; i < nf; i++) {
            digits[i] = 0;
            radix[nf - i - 1] = radix[nf - i] * factors[nf - i - 1];
        }

        if (inv_itab && factors[0] != factors[nf - 1]) itab = (int*)_wave;

        if ((n & 1) == 0) {
            int a = radix[1], na2 = n * a >> 1, na4 = na2 >> 1;
            for (m = 0; (unsigned)(1 << m) < (unsigned)n; m++)
                ;
            if (n <= 2) {
                itab[0] = 0;
                itab[1] = na2;
            } else if (n <= 256) {
                int shift = 10 - m;
                for (i = 0; i <= n - 4; i += 4) {
                    j = (bitrevTab[i >> 2] >> shift) * a;
                    itab[i] = j;
                    itab[i + 1] = j + na2;
                    itab[i + 2] = j + na4;
                    itab[i + 3] = j + na2 + na4;
                }
            } else {
                int shift = 34 - m;
                for (i = 0; i < n; i += 4) {
                    int i4 = i >> 2;
                    j = CVLITE_BITREV(i4, shift) * a;
                    itab[i] = j;
                    itab[i + 1] = j + na2;
                    itab[i + 2] = j + na4;
                    itab[i + 3] = j + na2 + na4;
                }
            }

            digits[1]++;

            if (nf >= 2) {
                for (i = n, j = radix[2]; i < n0;) {
                    for (k = 0; k < n; k++) itab[i + k] = itab[k] + j;
                    if ((i += n) >= n0) break;
                    j += radix[2];
                    for (k = 1; ++digits[k] >= factors[k]; k++) {
                        digits[k] = 0;
                        j += radix[k + 2] - radix[k];
                    }
                }
            }
        } else {
            for (i = 0, j = 0;;) {
                itab[i] = j;
                if (++i >= n0) break;
                j += radix[1];
                for (k = 0; ++digits[k] >= factors[k]; k++) {
                    digits[k] = 0;
                    j += radix[k + 2] - radix[k];
                }
            }
        }

        if (itab != itab0) {
            itab0[0] = 0;
            for (i = n0 & 1; i < n0; i += 2) {
                int k0 = itab[i];
                int k1 = itab[i + 1];
                itab0[k0] = i;
                itab0[k1] = i + 1;
            }
        }
    }

    if ((n0 & (n0 - 1)) == 0) {
        w.re = w1.re = DFTTab[m][0];
        w.im = w1.im = -DFTTab[m][1];
    } else {
        t = -CV_PI * 2 / n0;
        w.im = w1.im = std::sin(t);
        w.re = w1.re = std::sqrt(1. - w1.im * w1.im);
    }
    n = (n0 + 1) / 2;

    if (elem_size == sizeof(Complex<double>)) {
        Complex<double>* wave = (Complex<double>*)_wave;
        wave[0].re = 1.;
        wave[0].im = 0.;
        if ((n0 & 1) == 0) {
            wave[n].re = -1.;
            wave[n].im = 0;
        }
        for (i = 1; i < n; i++) {
            wave[i] = w;
            wave[n0 - i].re = w.re;
            wave[n0 - i].im = -w.im;
            t = w.re * w1.re - w.im * w1.im;
            w.im = w.re * w1.im + w.im * w1.re;
            w.re = t;
        }
    } else {
        Complex<float>* wave = (Complex<float>*)_wave;
        wave[0].re = 1.f;
        wave[0].im = 0.f;
        if ((n0 & 1) == 0) {
            wave[n].re = -1.f;
            wave[n].im = 0.f;
        }
        for (i = 1; i < n; i++) {
            wave[i].re = (float)w.re;
            wave[i].im = (float)w.im;
            wave[n0 - i].re = (float)w.re;
            wave[n0 - i].im = (float)-w.im;
            t = w.re * w1.re - w.im * w1.im;
            w.im = w.re * w1.im + w.im * w1.re;
            w.re = t;
        }
    }
}

// ---------------------------------------------------------------------------------
// radix kernels
// ---------------------------------------------------------------------------------
template <typename T> static void DFT_R2(Complex<T>* dst, const int c_n, const int n, const int dw0, const Complex<T>* wave) {
    const int nx = n / 2;
    for (int i = 0; i < c_n; i += n) {
        Complex<T>* v = dst + i;
        T r0 = v[0].re + v[nx].re;
        T i0 = v[0].im + v[nx].im;
        T r1 = v[0].re - v[nx].re;
        T i1 = v[0].im - v[nx].im;
        v[0].re = r0; v[0].im = i0;
        v[nx].re = r1; v[nx].im = i1;
        for (int j = 1, dw = dw0; j < nx; j++, dw += dw0) {
            v = dst + i + j;
            r1 = v[nx].re * wave[dw].re - v[nx].im * wave[dw].im;
            i1 = v[nx].im * wave[dw].re + v[nx].re * wave[dw].im;
            r0 = v[0].re; i0 = v[0].im;
            v[0].re = r0 + r1; v[0].im = i0 + i1;
            v[nx].re = r0 - r1; v[nx].im = i0 - i1;
        }
    }
}

template <typename T> static void DFT_R3(Complex<T>* dst, const int c_n, const int n, const int dw0, const Complex<T>* wave) {
    const int nx = n / 3;
    for (int i = 0; i < c_n; i += n) {
        {
            Complex<T>* v = dst + i;
            T r1 = v[nx].re + v[nx * 2].re;
            T i1 = v[nx].im + v[nx * 2].im;
            T r0 = v[0].re;
            T i0 = v[0].im;
            T r2 = Constants<T>::sin_120 * (v[nx].im - v[nx * 2].im);
            T i2 = Constants<T>::sin_120 * (v[nx * 2].re - v[nx].re);
            v[0].re = r0 + r1; v[0].im = i0 + i1;
            r0 -= (T)0.5 * r1; i0 -= (T)0.5 * i1;
            v[nx].re = r0 + r2; v[nx].im = i0 + i2;
            v[nx * 2].re = r0 - r2; v[nx * 2].im = i0 - i2;
        }
        for (int j = 1, dw = dw0; j < nx; j++, dw += dw0) {
            Complex<T>* v = dst + i + j;
            T r0 = v[nx].re * wave[dw].re - v[nx].im * wave[dw].im;
            T i0 = v[nx].re * wave[dw].im + v[nx].im * wave[dw].re;
            T i2 = v[nx * 2].re * wave[dw * 2].re - v[nx * 2].im * wave[dw * 2].im;
            T r2 = v[nx * 2].re * wave[dw * 2].im + v[nx * 2].im * wave[dw * 2].re;
            T r1 = r0 + i2;
            T i1 = i0 + r2;
            r2 = Constants<T>::sin_120 * (i0 - r2);
            i2 = Constants<T>::sin_120 * (i2 - r0);
            r0 = v[0].re; i0 = v[0].im;
            v[0].re = r0 + r1; v[0].im = i0 + i1;
            r0 -= (T)0.5 * r1; i0 -= (T)0.5 * i1;
            v[nx].re = r0 + r2; v[nx].im = i0 + i2;
            v[nx * 2].re = r0 - r2; v[nx * 2].im = i0 - i2;
        }
    }
}

template <typename T> static void DFT_R5(Complex<T>* dst, const int c_n, const int n, const int dw0, const Complex<T>* wave) {
    const int nx = n / 5;
    for (int i = 0; i < c_n; i += n) {
        for (int j = 0, dw = 0; j < nx; j++, dw += dw0) {
            Complex<T>* v0 = dst + i + j;
            Complex<T>* v1 = v0 + nx * 2;
            Complex<T>* v2 = v1 + nx * 2;
            T r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5;

            r3 = v0[nx].re * wave[dw].re - v0[nx].im * wave[dw].im;
            i3 = v0[nx].re * wave[dw].im + v0[nx].im * wave[dw].re;
            r2 = v2[0].re * wave[dw * 4].re - v2[0].im * wave[dw * 4].im;
            i2 = v2[0].re * wave[dw * 4].im + v2[0].im * wave[dw * 4].re;

            r1 = r3 + r2; i1 = i3 + i2;
            r3 -= r2; i3 -= i2;

            r4 = v1[nx].re * wave[dw * 3].re - v1[nx].im * wave[dw * 3].im;
            i4 = v1[nx].re * wave[dw * 3].im + v1[nx].im * wave[dw * 3].re;
            r0 = v1[0].re * wave[dw * 2].re - v1[0].im * wave[dw * 2].im;
            i0 = v1[0].re * wave[dw * 2].im + v1[0].im * wave[dw * 2].re;

            r2 = r4 + r0; i2 = i4 + i0;
            r4 -= r0; i4 -= i0;

            r0 = v0[0].re; i0 = v0[0].im;
            r5 = r1 + r2; i5 = i1 + i2;

            v0[0].re = r0 + r5; v0[0].im = i0 + i5;

            r0 -= (T)0.25 * r5; i0 -= (T)0.25 * i5;
            r1 = Constants<T>::fft5_2 * (r1 - r2); i1 = Constants<T>::fft5_2 * (i1 - i2);
            r2 = -Constants<T>::fft5_3 * (i3 + i4); i2 = Constants<T>::fft5_3 * (r3 + r4);

            i3 *= -Constants<T>::fft5_5; r3 *= Constants<T>::fft5_5;
            i4 *= -Constants<T>::fft5_4; r4 *= Constants<T>::fft5_4;

            r5 = r2 + i3; i5 = i2 + r3;
            r2 -= i4; i2 -= r4;

            r3 = r0 + r1; i3 = i0 + i1;
            r0 -= r1; i0 -= i1;

            v0[nx].re = r3 + r2; v0[nx].im = i3 + i2;
            v2[0].re = r3 - r2; v2[0].im = i3 - i2;

            v1[0].re = r0 + r5; v1[0].im = i0 + i5;
            v1[nx].re = r0 - r5; v1[nx].im = i0 - i5;
        }
    }
}

struct DftOptions {
    int nf = 0;
    int* factors = nullptr;
    double scale = 0;
    int* itab = nullptr;
    void* wave = nullptr;
    int tab_size = 0;
    int n = 0;
    bool isInverse = false;
    bool noPermute = false;
    bool isComplex = false;
};

// mixed-radix complex DFT
template <typename T> static void DFT(const DftOptions& c, const Complex<T>* src, Complex<T>* dst) {
    const Complex<T>* wave = (Complex<T>*)c.wave;
    const int* itab = c.itab;
    int n = c.n;
    int f_idx, nx;
    int inv = c.isInverse;
    int dw0 = c.tab_size, dw;
    int i, j, k;
    Complex<T> t;
    T scale = (T)c.scale;

    int tab_step = c.tab_size == n ? 1 : c.tab_size == n * 2 ? 2 : c.tab_size / n;

    // 0. shuffle data
    if (dst != src) {
        CV_Assert(!c.noPermute);
        if (!inv) {
            for (i = 0; i <= n - 2; i += 2, itab += 2 * tab_step) {
                int k0 = itab[0], k1 = itab[tab_step];
                dst[i] = src[k0];
                dst[i + 1] = src[k1];
            }
            if (i < n) dst[n - 1] = src[n - 1];
        } else {
            for (i = 0; i <= n - 2; i += 2, itab += 2 * tab_step) {
                int k0 = itab[0], k1 = itab[tab_step];
                t.re = src[k0].re; t.im = -src[k0].im;
                dst[i] = t;
                t.re = src[k1].re; t.im = -src[k1].im;
                dst[i + 1] = t;
            }
            if (i < n) {
                t.re = src[n - 1].re; t.im = -src[n - 1].im;
                dst[i] = t;
            }
        }
    } else {
        if (!c.noPermute) {
            CV_Assert(c.factors[0] == c.factors[c.nf - 1]);
            if (c.nf == 1) {
                if ((n & 3) == 0) {
                    int n2 = n / 2;
                    Complex<T>* dsth = dst + n2;
                    for (i = 0; i < n2; i += 2, itab += tab_step * 2) {
                        j = itab[0];
                        std::swap(dst[i + 1], dsth[j]);
                        if (j > i) {
                            std::swap(dst[i], dst[j]);
                            std::swap(dsth[i + 1], dsth[j + 1]);
                        }
                    }
                }
            } else {
                for (i = 0; i < n; i++, itab += tab_step) {
                    j = itab[0];
                    if (j > i) std::swap(dst[i], dst[j]);
                }
            }
        }
        if (inv) {
            for (i = 0; i <= n - 2; i += 2) {
                T t0 = -dst[i].im;
                T t1 = -dst[i + 1].im;
                dst[i].im = t0;
                dst[i + 1].im = t1;
            }
            if (i < n) dst[n - 1].im = -dst[n - 1].im;
        }
    }

    n = 1;
    // 1. power-2 transforms
    if ((c.factors[0] & 1) == 0) {
        // radix-4 transform (OpenCV's SSE3 DFT_VecR4<float> computes the same values)
        for (; n * 4 <= c.factors[0];) {
            nx = n;
            n *= 4;
            dw0 /= 4;
            for (i = 0; i < c.n; i += n) {
                Complex<T>*v0, *v1;
                T r0, i0, r1, i1, r2, i2, r3, i3, r4, i4;
                v0 = dst + i;
                v1 = v0 + nx * 2;

                r0 = v1[0].re; i0 = v1[0].im;
                r4 = v1[nx].re; i4 = v1[nx].im;
                r1 = r0 + r4; i1 = i0 + i4;
                r3 = i0 - i4; i3 = r4 - r0;
                r2 = v0[0].re; i2 = v0[0].im;
                r4 = v0[nx].re; i4 = v0[nx].im;
                r0 = r2 + r4; i0 = i2 + i4;
                r2 -= r4; i2 -= i4;

                v0[0].re = r0 + r1; v0[0].im = i0 + i1;
                v1[0].re = r0 - r1; v1[0].im = i0 - i1;
                v0[nx].re = r2 + r3; v0[nx].im = i2 + i3;
                v1[nx].re = r2 - r3; v1[nx].im = i2 - i3;

                for (j = 1, dw = dw0; j < nx; j++, dw += dw0) {
                    v0 = dst + i + j;
                    v1 = v0 + nx * 2;
                    r2 = v0[nx].re * wave[dw * 2].re - v0[nx].im * wave[dw * 2].im;
                    i2 = v0[nx].re * wave[dw * 2].im + v0[nx].im * wave[dw * 2].re;
                    r0 = v1[0].re * wave[dw].im + v1[0].im * wave[dw].re;
                    i0 = v1[0].re * wave[dw].re - v1[0].im * wave[dw].im;
                    r3 = v1[nx].re * wave[dw * 3].im + v1[nx].im * wave[dw * 3].re;
                    i3 = v1[nx].re * wave[dw * 3].re - v1[nx].im * wave[dw * 3].im;

                    r1 = i0 + i3; i1 = r0 + r3;
                    r3 = r0 - r3; i3 = i3 - i0;
                    r4 = v0[0].re; i4 = v0[0].im;

                    r0 = r4 + r2; i0 = i4 + i2;
                    r2 = r4 - r2; i2 = i4 - i2;

                    v0[0].re = r0 + r1; v0[0].im = i0 + i1;
                    v1[0].re = r0 - r1; v1[0].im = i0 - i1;
                    v0[nx].re = r2 + r3; v0[nx].im = i2 + i3;
                    v1[nx].re = r2 - r3; v1[nx].im = i2 - i3;
                }
            }
        }
        for (; n < c.factors[0];) {
            // remaining radix-2 transform
            n *= 2;
            dw0 /= 2;
            DFT_R2<T>(dst, c.n, n, dw0, wave);
        }
    }

    // 2. all the other transforms
    for (f_idx = (c.factors[0] & 1) ? 0 : 1; f_idx < c.nf; f_idx++) {
        int factor = c.factors[f_idx];
        nx = n;
        n *= factor;
        dw0 /= factor;

        if (factor == 3) {
            DFT_R3<T>(dst, c.n, n, dw0, wave);
        } else if (factor == 5) {
            DFT_R5<T>(dst, c.n, n, dw0, wave);
        } else {
            // radix-"factor" - an odd number
            int p, q, factor2 = (factor - 1) / 2;
            int d, dd, dw_f = c.tab_size / factor;
            std::vector<Complex<T>> buf(factor2 * 2);
            Complex<T>* a = buf.data();
            Complex<T>* b = a + factor2;

            for (i = 0; i < c.n; i += n) {
                for (j = 0, dw = 0; j < nx; j++, dw += dw0) {
                    Complex<T>* v = dst + i + j;
                    Complex<T> v_0 = v[0];
                    Complex<T> vn_0 = v_0;

                    if (j == 0) {
                        for (p = 1, k = nx; p <= factor2; p++, k += nx) {
                            T r0 = v[k].re + v[n - k].re;
                            T i0 = v[k].im - v[n - k].im;
                            T r1 = v[k].re - v[n - k].re;
                            T i1 = v[k].im + v[n - k].im;
                            vn_0.re += r0; vn_0.im += i1;
                            a[p - 1].re = r0; a[p - 1].im = i0;
                            b[p - 1].re = r1; b[p - 1].im = i1;
                        }
                    } else {
                        const Complex<T>* wave_ = wave + dw * factor;
                        d = dw;
                        for (p = 1, k = nx; p <= factor2; p++, k += nx, d += dw) {
                            T r2 = v[k].re * wave[d].re - v[k].im * wave[d].im;
                            T i2 = v[k].re * wave[d].im + v[k].im * wave[d].re;
                            T r1 = v[n - k].re * wave_[-d].re - v[n - k].im * wave_[-d].im;
                            T i1 = v[n - k].re * wave_[-d].im + v[n - k].im * wave_[-d].re;
                            T r0 = r2 + r1;
                            T i0 = i2 - i1;
                            r1 = r2 - r1;
                            i1 = i2 + i1;
                            vn_0.re += r0; vn_0.im += i1;
                            a[p - 1].re = r0; a[p - 1].im = i0;
                            b[p - 1].re = r1; b[p - 1].im = i1;
                        }
                    }

                    v[0] = vn_0;

                    for (p = 1, k = nx; p <= factor2; p++, k += nx) {
                        Complex<T> s0 = v_0, s1 = v_0;
                        d = dd = dw_f * p;
                        for (q = 0; q < factor2; q++) {
                            T r0 = wave[d].re * a[q].re;
                            T i0 = wave[d].im * a[q].im;
                            T r1 = wave[d].re * b[q].im;
                            T i1 = wave[d].im * b[q].re;
                            s1.re += r0 + i0; s0.re += r0 - i0;
                            s1.im += r1 - i1; s0.im += r1 + i1;
                            d += dd;
                            d -= -(d >= c.tab_size) & c.tab_size;
                        }
                        v[k] = s0;
                        v[n - k] = s1;
                    }
                }
            }
        }
    }

    if (scale != 1) {
        T re_scale = scale, im_scale = scale;
        if (inv) im_scale = -im_scale;
        for (i = 0; i < c.n; i++) {
            T t0 = dst[i].re * re_scale;
            T t1 = dst[i].im * im_scale;
            dst[i].re = t0;
            dst[i].im = t1;
        }
    } else if (inv) {
        for (i = 0; i <= c.n - 2; i += 2) {
            T t0 = -dst[i].im;
            T t1 = -dst[i + 1].im;
            dst[i].im = t0;
            dst[i + 1].im = t1;
        }
        if (i < c.n) dst[c.n - 1].im = -dst[c.n - 1].im;
    }
}

/* FFT of real vector; output: re(0), re(1), im(1), ... (CCS) or complex (isComplex) */
template <typename T> static void RealDFT(const DftOptions& c, const T* src, T* dst) {
    int n = c.n;
    int complex_output = c.isComplex;
    T scale = (T)c.scale;
    int j;
    dst += complex_output;

    CV_Assert(c.tab_size == n);

    if (n == 1) {
        dst[0] = src[0] * scale;
    } else if (n == 2) {
        T t = (src[0] + src[1]) * scale;
        dst[1] = (src[0] - src[1]) * scale;
        dst[0] = t;
    } else if (n & 1) {
        dst -= complex_output;
        Complex<T>* _dst = (Complex<T>*)dst;
        _dst[0].re = src[0] * scale;
        _dst[0].im = 0;
        for (j = 1; j < n; j += 2) {
            T t0 = src[c.itab[j]] * scale;
            T t1 = src[c.itab[j + 1]] * scale;
            _dst[j].re = t0;
            _dst[j].im = 0;
            _dst[j + 1].re = t1;
            _dst[j + 1].im = 0;
        }
        DftOptions sub_c = c;
        sub_c.isComplex = false;
        sub_c.isInverse = false;
        sub_c.noPermute = true;
        sub_c.scale = 1.;
        DFT(sub_c, _dst, _dst);
        if (!complex_output) dst[1] = dst[0];
    } else {
        T t0, t;
        T h1_re, h1_im, h2_re, h2_im;
        T scale2 = scale * (T)0.5;
        int n2 = n >> 1;

        c.factors[0] >>= 1;

        DftOptions sub_c = c;
        sub_c.factors += (c.factors[0] == 1);
        sub_c.nf -= (c.factors[0] == 1);
        sub_c.isComplex = false;
        sub_c.isInverse = false;
        sub_c.noPermute = false;
        sub_c.scale = 1.;
        sub_c.n = n2;

        DFT(sub_c, (const Complex<T>*)src, (Complex<T>*)dst);

        c.factors[0] <<= 1;

        t = dst[0] - dst[1];
        dst[0] = (dst[0] + dst[1]) * scale;
        dst[1] = t * scale;

        t0 = dst[n2];
        t = dst[n - 1];
        dst[n - 1] = dst[1];

        const Complex<T>* wave = (const Complex<T>*)c.wave;

        for (j = 2, wave++; j < n2; j += 2, wave++) {
            /* calc odd */
            h2_re = scale2 * (dst[j + 1] + t);
            h2_im = scale2 * (dst[n - j] - dst[j]);
            /* calc even */
            h1_re = scale2 * (dst[j] + dst[n - j]);
            h1_im = scale2 * (dst[j + 1] - t);
            /* rotate */
            t = h2_re * wave->re - h2_im * wave->im;
            h2_im = h2_re * wave->im + h2_im * wave->re;
            h2_re = t;
            t = dst[n - j - 1];

            dst[j - 1] = h1_re + h2_re;
            dst[n - j - 1] = h1_re - h2_re;
            dst[j] = h1_im + h2_im;
            dst[n - j] = h2_im - h1_im;
        }

        if (j <= n2) {
            dst[n2 - 1] = t0 * scale;
            dst[n2] = -t * scale;
        }
    }

    if (complex_output && ((n & 1) == 0 || n == 1)) {
        dst[-1] = dst[0];
        dst[0] = 0;
        if (n > 1) dst[n] = 0;
    }
}

/* Inverse FFT of a complex conjugate-symmetric (CCS packed) vector */
template <typename T> static void CCSIDFT(const DftOptions& c, const T* src, T* dst) {
    int n = c.n;
    int complex_input = c.isComplex;
    int j, k;
    T scale = (T)c.scale;
    T save_s1 = 0.;
    T t0, t1, t2, t3, t;

    CV_Assert(c.tab_size == n);

    if (complex_input) {
        CV_Assert(src != dst);
        save_s1 = src[1];
        ((T*)src)[1] = src[0];
        src++;
    }
    if (n == 1) {
        dst[0] = (T)(src[0] * scale);
    } else if (n == 2) {
        t = (src[0] + src[1]) * scale;
        dst[1] = (src[0] - src[1]) * scale;
        dst[0] = t;
    } else if (n & 1) {
        Complex<T>* _src = (Complex<T>*)(src - 1);
        Complex<T>* _dst = (Complex<T>*)dst;

        _dst[0].re = src[0];
        _dst[0].im = 0;

        int n2 = (n + 1) >> 1;
        for (j = 1; j < n2; j++) {
            int k0 = c.itab[j], k1 = c.itab[n - j];
            t0 = _src[j].re;
            t1 = _src[j].im;
            _dst[k0].re = t0;
            _dst[k0].im = -t1;
            _dst[k1].re = t0;
            _dst[k1].im = t1;
        }

        DftOptions sub_c = c;
        sub_c.isComplex = false;
        sub_c.isInverse = false;
        sub_c.noPermute = true;
        sub_c.scale = 1.;
        sub_c.n = n;

        DFT(sub_c, _dst, _dst);
        dst[0] *= scale;
        for (j = 1; j < n; j += 2) {
            t0 = dst[j * 2] * scale;
            t1 = dst[j * 2 + 2] * scale;
            dst[j] = t0;
            dst[j + 1] = t1;
        }
    } else {
        int inplace = src == dst;
        const Complex<T>* w = (const Complex<T>*)c.wave;

        t = src[1];
        t0 = (src[0] + src[n - 1]);
        t1 = (src[n - 1] - src[0]);
        dst[0] = t0;
        dst[1] = t1;

        int n2 = (n + 1) >> 1;

        for (j = 2, w++; j < n2; j += 2, w++) {
            T h1_re, h1_im, h2_re, h2_im;
            h1_re = (t + src[n - j - 1]);
            h1_im = (src[j] - src[n - j]);
            h2_re = (t - src[n - j - 1]);
            h2_im = (src[j] + src[n - j]);

            t = h2_re * w->re + h2_im * w->im;
            h2_im = h2_im * w->re - h2_re * w->im;
            h2_re = t;

            t = src[j + 1];
            t0 = h1_re - h2_im;
            t1 = -h1_im - h2_re;
            t2 = h1_re + h2_im;
            t3 = h1_im - h2_re;

            if (inplace) {
                dst[j] = t0;
                dst[j + 1] = t1;
                dst[n - j] = t2;
                dst[n - j + 1] = t3;
            } else {
                int j2 = j >> 1;
                k = c.itab[j2];
                dst[k] = t0;
                dst[k + 1] = t1;
                k = c.itab[n2 - j2];
                dst[k] = t2;
                dst[k + 1] = t3;
            }
        }

        if (j <= n2) {
            t0 = t * 2;
            t1 = src[n2] * 2;
            if (inplace) {
                dst[n2] = t0;
                dst[n2 + 1] = t1;
            } else {
                k = c.itab[n2];
                dst[k * 2] = t0;
                dst[k * 2 + 1] = t1;
            }
        }

        c.factors[0] >>= 1;

        DftOptions sub_c = c;
        sub_c.factors += (c.factors[0] == 1);
        sub_c.nf -= (c.factors[0] == 1);
        sub_c.isComplex = false;
        sub_c.isInverse = false;
        sub_c.noPermute = !inplace;
        sub_c.scale = 1.;
        sub_c.n = n2;

        DFT(sub_c, (Complex<T>*)dst, (Complex<T>*)dst);

        c.factors[0] <<= 1;

        for (j = 0; j < n; j += 2) {
            t0 = dst[j] * scale;
            t1 = dst[j + 1] * (-scale);
            dst[j] = t0;
            dst[j + 1] = t1;
        }
    }
    if (complex_input) ((T*)src)[0] = (T)save_s1;
}

// ---------------------------------------------------------------------------------
// column helpers
// ---------------------------------------------------------------------------------
// Element copies of 4/8/16/32 bytes done with 32-bit words like OpenCV (no per-element memcpy call)
template <int W> static inline void copyWords(uchar* d, const uchar* s) {
    uint32_t tmp[W];
    std::memcpy(tmp, s, sizeof(tmp));
    std::memcpy(d, tmp, sizeof(tmp));
}
template <int W>
static void CopyColumnT(const uchar* _src, size_t src_step, uchar* _dst, size_t dst_step, int len) {
    for (int i = 0; i < len; i++, _src += src_step, _dst += dst_step) copyWords<W>(_dst, _src);
}
static void CopyColumn(const uchar* _src, size_t src_step, uchar* _dst, size_t dst_step, int len, size_t elem_size) {
    switch (elem_size) {
    case 4: CopyColumnT<1>(_src, src_step, _dst, dst_step, len); break;
    case 8: CopyColumnT<2>(_src, src_step, _dst, dst_step, len); break;
    case 16: CopyColumnT<4>(_src, src_step, _dst, dst_step, len); break;
    default:
        for (int i = 0; i < len; i++, _src += src_step, _dst += dst_step) std::memcpy(_dst, _src, elem_size);
    }
}
template <int W>
static void CopyFrom2ColumnsT(const uchar* _src, size_t src_step, uchar* _dst0, uchar* _dst1, int len) {
    const size_t es = W * 4;
    for (int i = 0; i < len; i++, _src += src_step) {
        copyWords<W>(_dst0 + i * es, _src);
        copyWords<W>(_dst1 + i * es, _src + es);
    }
}
static void CopyFrom2Columns(const uchar* _src, size_t src_step, uchar* _dst0, uchar* _dst1, int len, size_t elem_size) {
    switch (elem_size) {
    case 4: CopyFrom2ColumnsT<1>(_src, src_step, _dst0, _dst1, len); break;
    case 8: CopyFrom2ColumnsT<2>(_src, src_step, _dst0, _dst1, len); break;
    default: CopyFrom2ColumnsT<4>(_src, src_step, _dst0, _dst1, len); break;
    }
}
template <int W>
static void CopyTo2ColumnsT(const uchar* _src0, const uchar* _src1, uchar* _dst, size_t dst_step, int len) {
    const size_t es = W * 4;
    for (int i = 0; i < len; i++, _dst += dst_step) {
        copyWords<W>(_dst, _src0 + i * es);
        copyWords<W>(_dst + es, _src1 + i * es);
    }
}
static void CopyTo2Columns(const uchar* _src0, const uchar* _src1, uchar* _dst, size_t dst_step, int len, size_t elem_size) {
    switch (elem_size) {
    case 4: CopyTo2ColumnsT<1>(_src0, _src1, _dst, dst_step, len); break;
    case 8: CopyTo2ColumnsT<2>(_src0, _src1, _dst, dst_step, len); break;
    default: CopyTo2ColumnsT<4>(_src0, _src1, _dst, dst_step, len); break;
    }
}
template <typename T> static void ExpandCCST(T* p, int n) {
    int i;
    for (i = 1; i < (n + 1) / 2; i++) {
        p[(n - i) * 2] = p[i * 2 - 1];
        p[(n - i) * 2 + 1] = -p[i * 2];
    }
    if ((n & 1) == 0) {
        p[n] = p[n - 1];
        p[n + 1] = 0.f;
        n--;
    }
    for (i = n - 1; i > 0; i--) p[i + 1] = p[i];
    p[1] = 0.f;
}
static void ExpandCCS(uchar* _ptr, int n, int elem_size) {
    if (elem_size == (int)sizeof(float)) ExpandCCST((float*)_ptr, n);
    else ExpandCCST((double*)_ptr, n);
}

template <typename T> static void complementComplex(T* ptr, size_t step, int n, int len, int dft_dims) {
    T* p0 = (T*)ptr;
    size_t dstep = step / sizeof(p0[0]);
    for (int i = 0; i < len; i++) {
        T* p = p0 + dstep * i;
        T* q = dft_dims == 1 || i == 0 || i * 2 == len ? p : p0 + dstep * (len - i);
        for (int j = 1; j < (n + 1) / 2; j++) {
            p[(n - j) * 2] = q[j * 2];
            p[(n - j) * 2 + 1] = -q[j * 2 + 1];
        }
    }
}
static void complementComplexOutput(int depth, uchar* ptr, size_t step, int count, int len, int dft_dims) {
    if (depth == CV_32F) complementComplex((float*)ptr, step, count, len, dft_dims);
    else complementComplex((double*)ptr, step, count, len, dft_dims);
}

// ---------------------------------------------------------------------------------
// 1-D context (OcvDftBasicImpl)
// ---------------------------------------------------------------------------------
enum { HAL_DFT_INVERSE = 1, HAL_DFT_SCALE = 2, HAL_DFT_ROWS = 4, HAL_DFT_COMPLEX_OUTPUT = 16, HAL_DFT_REAL_OUTPUT = 32,
       HAL_DFT_TWO_STAGE = 64, HAL_DFT_STAGE_COLS = 128, HAL_DFT_IS_CONTINUOUS = 512, HAL_DFT_IS_INPLACE = 1024 };

struct Dft1D {
    DftOptions opt;
    int factors[34];
    std::vector<double> wave_buf;
    std::vector<int> itab_buf;
    int depth = CV_32F;
    int kind = 0;  // 0 complex, 1 real forward, 2 CCS inverse

    void init(int len, int count, int _depth, int flags, bool* needBuffer) {
        (void)count;
        opt.factors = factors;
        depth = _depth;
        int stage = (flags & HAL_DFT_STAGE_COLS) != 0 ? 1 : 0;
        int complex_elem_size = depth == CV_32F ? (int)sizeof(Complex<float>) : (int)sizeof(Complex<double>);
        opt.isInverse = (flags & HAL_DFT_INVERSE) != 0;
        bool real_transform = (flags & HAL_DFT_REAL_OUTPUT) != 0;
        opt.isComplex = (stage == 0) && (flags & HAL_DFT_COMPLEX_OUTPUT) != 0;
        bool needAnotherStage = (flags & HAL_DFT_TWO_STAGE) != 0;

        opt.scale = 1;
        opt.tab_size = len;
        opt.n = len;

        opt.nf = DFTFactorize(opt.n, opt.factors);
        bool inplace_transform = opt.factors[0] == opt.factors[opt.nf - 1];
        wave_buf.assign(((size_t)opt.n * complex_elem_size) / sizeof(double) + 2, 0.0);
        opt.wave = wave_buf.data();
        itab_buf.assign(opt.n + 1, 0);
        opt.itab = itab_buf.data();
        DFTInit(opt.n, opt.nf, opt.factors, opt.itab, complex_elem_size, opt.wave, stage == 0 && opt.isInverse && real_transform);
        if (needBuffer) {
            if ((stage == 0 && ((*needBuffer && !inplace_transform) || (real_transform && (len & 1)))) || (stage == 1 && !inplace_transform))
                *needBuffer = true;
        }

        kind = 0;
        if (stage == 0 && real_transform) kind = opt.isInverse ? 2 : 1;

        if (!needAnotherStage && (flags & HAL_DFT_SCALE) != 0) {
            int rowCount = count;
            if (stage == 0 && (flags & HAL_DFT_ROWS) != 0) rowCount = 1;
            opt.scale = 1. / (len * rowCount);
        }
    }

    void apply(const uchar* src, uchar* dst) {
        if (depth == CV_32F) {
            if (kind == 0) DFT(opt, (const Complexf*)src, (Complexf*)dst);
            else if (kind == 1) RealDFT(opt, (const float*)src, (float*)dst);
            else CCSIDFT(opt, (const float*)src, (float*)dst);
        } else {
            if (kind == 0) DFT(opt, (const Complexd*)src, (Complexd*)dst);
            else if (kind == 1) RealDFT(opt, (const double*)src, (double*)dst);
            else CCSIDFT(opt, (const double*)src, (double*)dst);
        }
    }
};

// ---------------------------------------------------------------------------------
// 2-D driver (OcvDftImpl)
// ---------------------------------------------------------------------------------
enum DftMode { InvalidDft = 0, FwdRealToCCS, FwdRealToComplex, FwdComplexToComplex, InvCCSToReal, InvComplexToReal, InvComplexToComplex };
enum DftDims { InvalidDim = 0, OneDim, OneDimColWise, TwoDims };

static DftMode determineMode(bool inv, int cn1, int cn2) {
    if (!inv) {
        if (cn1 == 1 && cn2 == 1) return FwdRealToCCS;
        if (cn1 == 1 && cn2 == 2) return FwdRealToComplex;
        if (cn1 == 2 && cn2 == 2) return FwdComplexToComplex;
    } else {
        if (cn1 == 1 && cn2 == 1) return InvCCSToReal;
        if (cn1 == 2 && cn2 == 1) return InvComplexToReal;
        if (cn1 == 2 && cn2 == 2) return InvComplexToComplex;
    }
    return InvalidDft;
}

static DftDims determineDims(int rows, int cols, bool isRowWise, bool isContinuous) {
    if (isRowWise) return OneDim;
    if (cols == 1 && rows > 1) return isContinuous ? OneDim : OneDimColWise;
    if (rows == 1) return OneDim;
    if (cols > 1 && rows > 1) return TwoDims;
    return InvalidDim;
}

struct Dft2D {
    Dft1D contextA, contextB;
    bool needBufferA = false, needBufferB = false, inv = false;
    int width = 0, height = 0;
    DftMode mode = InvalidDft;
    int elem_size = 0, complex_elem_size = 0, depth = 0;
    bool real_transform = false;
    int nonzero_rows = 0;
    bool isRowTransform = false, isScaled = false;
    std::vector<int> stages;
    int src_channels = 0, dst_channels = 0;
    std::vector<double> tmp_bufA, tmp_bufB, buf0, buf1;

    static uchar* bytes(std::vector<double>& v) { return (uchar*)v.data(); }

    void init(int _width, int _height, int _depth, int _src_channels, int _dst_channels, int flags, int _nonzero_rows) {
        bool isComplex = _src_channels != _dst_channels;
        nonzero_rows = _nonzero_rows;
        width = _width;
        height = _height;
        depth = _depth;
        src_channels = _src_channels;
        dst_channels = _dst_channels;
        bool isInverse = (flags & HAL_DFT_INVERSE) != 0;
        bool isInplace = (flags & HAL_DFT_IS_INPLACE) != 0;
        bool isContinuous = (flags & HAL_DFT_IS_CONTINUOUS) != 0;
        mode = determineMode(isInverse, _src_channels, _dst_channels);
        inv = isInverse;
        isRowTransform = (flags & HAL_DFT_ROWS) != 0;
        isScaled = (flags & HAL_DFT_SCALE) != 0;
        needBufferA = false;
        needBufferB = false;
        real_transform = (mode != FwdComplexToComplex && mode != InvComplexToComplex);

        elem_size = (depth == CV_32F) ? sizeof(float) : sizeof(double);
        complex_elem_size = elem_size * 2;
        if (!real_transform) elem_size = complex_elem_size;

        DftDims dims = determineDims(height, width, isRowTransform, isContinuous);
        if (dims == TwoDims) {
            stages.resize(2);
            if (mode == InvCCSToReal || mode == InvComplexToReal) {
                stages[0] = 1;
                stages[1] = 0;
            } else {
                stages[0] = 0;
                stages[1] = 1;
            }
        } else {
            stages.resize(1);
            stages[0] = dims == OneDimColWise ? 1 : 0;
        }

        for (size_t stageIndex = 0; stageIndex < stages.size(); ++stageIndex) {
            if (stageIndex == 1) {
                isInplace = true;
                isComplex = false;
            }
            int stage = stages[stageIndex];
            bool isLastStage = (stageIndex + 1 == stages.size());
            int len, count;
            int f = 0;
            if (inv) f |= HAL_DFT_INVERSE;
            if (isScaled) f |= HAL_DFT_SCALE;
            if (isRowTransform) f |= HAL_DFT_ROWS;
            if (isComplex) f |= HAL_DFT_COMPLEX_OUTPUT;
            if (real_transform) f |= HAL_DFT_REAL_OUTPUT;
            if (!isLastStage) f |= HAL_DFT_TWO_STAGE;

            size_t cbuf = 0;
            if (stage == 0) {
                if (width == 1 && !isRowTransform) {
                    len = height;
                    count = width;
                } else {
                    len = width;
                    count = height;
                }
                needBufferA = isInplace;
                contextA.init(len, count, depth, f, &needBufferA);
                cbuf = ((size_t)len * complex_elem_size) / sizeof(double) + 2;
                if (needBufferA) tmp_bufA.assign(cbuf, 0.0);
            } else {
                len = height;
                count = width;
                f |= HAL_DFT_STAGE_COLS;
                needBufferB = isInplace;
                contextB.init(len, count, depth, f, &needBufferB);
                cbuf = ((size_t)len * complex_elem_size) / sizeof(double) + 2;
                if (needBufferB) tmp_bufB.assign(cbuf, 0.0);
                buf0.assign(cbuf, 0.0);
                buf1.assign(cbuf, 0.0);
            }
        }
    }

    void apply(const uchar* src, size_t src_step, uchar* dst, size_t dst_step) {
        for (size_t stageIndex = 0; stageIndex < stages.size(); ++stageIndex) {
            int stage_src_channels = src_channels;
            int stage_dst_channels = dst_channels;
            if (stageIndex == 1) {
                src = dst;
                src_step = dst_step;
                stage_src_channels = stage_dst_channels;
            }
            int stage = stages[stageIndex];
            bool isLastStage = (stageIndex + 1 == stages.size());
            bool isComplex = stage_src_channels != stage_dst_channels;
            if (stage == 0)
                rowDft(src, src_step, dst, dst_step, isComplex, isLastStage);
            else
                colDft(src, src_step, dst, dst_step, stage_src_channels, stage_dst_channels, isLastStage);
        }
    }

    void rowDft(const uchar* src_data, size_t src_step, uchar* dst_data, size_t dst_step, bool isComplex, bool isLastStage) {
        int len, count;
        if (width == 1 && !isRowTransform) {
            len = height;
            count = width;
        } else {
            len = width;
            count = height;
        }
        int dptr_offset = 0;
        int dst_full_len = len * elem_size;

        if (needBufferA) {
            if (mode == FwdRealToCCS && (len & 1) && len > 1) dptr_offset = elem_size;
        }
        if (!inv && isComplex) dst_full_len += (len & 1) ? elem_size : complex_elem_size;

        int nz = nonzero_rows;
        if (nz <= 0 || nz > count) nz = count;

        int i;
        for (i = 0; i < nz; i++) {
            const uchar* sptr = src_data + src_step * i;
            uchar* dptr0 = dst_data + dst_step * i;
            uchar* dptr = dptr0;
            if (needBufferA) dptr = bytes(tmp_bufA);
            contextA.apply(sptr, dptr);
            if (needBufferA) std::memcpy(dptr0, dptr + dptr_offset, dst_full_len);
        }
        for (; i < count; i++) {
            uchar* dptr0 = dst_data + dst_step * i;
            std::memset(dptr0, 0, dst_full_len);
        }
        if (isLastStage && mode == FwdRealToComplex) complementComplexOutput(depth, dst_data, dst_step, len, nz, 1);
    }

    void colDft(const uchar* src_data, size_t src_step, uchar* dst_data, size_t dst_step, int stage_src_channels, int stage_dst_channels,
                bool isLastStage) {
        int len = height;
        int count = width;
        int a = 0, b = count;
        uchar *dbuf0, *dbuf1;
        const uchar* sptr0 = src_data;
        uchar* dptr0 = dst_data;

        dbuf0 = bytes(buf0), dbuf1 = bytes(buf1);
        if (needBufferB) {
            dbuf1 = bytes(tmp_bufB);
            dbuf0 = bytes(buf1);
        }

        if (real_transform) {
            int even;
            a = 1;
            even = (count & 1) == 0;
            b = (count + 1) / 2;
            if (!inv) {
                std::memset(bytes(buf0), 0, len * complex_elem_size);
                CopyColumn(sptr0, src_step, bytes(buf0), complex_elem_size, len, elem_size);
                sptr0 += stage_dst_channels * elem_size;
                if (even) {
                    std::memset(bytes(buf1), 0, len * complex_elem_size);
                    CopyColumn(sptr0 + (count - 2) * elem_size, src_step, bytes(buf1), complex_elem_size, len, elem_size);
                }
            } else if (stage_src_channels == 1) {
                CopyColumn(sptr0, src_step, bytes(buf0), elem_size, len, elem_size);
                ExpandCCS(bytes(buf0), len, elem_size);
                if (even) {
                    CopyColumn(sptr0 + (count - 1) * elem_size, src_step, bytes(buf1), elem_size, len, elem_size);
                    ExpandCCS(bytes(buf1), len, elem_size);
                }
                sptr0 += elem_size;
            } else {
                CopyColumn(sptr0, src_step, bytes(buf0), complex_elem_size, len, complex_elem_size);
                if (even) CopyColumn(sptr0 + b * complex_elem_size, src_step, bytes(buf1), complex_elem_size, len, complex_elem_size);
                sptr0 += complex_elem_size;
            }

            if (even) contextB.apply(bytes(buf1), dbuf1);
            contextB.apply(bytes(buf0), dbuf0);

            if (stage_dst_channels == 1) {
                if (!inv) {
                    // copy the half of output vector to the first/last column (defragment first)
                    std::memcpy(dbuf0 + elem_size, dbuf0, elem_size);
                    CopyColumn(dbuf0 + elem_size, elem_size, dptr0, dst_step, len, elem_size);
                    if (even) {
                        std::memcpy(dbuf1 + elem_size, dbuf1, elem_size);
                        CopyColumn(dbuf1 + elem_size, elem_size, dptr0 + (count - 1) * elem_size, dst_step, len, elem_size);
                    }
                    dptr0 += elem_size;
                } else {
                    // copy the real part of the complex vector to the first/last column
                    CopyColumn(dbuf0, complex_elem_size, dptr0, dst_step, len, elem_size);
                    if (even) CopyColumn(dbuf1, complex_elem_size, dptr0 + (count - 1) * elem_size, dst_step, len, elem_size);
                    dptr0 += elem_size;
                }
            } else {
                CV_Assert(!inv);
                CopyColumn(dbuf0, complex_elem_size, dptr0, dst_step, len, complex_elem_size);
                if (even) CopyColumn(dbuf1, complex_elem_size, dptr0 + b * complex_elem_size, dst_step, len, complex_elem_size);
                dptr0 += complex_elem_size;
            }
        }

        for (int i = a; i < b; i += 2) {
            if (i + 1 < b) {
                CopyFrom2Columns(sptr0, src_step, bytes(buf0), bytes(buf1), len, complex_elem_size);
                contextB.apply(bytes(buf1), dbuf1);
            } else
                CopyColumn(sptr0, src_step, bytes(buf0), complex_elem_size, len, complex_elem_size);

            contextB.apply(bytes(buf0), dbuf0);

            if (i + 1 < b)
                CopyTo2Columns(dbuf0, dbuf1, dptr0, dst_step, len, complex_elem_size);
            else
                CopyColumn(dbuf0, complex_elem_size, dptr0, dst_step, len, complex_elem_size);
            sptr0 += 2 * complex_elem_size;
            dptr0 += 2 * complex_elem_size;
        }
        if (isLastStage && mode == FwdRealToComplex) complementComplexOutput(depth, dst_data, dst_step, count, len, 2);
    }
};

}  // namespace dxt_detail

using namespace dxt_detail;

void dft(InputArray _src0, OutputArray _dst, int flags, int nonzero_rows) {
    Mat src0 = _src0.getMat(), src = src0;
    bool inv = (flags & DFT_INVERSE) != 0;
    int type = src.type();
    int depth = src.depth();

    CV_Assert(type == CV_32FC1 || type == CV_32FC2 || type == CV_64FC1 || type == CV_64FC2);
    CV_Assert(!((flags & DFT_COMPLEX_INPUT) && src.channels() != 2));

    if (!inv && src.channels() == 1 && (flags & DFT_COMPLEX_OUTPUT))
        _dst.create(src.rows, src.cols, CV_MAKETYPE(depth, 2));
    else if (inv && src.channels() == 2 && (flags & DFT_REAL_OUTPUT))
        _dst.create(src.rows, src.cols, depth);
    else
        _dst.create(src.rows, src.cols, type);

    Mat dst = _dst.getMat();

    int f = 0;
    if (src.isContinuous() && dst.isContinuous()) f |= HAL_DFT_IS_CONTINUOUS;
    if (inv) f |= HAL_DFT_INVERSE;
    if (flags & DFT_ROWS) f |= HAL_DFT_ROWS;
    if (flags & DFT_SCALE) f |= HAL_DFT_SCALE;
    if (src.data == dst.data) f |= HAL_DFT_IS_INPLACE;

    if (src.cols == 1 && nonzero_rows > 0)
        CV_Error(Error::StsNotImplemented,
                 "This mode (using nonzero_rows with a single-column matrix) breaks the function's logic, so it is prohibited.");
    Dft2D c;
    c.init(src.cols, src.rows, depth, src.channels(), dst.channels(), f, nonzero_rows);
    c.apply(src.data, src.step, dst.data, dst.step);
}

void idft(InputArray src, OutputArray dst, int flags, int nonzero_rows) { dft(src, dst, flags | DFT_INVERSE, nonzero_rows); }

// getOptimalDFTSize: smallest 2^a*3^b*5^c >= size0 (OpenCV looks it up in a table whose last
// entry is 2125764000)
int getOptimalDFTSize(int size0) {
    const unsigned maxSize = 2125764000u;
    if ((unsigned)size0 >= maxSize) return -1;
    if (size0 <= 1) return 1;
    for (unsigned n = (unsigned)size0;; n++) {
        unsigned m = n;
        while (m % 2 == 0) m /= 2;
        while (m % 3 == 0) m /= 3;
        while (m % 5 == 0) m /= 5;
        if (m == 1) return (int)n;
    }
}

// ---------------------------------------------------------------------------------
// mulSpectrums
// ---------------------------------------------------------------------------------
namespace {
template <typename T, bool conjB>
static void mulSpecCol(const T* dataA, const T* dataB, T* dataC, size_t stepA, size_t stepB, size_t stepC, size_t rows) {
#define VAL(buf, elem) (((T*)((char*)data##buf + (step##buf * (elem))))[0])
    VAL(C, 0) = VAL(A, 0) * VAL(B, 0);
    for (size_t j = 1; j <= rows - 2; j += 2) {
        double a_re = VAL(A, j), a_im = VAL(A, j + 1);
        double b_re = VAL(B, j), b_im = VAL(B, j + 1);
        if (conjB) b_im = -b_im;
        double c_re = a_re * b_re - a_im * b_im;
        double c_im = a_re * b_im + a_im * b_re;
        VAL(C, j) = (T)c_re;
        VAL(C, j + 1) = (T)c_im;
    }
    if ((rows & 1) == 0) VAL(C, rows - 1) = VAL(A, rows - 1) * VAL(B, rows - 1);
#undef VAL
}
template <typename T, bool conjB> static void mulSpecRow(const T* dataA, const T* dataB, T* dataC, size_t j0, size_t j1) {
    for (size_t j = j0; j < j1; j += 2) {
        double a_re = dataA[j], a_im = dataA[j + 1];
        double b_re = dataB[j], b_im = dataB[j + 1];
        if (conjB) b_im = -b_im;
        double c_re = a_re * b_re - a_im * b_im;
        double c_im = a_re * b_im + a_im * b_re;
        dataC[j] = (T)c_re;
        dataC[j + 1] = (T)c_im;
    }
}
template <typename T, bool conjB>
static void mulSpecImpl(const T* dataA, const T* dataB, T* dataC, size_t stepA, size_t stepB, size_t stepC, size_t rows, size_t cols,
                        size_t j0, size_t j1, bool is_1d, bool isCN1) {
    if (!is_1d && isCN1) {
        mulSpecCol<T, conjB>(dataA, dataB, dataC, stepA, stepB, stepC, rows);
        if ((cols & 1) == 0) mulSpecCol<T, conjB>(dataA + cols - 1, dataB + cols - 1, dataC + cols - 1, stepA, stepB, stepC, rows);
    }
    bool is_1d_CN1 = is_1d && isCN1;
    while (rows-- > 0) {
        if (is_1d_CN1) dataC[0] = dataA[0] * dataB[0];
        mulSpecRow<T, conjB>(dataA, dataB, dataC, j0, j1);
        if (is_1d_CN1 && (cols & 1) == 0) dataC[j1] = dataA[j1] * dataB[j1];
        dataA = (const T*)(((const char*)dataA) + stepA);
        dataB = (const T*)(((const char*)dataB) + stepB);
        dataC = (T*)(((char*)dataC) + stepC);
    }
}
}  // namespace

void mulSpectrums(InputArray _srcA, InputArray _srcB, OutputArray _dst, int flags, bool conjB) {
    Mat srcA = _srcA.getMat(), srcB = _srcB.getMat();
    int depth = srcA.depth(), cn = srcA.channels(), type = srcA.type();
    size_t rows = srcA.rows, cols = srcA.cols;

    CV_Assert(type == srcB.type() && srcA.sizeOf() == srcB.sizeOf());
    CV_Assert(type == CV_32FC1 || type == CV_32FC2 || type == CV_64FC1 || type == CV_64FC2);

    _dst.create(srcA.rows, srcA.cols, type);
    Mat dst = _dst.getMat();

    if (dst.data == srcB.data) srcB = srcB.clone();  // OpenCV: workaround for B only

    bool is_1d = (flags & DFT_ROWS) || (rows == 1) || (cols == 1 && srcA.isContinuous() && srcB.isContinuous() && dst.isContinuous());
    if (is_1d && !(flags & DFT_ROWS)) cols = cols + rows - 1, rows = 1;

    bool isCN1 = cn == 1;
    size_t j0 = isCN1 ? 1 : 0;
    size_t j1 = cols * cn - (((cols & 1) == 0 && cn == 1) ? 1 : 0);

    if (depth == CV_32F) {
        if (!conjB)
            mulSpecImpl<float, false>(srcA.ptr<float>(), srcB.ptr<float>(), dst.ptr<float>(), srcA.step, srcB.step, dst.step, rows, cols, j0, j1, is_1d, isCN1);
        else
            mulSpecImpl<float, true>(srcA.ptr<float>(), srcB.ptr<float>(), dst.ptr<float>(), srcA.step, srcB.step, dst.step, rows, cols, j0, j1, is_1d, isCN1);
    } else {
        if (!conjB)
            mulSpecImpl<double, false>(srcA.ptr<double>(), srcB.ptr<double>(), dst.ptr<double>(), srcA.step, srcB.step, dst.step, rows, cols, j0, j1, is_1d, isCN1);
        else
            mulSpecImpl<double, true>(srcA.ptr<double>(), srcB.ptr<double>(), dst.ptr<double>(), srcA.step, srcB.step, dst.step, rows, cols, j0, j1, is_1d, isCN1);
    }
}

// ---------------------------------------------------------------------------------
// magnitude (mathfuncs_core.simd.hpp: sqrt(fma(x, x, y*y)) on FMA-capable dispatch targets)
// ---------------------------------------------------------------------------------
void magnitude(InputArray src1, InputArray src2, OutputArray dst) {
    int type = src1.type(), depth = src1.depth(), cn = src1.channels();
    CV_Assert(src1.size() == src2.size() && type == src2.type() && (depth == CV_32F || depth == CV_64F));
    Mat X = src1.getMat(), Y = src2.getMat();
    dst.create(X.rows, X.cols, X.type());
    Mat Mag = dst.getMat();
    const bool fused = detail::kFma;
    for (int r = 0; r < X.rows; r++) {
        int len = X.cols * cn;
        if (depth == CV_32F) {
            const float *x = X.ptr<float>(r), *y = Y.ptr<float>(r);
            float* m = Mag.ptr<float>(r);
            for (int i = 0; i < len; i++) {
                float x0 = x[i], y0 = y[i];
                m[i] = std::sqrt(fused ? std::fma(x0, x0, y0 * y0) : x0 * x0 + y0 * y0);
            }
        } else {
            const double *x = X.ptr<double>(r), *y = Y.ptr<double>(r);
            double* m = Mag.ptr<double>(r);
            for (int i = 0; i < len; i++) {
                double x0 = x[i], y0 = y[i];
                m[i] = std::sqrt(fused ? std::fma(x0, x0, y0 * y0) : x0 * x0 + y0 * y0);
            }
        }
    }
}

}  // namespace CVLITE_NAMESPACE
