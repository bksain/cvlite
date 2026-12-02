// cvlite phaseCorrelate / createHanningWindow.
//
// Port of OpenCV 4.14 modules/imgproc/src/phasecorr.cpp (Apache-2.0):
//   R = F1 . conj(F2) / |F1 . conj(F2)|   (cross-power spectrum, CCS packed)
//   r = IDFT(R), fftShift, peak = argmax(r), sub-pixel peak = 5x5 weighted centroid,
//   shift = image_center - peak,  response = sum(5x5) / (M*N).
// phasecorr.cpp is compiled for the baseline ISA in OpenCV; createHanningWindow uses the
// universal-intrinsic v_cos() (Cephes polynomial) for all but the last odd column, which is
// reproduced here lane by lane (fused multiply-add only where the baseline ISA has it).
#include "cvlite/imgproc.hpp"
#include "cvlite/private.hpp"

#include <cstring>
#include <limits>
#include <vector>

#ifndef CVLITE_BASELINE_FMA
#if defined(__aarch64__) || defined(_M_ARM64)
#define CVLITE_BASELINE_FMA 1
#else
#define CVLITE_BASELINE_FMA 0
#endif
#endif

namespace CVLITE_NAMESPACE {

namespace phasecorr_detail {

static inline double bfma(double a, double b, double c) {
#if CVLITE_BASELINE_FMA
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

// v_cos_default_64f from opencv2/core/hal/intrin_math.hpp, one lane
static double v_cos64(double x) {
    const double v_cephes_FOPI = 1.2732395447351626861510701069801148;  // 4 / M_PI
    const double v_minus_DP1 = -7.853981554508209228515625E-1;
    const double v_minus_DP2 = -7.94662735614792836714E-9;
    const double v_minus_DP3 = -3.06161699786838294307E-17;
    const double v_sin_C1 = 1.58962301576546568060E-10;
    const double v_sin_C2 = -2.50507477628578072866E-8;
    const double v_sin_C3 = 2.75573136213857245213E-6;
    const double v_sin_C4 = -1.98412698295895385996E-4;
    const double v_sin_C5 = 8.33333333332211858878E-3;
    const double v_sin_C6 = -1.66666666666666307295E-1;
    const double v_cos_C1 = -1.13585365213876817300E-11;
    const double v_cos_C2 = 2.08757008419747316778E-9;
    const double v_cos_C3 = -2.75573141792967388112E-7;
    const double v_cos_C4 = 2.48015872888517045348E-5;
    const double v_cos_C5 = -1.38888888888730564116E-3;
    const double v_cos_C6 = 4.16666666666665929218E-2;

    if (std::isnan(x) || std::isinf(x)) return std::numeric_limits<double>::quiet_NaN();

    double _vx = std::fabs(x);
    double _vy = _vx * v_cephes_FOPI;
    int64_t emm2 = (int64_t)(int32_t)_vy;  // v_trunc -> int32, v_expand_low -> int64
    emm2 = emm2 + 1;
    emm2 = emm2 & ~(int64_t)1;
    _vy = (double)emm2;
    bool poly_mask = (emm2 & 2) == 0;

    _vx = bfma(_vy, v_minus_DP1, _vx);
    _vx = bfma(_vy, v_minus_DP2, _vx);
    _vx = bfma(_vy, v_minus_DP3, _vx);

    bool sign_mask_cos = ((emm2 - 2) & 4) == 0;
    double _vxx = _vx * _vx;
    double y1, y2;
    y1 = bfma(v_cos_C1, _vxx, v_cos_C2);
    y1 = bfma(y1, _vxx, v_cos_C3);
    y1 = bfma(y1, _vxx, v_cos_C4);
    y1 = bfma(y1, _vxx, v_cos_C5);
    y1 = bfma(y1, _vxx, v_cos_C6);
    y1 = bfma(y1, _vxx, -0.5);
    y1 = bfma(y1, _vxx, 1.0);

    y2 = bfma(v_sin_C1, _vxx, v_sin_C2);
    y2 = bfma(y2, _vxx, v_sin_C3);
    y2 = bfma(y2, _vxx, v_sin_C4);
    y2 = bfma(y2, _vxx, v_sin_C5);
    y2 = bfma(y2, _vxx, v_sin_C6);
    y2 = y2 * _vxx;
    y2 = bfma(y2, _vx, _vx);

    double ycos = poly_mask ? y1 : y2;
    return sign_mask_cos ? -ycos : ycos;
}

static void magSpectrums(const Mat& src, Mat& dst) {
    int depth = src.depth(), cn = src.channels(), type = src.type();
    int rows = src.rows, cols = src.cols;
    int j, k;
    CV_Assert(type == CV_32FC1 || type == CV_32FC2 || type == CV_64FC1 || type == CV_64FC2);
    dst.create(src.rows, src.cols, src.depth() == CV_32F ? CV_32FC1 : CV_64FC1);
    for (int y = 0; y < dst.rows; y++) std::memset(dst.ptr(y), 0, dst.cols * dst.elemSize());  // == setTo(0)

    bool is_1d = (rows == 1 || (cols == 1 && src.isContinuous() && dst.isContinuous()));
    if (is_1d) cols = cols + rows - 1, rows = 1;

    int ncols = cols * cn;
    int j0 = cn == 1;
    int j1 = ncols - (cols % 2 == 0 && cn == 1);

    if (depth == CV_32F) {
        const float* dataSrc = src.ptr<float>();
        float* dataDst = dst.ptr<float>();
        size_t stepSrc = src.step / sizeof(dataSrc[0]);
        size_t stepDst = dst.step / sizeof(dataDst[0]);
        if (!is_1d && cn == 1) {
            for (k = 0; k < (cols % 2 ? 1 : 2); k++) {
                if (k == 1) dataSrc += cols - 1, dataDst += cols - 1;
                dataDst[0] = (float)std::abs(dataSrc[0]);
                if (rows % 2 == 0) dataDst[(rows - 1) * stepDst] = (float)std::abs(dataSrc[(rows - 1) * stepSrc]);
                for (j = 1; j <= rows - 2; j += 2)
                    dataDst[j * stepDst] = (float)std::sqrt((double)dataSrc[j * stepSrc] * dataSrc[j * stepSrc] +
                                                            (double)dataSrc[(j + 1) * stepSrc] * dataSrc[(j + 1) * stepSrc]);
                if (k == 1) dataSrc -= cols - 1, dataDst -= cols - 1;
            }
        }
        for (; rows--; dataSrc += stepSrc, dataDst += stepDst) {
            if (is_1d && cn == 1) {
                dataDst[0] = (float)std::abs(dataSrc[0]);
                if (cols % 2 == 0) dataDst[j1] = (float)std::abs(dataSrc[j1]);
            }
            for (j = j0; j < j1; j += 2)
                dataDst[j] = (float)std::sqrt((double)dataSrc[j] * dataSrc[j] + (double)dataSrc[j + 1] * dataSrc[j + 1]);
        }
    } else {
        const double* dataSrc = src.ptr<double>();
        double* dataDst = dst.ptr<double>();
        size_t stepSrc = src.step / sizeof(dataSrc[0]);
        size_t stepDst = dst.step / sizeof(dataDst[0]);
        if (!is_1d && cn == 1) {
            for (k = 0; k < (cols % 2 ? 1 : 2); k++) {
                if (k == 1) dataSrc += cols - 1, dataDst += cols - 1;
                dataDst[0] = std::abs(dataSrc[0]);
                if (rows % 2 == 0) dataDst[(rows - 1) * stepDst] = std::abs(dataSrc[(rows - 1) * stepSrc]);
                for (j = 1; j <= rows - 2; j += 2)
                    dataDst[j * stepDst] = std::sqrt(dataSrc[j * stepSrc] * dataSrc[j * stepSrc] + dataSrc[(j + 1) * stepSrc] * dataSrc[(j + 1) * stepSrc]);
                if (k == 1) dataSrc -= cols - 1, dataDst -= cols - 1;
            }
        }
        for (; rows--; dataSrc += stepSrc, dataDst += stepDst) {
            if (is_1d && cn == 1) {
                dataDst[0] = std::abs(dataSrc[0]);
                if (cols % 2 == 0) dataDst[j1] = std::abs(dataSrc[j1]);
            }
            for (j = j0; j < j1; j += 2) dataDst[j] = std::sqrt(dataSrc[j] * dataSrc[j] + dataSrc[j + 1] * dataSrc[j + 1]);
        }
    }
}

// C = A / B for CCS spectra (B real-valued magnitude stored in the same layout)
static void divSpectrums(const Mat& srcA, const Mat& srcB, Mat& dst, int flags, bool conjB) {
    int depth = srcA.depth(), cn = srcA.channels(), type = srcA.type();
    int rows = srcA.rows, cols = srcA.cols;
    int j, k;
    CV_Assert(type == srcB.type() && srcA.sizeOf() == srcB.sizeOf());
    CV_Assert(type == CV_32FC1 || type == CV_32FC2 || type == CV_64FC1 || type == CV_64FC2);

    dst.create(srcA.rows, srcA.cols, type);
    CV_Assert(dst.data != srcA.data && dst.data != srcB.data);

    bool is_1d = (flags & DFT_ROWS) || (rows == 1 || (cols == 1 && srcA.isContinuous() && srcB.isContinuous() && dst.isContinuous()));
    if (is_1d && !(flags & DFT_ROWS)) cols = cols + rows - 1, rows = 1;

    int ncols = cols * cn;
    int j0 = cn == 1;
    int j1 = ncols - (cols % 2 == 0 && cn == 1);

#define CVLITE_DIVSPEC_BODY(T, CAST, EPS)                                                                                       \
    {                                                                                                                         \
        const T* dataA = srcA.ptr<T>();                                                                                       \
        const T* dataB = srcB.ptr<T>();                                                                                       \
        T* dataC = dst.ptr<T>();                                                                                              \
        T eps = EPS;                                                                                                          \
        size_t stepA = srcA.step / sizeof(dataA[0]);                                                                          \
        size_t stepB = srcB.step / sizeof(dataB[0]);                                                                          \
        size_t stepC = dst.step / sizeof(dataC[0]);                                                                           \
        if (!is_1d && cn == 1) {                                                                                              \
            for (k = 0; k < (cols % 2 ? 1 : 2); k++) {                                                                        \
                if (k == 1) dataA += cols - 1, dataB += cols - 1, dataC += cols - 1;                                          \
                dataC[0] = dataA[0] / (dataB[0] + eps);                                                                       \
                if (rows % 2 == 0) dataC[(rows - 1) * stepC] = dataA[(rows - 1) * stepA] / (dataB[(rows - 1) * stepB] + eps); \
                if (!conjB)                                                                                                   \
                    for (j = 1; j <= rows - 2; j += 2) {                                                                      \
                        double denom = (double)dataB[j * stepB] * dataB[j * stepB] +                                          \
                                       (double)dataB[(j + 1) * stepB] * dataB[(j + 1) * stepB] + (double)eps;                 \
                        double re = (double)dataA[j * stepA] * dataB[j * stepB] + (double)dataA[(j + 1) * stepA] * dataB[(j + 1) * stepB]; \
                        double im = (double)dataA[(j + 1) * stepA] * dataB[j * stepB] - (double)dataA[j * stepA] * dataB[(j + 1) * stepB]; \
                        dataC[j * stepC] = CAST(re / denom);                                                                  \
                        dataC[(j + 1) * stepC] = CAST(im / denom);                                                            \
                    }                                                                                                         \
                else                                                                                                          \
                    for (j = 1; j <= rows - 2; j += 2) {                                                                      \
                        double denom = (double)dataB[j * stepB] * dataB[j * stepB] +                                          \
                                       (double)dataB[(j + 1) * stepB] * dataB[(j + 1) * stepB] + (double)eps;                 \
                        double re = (double)dataA[j * stepA] * dataB[j * stepB] - (double)dataA[(j + 1) * stepA] * dataB[(j + 1) * stepB]; \
                        double im = (double)dataA[(j + 1) * stepA] * dataB[j * stepB] + (double)dataA[j * stepA] * dataB[(j + 1) * stepB]; \
                        dataC[j * stepC] = CAST(re / denom);                                                                  \
                        dataC[(j + 1) * stepC] = CAST(im / denom);                                                            \
                    }                                                                                                         \
                if (k == 1) dataA -= cols - 1, dataB -= cols - 1, dataC -= cols - 1;                                          \
            }                                                                                                                 \
        }                                                                                                                     \
        for (; rows--; dataA += stepA, dataB += stepB, dataC += stepC) {                                                      \
            if (is_1d && cn == 1) {                                                                                           \
                dataC[0] = dataA[0] / (dataB[0] + eps);                                                                       \
                if (cols % 2 == 0) dataC[j1] = dataA[j1] / (dataB[j1] + eps);                                                 \
            }                                                                                                                 \
            if (!conjB)                                                                                                       \
                for (j = j0; j < j1; j += 2) {                                                                                \
                    double denom = (double)dataB[j] * dataB[j] + (double)dataB[j + 1] * dataB[j + 1] + (double)eps;            \
                    double re = (double)dataA[j] * dataB[j] + (double)dataA[j + 1] * dataB[j + 1];                             \
                    double im = (double)dataA[j + 1] * dataB[j] - (double)dataA[j] * dataB[j + 1];                             \
                    dataC[j] = CAST(re / denom);                                                                              \
                    dataC[j + 1] = CAST(im / denom);                                                                          \
                }                                                                                                             \
            else                                                                                                              \
                for (j = j0; j < j1; j += 2) {                                                                                \
                    double denom = (double)dataB[j] * dataB[j] + (double)dataB[j + 1] * dataB[j + 1] + (double)eps;            \
                    double re = (double)dataA[j] * dataB[j] - (double)dataA[j + 1] * dataB[j + 1];                             \
                    double im = (double)dataA[j + 1] * dataB[j] + (double)dataA[j] * dataB[j + 1];                             \
                    dataC[j] = CAST(re / denom);                                                                              \
                    dataC[j + 1] = CAST(im / denom);                                                                          \
                }                                                                                                             \
        }                                                                                                                     \
    }
    if (depth == CV_32F)
        CVLITE_DIVSPEC_BODY(float, (float), FLT_EPSILON)
    else
        CVLITE_DIVSPEC_BODY(double, (double), DBL_EPSILON)
#undef CVLITE_DIVSPEC_BODY
}

// Swap quadrants so that the zero frequency is in the centre (handles odd sizes like OpenCV).
static void fftShift(Mat& out) {
    if (out.rows == 1 && out.cols == 1) return;
    Mat plane = out.clone();  // split() of a 1-channel matrix is a copy
    int xMid = out.cols >> 1;
    int yMid = out.rows >> 1;
    bool is_1d = xMid == 0 || yMid == 0;
    if (is_1d) {
        int is_odd = (xMid > 0 && out.cols % 2 == 1) || (yMid > 0 && out.rows % 2 == 1);
        xMid = xMid + yMid;
        Mat tmp;
        Mat p = plane.reshape(0, 1);
        Mat half0(p, Rect(0, 0, xMid + is_odd, 1));
        Mat half1(p, Rect(xMid + is_odd, 0, xMid, 1));
        half0.copyTo(tmp);
        half1.copyTo(p(Rect(0, 0, xMid, 1)));
        tmp.copyTo(p(Rect(xMid, 0, xMid + is_odd, 1)));
    } else {
        int isXodd = out.cols % 2 == 1;
        int isYodd = out.rows % 2 == 1;
        Mat q0(plane, Rect(0, 0, xMid + isXodd, yMid + isYodd));
        Mat q1(plane, Rect(xMid + isXodd, 0, xMid, yMid + isYodd));
        Mat q2(plane, Rect(0, yMid + isYodd, xMid + isXodd, yMid));
        Mat q3(plane, Rect(xMid + isXodd, yMid + isYodd, xMid, yMid));
        if (!(isXodd || isYodd)) {
            Mat tmp;
            q0.copyTo(tmp);
            q3.copyTo(q0);
            tmp.copyTo(q3);
            q1.copyTo(tmp);
            q2.copyTo(q1);
            tmp.copyTo(q2);
        } else {
            Mat tmp0, tmp1, tmp2, tmp3;
            q0.copyTo(tmp0);
            q1.copyTo(tmp1);
            q2.copyTo(tmp2);
            q3.copyTo(tmp3);
            tmp0.copyTo(plane(Rect(xMid, yMid, xMid + isXodd, yMid + isYodd)));
            tmp3.copyTo(plane(Rect(0, 0, xMid, yMid)));
            tmp1.copyTo(plane(Rect(0, yMid, xMid, yMid + isYodd)));
            tmp2.copyTo(plane(Rect(xMid, 0, xMid + isXodd, yMid)));
        }
    }
    plane.copyTo(out);
}

static Point2d weightedCentroid(const Mat& src, Point peakLocation, Size weightBoxSize, double* response) {
    int type = src.type();
    CV_Assert(type == CV_32FC1 || type == CV_64FC1);
    int minr = peakLocation.y - (weightBoxSize.height >> 1);
    int maxr = peakLocation.y + (weightBoxSize.height >> 1);
    int minc = peakLocation.x - (weightBoxSize.width >> 1);
    int maxc = peakLocation.x + (weightBoxSize.width >> 1);
    Point2d centroid;
    double sumIntensity = 0.0;
    if (minr < 0) minr = 0;
    if (minc < 0) minc = 0;
    if (maxr > src.rows - 1) maxr = src.rows - 1;
    if (maxc > src.cols - 1) maxc = src.cols - 1;

    if (type == CV_32FC1) {
        const float* dataIn = src.ptr<float>();
        dataIn += minr * src.cols;
        for (int y = minr; y <= maxr; y++) {
            for (int x = minc; x <= maxc; x++) {
                centroid.x += (double)x * dataIn[x];
                centroid.y += (double)y * dataIn[x];
                sumIntensity += (double)dataIn[x];
            }
            dataIn += src.cols;
        }
    } else {
        const double* dataIn = src.ptr<double>();
        dataIn += minr * src.cols;
        for (int y = minr; y <= maxr; y++) {
            for (int x = minc; x <= maxc; x++) {
                centroid.x += (double)x * dataIn[x];
                centroid.y += (double)y * dataIn[x];
                sumIntensity += dataIn[x];
            }
            dataIn += src.cols;
        }
    }
    if (response) *response = sumIntensity;
    sumIntensity += DBL_EPSILON;  // prevent div0 problems
    centroid.x /= sumIntensity;
    centroid.y /= sumIntensity;
    return centroid;
}

// First location of the maximum in row-major order (cv::minMaxLoc semantics)
template <typename T> static Point argMaxT(const Mat& C) {
    Point loc(0, 0);
    T best = C.at<T>(0, 0);
    for (int y = 0; y < C.rows; y++) {
        const T* p = C.ptr<T>(y);
        for (int x = 0; x < C.cols; x++)
            if (p[x] > best) {
                best = p[x];
                loc = Point(x, y);
            }
    }
    return loc;
}
static Point argMax(const Mat& C) { return C.depth() == CV_32F ? argMaxT<float>(C) : argMaxT<double>(C); }

}  // namespace phasecorr_detail

using namespace phasecorr_detail;

Point2d phaseCorrelate(InputArray _src1, InputArray _src2, InputArray _window, double* response) {
    Mat src1 = _src1.getMat();
    Mat src2 = _src2.getMat();
    Mat window = _window.getMat();

    CV_Assert(src1.type() == src2.type());
    CV_Assert(src1.type() == CV_32FC1 || src1.type() == CV_64FC1);
    CV_Assert(src1.sizeOf() == src2.sizeOf());

    if (!window.empty()) {
        CV_Assert(src1.type() == window.type());
        CV_Assert(src1.sizeOf() == window.sizeOf());
    }

    int M = getOptimalDFTSize(src1.rows);
    int N = getOptimalDFTSize(src1.cols);

    Mat padded1, padded2, paddedWin;
    if (M != src1.rows || N != src1.cols) {
        copyMakeBorder(src1, padded1, 0, M - src1.rows, 0, N - src1.cols, BORDER_CONSTANT, Scalar::all(0));
        copyMakeBorder(src2, padded2, 0, M - src2.rows, 0, N - src2.cols, BORDER_CONSTANT, Scalar::all(0));
        if (!window.empty()) copyMakeBorder(window, paddedWin, 0, M - window.rows, 0, N - window.cols, BORDER_CONSTANT, Scalar::all(0));
    } else {
        // NOTE: like OpenCV, the window is then multiplied into the caller's buffers in place
        padded1 = src1;
        padded2 = src2;
        paddedWin = window;
    }

    Mat FFT1, FFT2, P, Pm, C;

    if (!paddedWin.empty()) {
        // multiply(paddedWin, paddedK, paddedK): one IEEE product per element
        for (int k = 0; k < 2; k++) {
            Mat& p = k == 0 ? padded1 : padded2;
            for (int y = 0; y < p.rows; y++) {
                if (p.depth() == CV_32F) {
                    const float* w = paddedWin.ptr<float>(y);
                    float* d = p.ptr<float>(y);
                    for (int x = 0; x < p.cols; x++) d[x] = w[x] * d[x];
                } else {
                    const double* w = paddedWin.ptr<double>(y);
                    double* d = p.ptr<double>(y);
                    for (int x = 0; x < p.cols; x++) d[x] = w[x] * d[x];
                }
            }
        }
    }

    dft(padded1, FFT1, DFT_REAL_OUTPUT);
    dft(padded2, FFT2, DFT_REAL_OUTPUT);

    mulSpectrums(FFT1, FFT2, P, 0, true);
    magSpectrums(P, Pm);
    divSpectrums(P, Pm, C, 0, false);  // FF* / |FF*|

    idft(C, C);   // peak at the shift
    fftShift(C);  // move the energy to the centre of the frame

    Point peakLoc = argMax(C);

    // sub-pixel peak: 5x5 weighted centroid
    Point2d t = weightedCentroid(C, peakLoc, Size(5, 5), response);

    // max response is M*N (not exactly, might be slightly larger due to rounding errors)
    if (response) *response /= M * N;

    Point2d center((double)padded1.cols / 2.0, (double)padded1.rows / 2.0);
    return Point2d(center.x - t.x, center.y - t.y);
}

void createHanningWindow(OutputArray _dst, Size winSize, int type) {
    CV_Assert(type == CV_32FC1 || type == CV_64FC1);
    CV_Assert(winSize.width > 1 && winSize.height > 1);

    _dst.create(winSize, type);
    Mat dst = _dst.getMat();

    int rows = dst.rows, cols = dst.cols;
    std::vector<double> wc(cols);
    double coeff0 = 2.0 * CV_PI / (double)(cols - 1), coeff1 = 2.0 * CV_PI / (double)(rows - 1);
    // SIMD part (2 doubles per v_float64x2 on the baseline ISA): v_cos
    const int nlanes64 = 2;
    int c = 0;
    for (; c <= cols - nlanes64; c += nlanes64)
        for (int l = 0; l < nlanes64; l++) {
            double idx = (double)(c + l);
            wc[c + l] = 0.5 * (1.0 - v_cos64(coeff0 * idx));
        }
    for (; c < cols; c++) wc[c] = 0.5 * (1.0 - std::cos(coeff0 * c));

    if (dst.depth() == CV_32F) {
        for (int i = 0; i < rows; i++) {
            float* dstData = dst.ptr<float>(i);
            double wr = 0.5 * (1.0 - std::cos(coeff1 * i));
            for (int j = 0; j < cols; j++) dstData[j] = (float)std::sqrt((float)(wr * wc[j]));
        }
    } else {
        for (int i = 0; i < rows; i++) {
            double* dstData = dst.ptr<double>(i);
            double wr = 0.5 * (1.0 - std::cos(coeff1 * i));
            for (int j = 0; j < cols; j++) dstData[j] = std::sqrt(wr * wc[j]);
        }
    }
}

}  // namespace CVLITE_NAMESPACE
