// goodFeaturesToTrack / cornerMinEigenVal / cornerHarris.
// Port of OpenCV 4.14 modules/imgproc/src/{featureselect.cpp,corner.cpp,corner.avx.cpp} (Apache-2.0).
//
// Shi-Tomasi: for every pixel the 2x2 structure tensor M = sum_w [Ix^2 IxIy; IxIy Iy^2] is built
// (Sobel/Scharr derivatives, un-normalised box sum over blockSize x blockSize) and its smaller
// eigenvalue  l_min = (a+c)/2 - sqrt(((a-c)/2)^2 + b^2)  is used as corner response.
#include "cvlite/cvlite.hpp"
#include "cvlite/private.hpp"

#include <algorithm>
#include <vector>

namespace CVLITE_NAMESPACE {

namespace {

// OpenCV computes these per-pixel formulas with (a) an AVX line function (8 lanes, x86 only,
// separate mul/add), (b) 128-bit universal intrinsics and (c) a scalar tail.  The formulas of
// (a)/(b)/(c) are not always identical (Harris uses float vs double), so the same lane split is
// reproduced here.  On x86 OpenCV checks AVX at run time; every x86-64 CPU that can run the
// FMA build of cvlite has AVX.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
constexpr bool kHaveAvxLine = true;
#else
constexpr bool kHaveAvxLine = false;
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
constexpr bool kNeonFusedMulAdd = true;  // v_muladd -> vfmaq_f32 on AArch64
#else
constexpr bool kNeonFusedMulAdd = false;  // SSE baseline: v_muladd = mul + add
#endif
constexpr int kSimd128Lanes = 4;

void calcMinEigenVal(const Mat& _cov, Mat& _dst) {
    Size size = _cov.sizeOf();
    if (_cov.isContinuous() && _dst.isContinuous()) {
        size.width *= size.height;
        size.height = 1;
    }
    for (int i = 0; i < size.height; i++) {
        const float* cov = _cov.ptr<float>(i);
        float* dst = _dst.ptr<float>(i);
        // lane split: [0, avxEnd) AVX line, [avxEnd, simdEnd) 128-bit intrinsics, rest scalar
        int avxEnd = kHaveAvxLine ? (size.width / 8) * 8 : 0;
        int simdEnd = avxEnd + ((size.width - avxEnd) / kSimd128Lanes) * kSimd128Lanes;
        int j = 0;
        for (; j < avxEnd; j++) {  // calcMinEigenValLine_AVX: separate mul/add
            float a = cov[j * 3] * 0.5f, b = cov[j * 3 + 1], c = cov[j * 3 + 2] * 0.5f;
            float t = a - c;
            t = b * b + t * t;
            dst[j] = (a + c) - std::sqrt(t);
        }
        for (; j < simdEnd; j++) {
            float a = cov[j * 3] * 0.5f, b = cov[j * 3 + 1], c = cov[j * 3 + 2] * 0.5f;
            float t = a - c;
            t = kNeonFusedMulAdd ? std::fma(b, b, t * t) : b * b + t * t;  // v_muladd(b, b, t*t)
            dst[j] = (a + c) - std::sqrt(t);
        }
        for (; j < size.width; j++) {
            float a = cov[j * 3] * 0.5f;
            float b = cov[j * 3 + 1];
            float c = cov[j * 3 + 2] * 0.5f;
            dst[j] = (float)((a + c) - std::sqrt((a - c) * (a - c) + b * b));
        }
    }
}

void calcHarris(const Mat& _cov, Mat& _dst, double k) {
    Size size = _cov.sizeOf();
    if (_cov.isContinuous() && _dst.isContinuous()) {
        size.width *= size.height;
        size.height = 1;
    }
    const float kf = (float)k;
    for (int i = 0; i < size.height; i++) {
        const float* cov = _cov.ptr<float>(i);
        float* dst = _dst.ptr<float>(i);
        int avxEnd = kHaveAvxLine ? (size.width / 8) * 8 : 0;
        int simdEnd = avxEnd + ((size.width - avxEnd) / kSimd128Lanes) * kSimd128Lanes;
        int j = 0;
        for (; j < avxEnd; j++) {  // calcHarrisLine_AVX
            float a = cov[j * 3], b = cov[j * 3 + 1], c = cov[j * 3 + 2];
            float ac_bb = a * c - b * b;
            float ac = a + c;
            dst[j] = ac_bb - kf * (ac * ac);
        }
        for (; j < simdEnd; j++) {  // universal intrinsics (128-bit)
            float a = cov[j * 3], b = cov[j * 3 + 1], c = cov[j * 3 + 2];
            float ac_bb = a * c - b * b;
            float ac = a + c;
            dst[j] = ac_bb - (kf * ac) * ac;
        }
        for (; j < size.width; j++) {  // scalar tail: double arithmetic because k is double
            float a = cov[j * 3];
            float b = cov[j * 3 + 1];
            float c = cov[j * 3 + 2];
            dst[j] = (float)(a * c - b * b - k * (a + c) * (a + c));
        }
    }
}

enum { MINEIGENVAL = 0, HARRIS = 1 };

void cornerEigenValsVecs(const Mat& src, Mat& eigenv, int block_size, int aperture_size, int op_type, double k, int borderType) {
    int depth = src.depth();
    double scale = (double)(1 << ((aperture_size > 0 ? aperture_size : 3) - 1)) * block_size;
    if (aperture_size < 0) scale *= 2.0;
    if (depth == CV_8U) scale *= 255.0;
    scale = 1.0 / scale;

    CV_Assert(src.type() == CV_8UC1 || src.type() == CV_32FC1);

    Mat Dx, Dy;
    if (aperture_size > 0) {
        Sobel(src, Dx, CV_32F, 1, 0, aperture_size, scale, 0, borderType);
        Sobel(src, Dy, CV_32F, 0, 1, aperture_size, scale, 0, borderType);
    } else {
        Scharr(src, Dx, CV_32F, 1, 0, scale, 0, borderType);
        Scharr(src, Dy, CV_32F, 0, 1, scale, 0, borderType);
    }

    Size size = src.sizeOf();
    Mat cov(size, CV_32FC3);
    for (int i = 0; i < size.height; i++) {
        float* cov_data = cov.ptr<float>(i);
        const float* dxdata = Dx.ptr<float>(i);
        const float* dydata = Dy.ptr<float>(i);
        for (int j = 0; j < size.width; j++) {
            float dx = dxdata[j];
            float dy = dydata[j];
            cov_data[j * 3] = dx * dx;
            cov_data[j * 3 + 1] = dx * dy;
            cov_data[j * 3 + 2] = dy * dy;
        }
    }

    boxFilter(cov, cov, cov.depth(), Size(block_size, block_size), Point(-1, -1), false, borderType);

    if (op_type == MINEIGENVAL)
        calcMinEigenVal(cov, eigenv);
    else
        calcHarris(cov, eigenv, k);
}

// THRESH_TOZERO for CV_32F (thresh.cpp thresh_32f): dst = src > (float)thresh ? src : 0
void thresholdToZero32f(Mat& m, double thresh) {
    float t = (float)thresh;
    for (int y = 0; y < m.rows; y++) {
        float* p = m.ptr<float>(y);
        for (int x = 0; x < m.cols; x++) p[x] = t < p[x] ? p[x] : 0.f;
    }
}

struct greaterThanPtr {
    bool operator()(const float* a, const float* b) const { return (*a > *b) ? true : (*a < *b) ? false : (a > b); }
};

}  // namespace

void cornerMinEigenVal(InputArray _src, OutputArray _dst, int blockSize, int ksize, int borderType) {
    Mat src = _src.getMat();
    _dst.create(src.sizeOf(), CV_32FC1);
    Mat dst = _dst.getMat();
    cornerEigenValsVecs(src, dst, blockSize, ksize, MINEIGENVAL, 0, borderType);
}

void cornerHarris(InputArray _src, OutputArray _dst, int blockSize, int ksize, double k, int borderType) {
    // Note: OpenCV uses IPP here only for BORDER_CONSTANT / BORDER_REPLICATE (not the default).
    Mat src = _src.getMat();
    _dst.create(src.sizeOf(), CV_32FC1);
    Mat dst = _dst.getMat();
    cornerEigenValsVecs(src, dst, blockSize, ksize, HARRIS, k, borderType);
}

void goodFeaturesToTrack(InputArray image, OutputArray corners, int maxCorners, double qualityLevel, double minDistance,
                         InputArray mask, int blockSize, bool useHarrisDetector, double k) {
    goodFeaturesToTrack(image, corners, maxCorners, qualityLevel, minDistance, mask, noArray(), blockSize, 3, useHarrisDetector, k);
}

void goodFeaturesToTrack(InputArray image, OutputArray corners, int maxCorners, double qualityLevel, double minDistance,
                         InputArray mask, int blockSize, int gradientSize, bool useHarrisDetector, double k) {
    goodFeaturesToTrack(image, corners, maxCorners, qualityLevel, minDistance, mask, noArray(), blockSize, gradientSize,
                        useHarrisDetector, k);
}

void goodFeaturesToTrack(InputArray _image, OutputArray _corners, int maxCorners, double qualityLevel, double minDistance,
                         InputArray _mask, OutputArray _cornersQuality, int blockSize, int gradientSize,
                         bool useHarrisDetector, double harrisK) {
    CV_Assert(qualityLevel > 0 && minDistance >= 0 && maxCorners >= 0);
    CV_Assert(_mask.empty() || (_mask.type() == CV_8UC1 && _mask.size() == _image.size()));

    Mat image = _image.getMat(), eig, tmp;
    if (image.empty()) {
        _corners.release();
        _cornersQuality.release();
        return;
    }

    if (useHarrisDetector)
        cornerHarris(image, eig, blockSize, gradientSize, harrisK);
    else
        cornerMinEigenVal(image, eig, blockSize, gradientSize);

    double maxVal = 0;
    minMaxLoc(eig, 0, &maxVal, 0, 0, _mask);
    thresholdToZero32f(eig, maxVal * qualityLevel);
    dilate(eig, tmp, Mat());

    Size imgsize = image.sizeOf();
    std::vector<const float*> tmpCorners;

    // collect list of pointers to features - put them into temporary image
    Mat mask = _mask.getMat();
    for (int y = 1; y < imgsize.height - 1; y++) {
        const float* eig_data = (const float*)eig.ptr(y);
        const float* tmp_data = (const float*)tmp.ptr(y);
        const uchar* mask_data = mask.data ? mask.ptr(y) : 0;
        for (int x = 1; x < imgsize.width - 1; x++) {
            float val = eig_data[x];
            if (val != 0 && val == tmp_data[x] && (!mask_data || mask_data[x])) tmpCorners.push_back(eig_data + x);
        }
    }

    std::vector<Point2f> corners;
    std::vector<float> cornersQuality;
    size_t i, j, total = tmpCorners.size(), ncorners = 0;

    if (total == 0) {
        _corners.release();
        _cornersQuality.release();
        return;
    }

    std::sort(tmpCorners.begin(), tmpCorners.end(), greaterThanPtr());

    if (minDistance >= 1) {
        // Partition the image into larger grids
        int w = image.cols;
        int h = image.rows;
        const int cell_size = cvRound(minDistance);
        const int grid_width = (w + cell_size - 1) / cell_size;
        const int grid_height = (h + cell_size - 1) / cell_size;
        std::vector<std::vector<Point2f>> grid(grid_width * grid_height);
        minDistance *= minDistance;

        for (i = 0; i < total; i++) {
            int ofs = (int)((const uchar*)tmpCorners[i] - eig.ptr());
            int y = (int)(ofs / eig.step);
            int x = (int)((ofs - y * eig.step) / sizeof(float));
            bool good = true;
            int x_cell = x / cell_size;
            int y_cell = y / cell_size;
            int x1 = std::max(0, x_cell - 1);
            int y1 = std::max(0, y_cell - 1);
            int x2 = std::min(grid_width - 1, x_cell + 1);
            int y2 = std::min(grid_height - 1, y_cell + 1);

            for (int yy = y1; yy <= y2 && good; yy++)
                for (int xx = x1; xx <= x2 && good; xx++) {
                    std::vector<Point2f>& m = grid[yy * grid_width + xx];
                    for (j = 0; j < m.size(); j++) {
                        float dx = x - m[j].x;
                        float dy = y - m[j].y;
                        if (dx * dx + dy * dy < minDistance) {
                            good = false;
                            break;
                        }
                    }
                }

            if (good) {
                grid[y_cell * grid_width + x_cell].push_back(Point2f((float)x, (float)y));
                cornersQuality.push_back(*tmpCorners[i]);
                corners.push_back(Point2f((float)x, (float)y));
                ++ncorners;
                if (maxCorners > 0 && (int)ncorners == maxCorners) break;
            }
        }
    } else {
        for (i = 0; i < total; i++) {
            cornersQuality.push_back(*tmpCorners[i]);
            int ofs = (int)((const uchar*)tmpCorners[i] - eig.ptr());
            int y = (int)(ofs / eig.step);
            int x = (int)((ofs - y * eig.step) / sizeof(float));
            corners.push_back(Point2f((float)x, (float)y));
            ++ncorners;
            if (maxCorners > 0 && (int)ncorners == maxCorners) break;
        }
    }

    Mat(corners).convertTo(_corners, _corners.fixedType() ? _corners.type() : CV_32F);
    if (_cornersQuality.needed())
        Mat(cornersQuality).convertTo(_cornersQuality, _cornersQuality.fixedType() ? _cornersQuality.type() : CV_32F);
}

}  // namespace CVLITE_NAMESPACE
