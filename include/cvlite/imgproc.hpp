// cvlite imgproc: OpenCV-compatible declarations.
#pragma once
#include "cvlite/core.hpp"

namespace CVLITE_NAMESPACE {

enum MorphShapes { MORPH_RECT = 0, MORPH_CROSS = 1, MORPH_ELLIPSE = 2, MORPH_DIAMOND = 3 };
enum MorphTypes { MORPH_ERODE = 0, MORPH_DILATE = 1, MORPH_OPEN = 2, MORPH_CLOSE = 3, MORPH_GRADIENT = 4,
                  MORPH_TOPHAT = 5, MORPH_BLACKHAT = 6, MORPH_HITMISS = 7 };
enum FloodFillFlags { FLOODFILL_FIXED_RANGE = 1 << 16, FLOODFILL_MASK_ONLY = 1 << 17 };
enum { FILTER_SCHARR = -1 };

// ---- geometric transforms ----
void resize(InputArray src, OutputArray dst, Size dsize, double fx = 0, double fy = 0,
            int interpolation = INTER_LINEAR);

// ---- filtering ----
Mat getGaussianKernel(int ksize, double sigma, int ktype = CV_64F);
void GaussianBlur(InputArray src, OutputArray dst, Size ksize, double sigmaX, double sigmaY = 0,
                  int borderType = BORDER_DEFAULT, AlgorithmHint hint = ALGO_HINT_DEFAULT);
void sepFilter2D(InputArray src, OutputArray dst, int ddepth, InputArray kernelX, InputArray kernelY,
                 Point anchor = Point(-1, -1), double delta = 0, int borderType = BORDER_DEFAULT);
void getDerivKernels(OutputArray kx, OutputArray ky, int dx, int dy, int ksize, bool normalize = false,
                     int ktype = CV_32F);
void Sobel(InputArray src, OutputArray dst, int ddepth, int dx, int dy, int ksize = 3, double scale = 1,
           double delta = 0, int borderType = BORDER_DEFAULT);
void Scharr(InputArray src, OutputArray dst, int ddepth, int dx, int dy, double scale = 1, double delta = 0,
            int borderType = BORDER_DEFAULT);
void boxFilter(InputArray src, OutputArray dst, int ddepth, Size ksize, Point anchor = Point(-1, -1),
               bool normalize = true, int borderType = BORDER_DEFAULT);
void pyrDown(InputArray src, OutputArray dst, const Size& dstsize = Size(), int borderType = BORDER_DEFAULT);

// ---- morphology ----
static inline Scalar morphologyDefaultBorderValue() { return Scalar::all(DBL_MAX); }
Mat getStructuringElement(int shape, Size ksize, Point anchor = Point(-1, -1));
void dilate(InputArray src, OutputArray dst, InputArray kernel, Point anchor = Point(-1, -1), int iterations = 1,
            int borderType = BORDER_CONSTANT, const Scalar& borderValue = morphologyDefaultBorderValue());
void erode(InputArray src, OutputArray dst, InputArray kernel, Point anchor = Point(-1, -1), int iterations = 1,
           int borderType = BORDER_CONSTANT, const Scalar& borderValue = morphologyDefaultBorderValue());

// ---- flood fill ----
int floodFill(InputOutputArray image, Point seedPoint, Scalar newVal, Rect* rect = 0, Scalar loDiff = Scalar(),
              Scalar upDiff = Scalar(), int flags = 4);
int floodFill(InputOutputArray image, InputOutputArray mask, Point seedPoint, Scalar newVal, Rect* rect = 0,
              Scalar loDiff = Scalar(), Scalar upDiff = Scalar(), int flags = 4);

// ---- features ----
void cornerMinEigenVal(InputArray src, OutputArray dst, int blockSize, int ksize = 3, int borderType = BORDER_DEFAULT);
void cornerHarris(InputArray src, OutputArray dst, int blockSize, int ksize, double k, int borderType = BORDER_DEFAULT);
void goodFeaturesToTrack(InputArray image, OutputArray corners, int maxCorners, double qualityLevel,
                         double minDistance, InputArray mask = noArray(), int blockSize = 3,
                         bool useHarrisDetector = false, double k = 0.04);
void goodFeaturesToTrack(InputArray image, OutputArray corners, int maxCorners, double qualityLevel,
                         double minDistance, InputArray mask, int blockSize, int gradientSize,
                         bool useHarrisDetector = false, double k = 0.04);
void goodFeaturesToTrack(InputArray image, OutputArray corners, int maxCorners, double qualityLevel,
                         double minDistance, InputArray mask, OutputArray cornersQuality, int blockSize = 3,
                         int gradientSize = 3, bool useHarrisDetector = false, double k = 0.04);

// ---- frequency domain ----
void createHanningWindow(OutputArray dst, Size winSize, int type);
Point2d phaseCorrelate(InputArray src1, InputArray src2, InputArray window = noArray(), double* response = 0);

}  // namespace CVLITE_NAMESPACE
