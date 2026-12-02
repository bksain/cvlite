// cvlite calib3d: homography estimation (OpenCV-compatible declarations).
#pragma once
#include "cvlite/core.hpp"

namespace CVLITE_NAMESPACE {

enum { LMEDS = 4, RANSAC = 8, RHO = 16 };

Mat findHomography(InputArray srcPoints, InputArray dstPoints, int method = 0, double ransacReprojThreshold = 3,
                   OutputArray mask = noArray(), const int maxIters = 2000, const double confidence = 0.995);
Mat findHomography(InputArray srcPoints, InputArray dstPoints, OutputArray mask, int method = 0,
                   double ransacReprojThreshold = 3);

}  // namespace CVLITE_NAMESPACE
