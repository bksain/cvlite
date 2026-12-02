// cvlite video: pyramidal Lucas-Kanade optical flow (OpenCV-compatible declarations).
#pragma once
#include "cvlite/imgproc.hpp"

namespace CVLITE_NAMESPACE {

enum { OPTFLOW_USE_INITIAL_FLOW = 4, OPTFLOW_LK_GET_MIN_EIGENVALS = 8, OPTFLOW_FARNEBACK_GAUSSIAN = 256 };

int buildOpticalFlowPyramid(InputArray img, OutputArrayOfArrays pyramid, Size winSize, int maxLevel,
                            bool withDerivatives = true, int pyrBorder = BORDER_REFLECT_101,
                            int derivBorder = BORDER_CONSTANT, bool tryReuseInputImage = true);

void calcOpticalFlowPyrLK(InputArray prevImg, InputArray nextImg, InputArray prevPts, InputOutputArray nextPts,
                          OutputArray status, OutputArray err, Size winSize = Size(21, 21), int maxLevel = 3,
                          TermCriteria criteria = TermCriteria(TermCriteria::COUNT + TermCriteria::EPS, 30, 0.01),
                          int flags = 0, double minEigThreshold = 1e-4);

}  // namespace CVLITE_NAMESPACE
