// cvlite pyramidal Lucas-Kanade optical flow — port of OpenCV 4.14
// modules/video/src/lkpyramid.cpp (+ lkpyramid.simd.hpp), Apache-2.0.
//
// Algorithm (J.-Y. Bouguet, "Pyramidal implementation of the Lucas Kanade feature
// tracker"): image pyramids with REFLECT_101 borders, 3x3 Scharr derivatives of the
// previous frame, per point a winSize patch sampled with 14-bit fixed-point bilinear
// weights, 2x2 structure tensor G, Newton iterations  d = G^-1 b  until |d|^2 < eps^2.
//
// Bit-exactness: the patch interpolation and derivatives are integer and therefore exact.
// The float accumulators of G and b are evaluated in OpenCV with 4-lane SIMD
// registers (SSE on x86, explicit NEON code on ARM, with *different* lane layouts and
// reduction orders).  Both layouts are reproduced below; the x86 one is used on x86,
// the NEON one on ARM (CVLITE_LK_NEON).
#include "cvlite/video.hpp"
#include "cvlite/private.hpp"

#include <vector>

#ifndef CVLITE_LK_NEON
#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#define CVLITE_LK_NEON 1
#else
#define CVLITE_LK_NEON 0
#endif
#endif

namespace CVLITE_NAMESPACE {

namespace {

typedef short deriv_type;

inline int descale(int x, int n) { return (x + (1 << (n - 1))) >> n; }

// copyMakeBorder(src, dst(full), ..., BORDER_CONSTANT|BORDER_ISOLATED, Scalar()) for a ROI `inner`
// that already sits inside `full`: zero the frame.  (cvlite's scalarToRawData only supports
// up to 4 channels, while derivative images of colour input have 6.)
void zeroFrame(Mat& full, int top, int bottom, int left, int right) {
    size_t esz = full.elemSize();
    for (int y = 0; y < full.rows; y++) {
        uchar* row = full.ptr(y);
        if (y < top || y >= full.rows - bottom)
            std::memset(row, 0, full.cols * esz);
        else {
            std::memset(row, 0, left * esz);
            std::memset(row + (full.cols - right) * esz, 0, right * esz);
        }
    }
}
void makeBorder(const Mat& inner, Mat& full, int t, int b, int l, int r, int borderType) {
    if ((borderType & ~BORDER_ISOLATED) == BORDER_CONSTANT && inner.channels() > 4 && (borderType & BORDER_ISOLATED)) {
        CV_Assert(full.rows == inner.rows + t + b && full.cols == inner.cols + l + r && full.ptr(t) + l * full.elemSize() == inner.data);
        zeroFrame(full, t, b, l, r);
    } else
        copyMakeBorder(inner, full, t, b, l, r, borderType);
}

// Scharr derivatives (ScharrDerivInvoker_SIMD) -> interleaved (Ix, Iy) int16; integer, exact.
void calcScharrDeriv(const Mat& src, Mat& dst) {
    int rows = src.rows, cols = src.cols, cn = src.channels(), colsn = cols * cn;
    CV_Assert(src.depth() == CV_8U);
    dst.create(rows, cols, CV_MAKETYPE(CV_16S, cn * 2));
    std::vector<deriv_type> buf((cols + 2) * cn * 2);
    deriv_type* trow0 = buf.data() + cn;
    deriv_type* trow1 = trow0 + (cols + 2) * cn;
    for (int y = 0; y < rows; y++) {
        const uchar* srow0 = src.ptr<uchar>(y > 0 ? y - 1 : rows > 1 ? 1 : 0);
        const uchar* srow1 = src.ptr<uchar>(y);
        const uchar* srow2 = src.ptr<uchar>(y < rows - 1 ? y + 1 : rows > 1 ? rows - 2 : 0);
        deriv_type* drow = dst.ptr<deriv_type>(y);
        for (int x = 0; x < colsn; x++) {
            int t0 = (srow0[x] + srow2[x]) * 3 + srow1[x] * 10;
            int t1 = srow2[x] - srow0[x];
            trow0[x] = (deriv_type)t0;
            trow1[x] = (deriv_type)t1;
        }
        int x0 = (cols > 1 ? 1 : 0) * cn, x1 = (cols > 1 ? cols - 2 : 0) * cn;
        for (int k = 0; k < cn; k++) {
            trow0[-cn + k] = trow0[x0 + k];
            trow0[colsn + k] = trow0[x1 + k];
            trow1[-cn + k] = trow1[x0 + k];
            trow1[colsn + k] = trow1[x1 + k];
        }
        for (int x = 0; x < colsn; x++) {
            deriv_type t0 = (deriv_type)(trow0[x + cn] - trow0[x - cn]);
            deriv_type t1 = (deriv_type)((trow1[x + cn] + trow1[x - cn]) * 3 + trow1[x] * 10);
            drow[x * 2] = t0;
            drow[x * 2 + 1] = t1;
        }
    }
}

struct LKTracker {
    const Mat* prevImg;
    const Mat* prevDeriv;
    const Mat* nextImg;
    const Point2f* prevPts;
    Point2f* nextPts;
    uchar* status;
    float* err;
    Size winSize;
    TermCriteria criteria;
    int level, maxLevel, flags;
    float minEigThreshold;

    void run(int npoints) const;
};

void LKTracker::run(int npoints) const {
    const int W_BITS = 14, W_BITS1 = 14;
    const float FLT_SCALE = 1.f / (1 << 20);

    Point2f halfWin((winSize.width - 1) * 0.5f, (winSize.height - 1) * 0.5f);
    const Mat& I = *prevImg;
    const Mat& J = *nextImg;
    const Mat& derivI = *prevDeriv;

    std::vector<Point2f> prevPtsScaled(npoints);
    int cn = I.channels(), cn2 = cn * 2;
    const int Wcn = winSize.width * cn;
    std::vector<deriv_type> IWin((size_t)winSize.area() * cn), dIWin((size_t)winSize.area() * cn2);

    const float lscale = (float)(1. / (1 << level));
    for (int ptidx = 0; ptidx < npoints; ptidx++) {
        Point2f prevPt(prevPts[ptidx].x * lscale, prevPts[ptidx].y * lscale);
        Point2f nextPt;
        if (level == maxLevel) {
            if (flags & OPTFLOW_USE_INITIAL_FLOW)
                nextPt = Point2f(nextPts[ptidx].x * lscale, nextPts[ptidx].y * lscale);
            else
                nextPt = prevPt;
        } else
            nextPt = Point2f(nextPts[ptidx].x * 2.f, nextPts[ptidx].y * 2.f);
        nextPts[ptidx] = nextPt;
        prevPtsScaled[ptidx] = prevPt;
    }

    int dstep = (int)(derivI.step.p[0] / derivI.elemSize1());
    int stepI = (int)(I.step.p[0] / I.elemSize1());
    int stepJ = (int)(J.step.p[0] / J.elemSize1());

    for (int ptidx = 0; ptidx < npoints; ptidx++) {
        Point2f prevPt = prevPtsScaled[ptidx];
        Point iprevPt, inextPt;
        prevPt.x -= halfWin.x;
        prevPt.y -= halfWin.y;
        iprevPt.x = cvFloor(prevPt.x);
        iprevPt.y = cvFloor(prevPt.y);

        if (iprevPt.x < -winSize.width || iprevPt.x >= derivI.cols || iprevPt.y < -winSize.height || iprevPt.y >= derivI.rows) {
            if (level == 0) {
                status[ptidx] = false;
                if (err) err[ptidx] = 0;
            }
            continue;
        }

        float a = prevPt.x - iprevPt.x;
        float b = prevPt.y - iprevPt.y;
        int iw00 = cvRound((1.f - a) * (1.f - b) * (1 << W_BITS));
        int iw01 = cvRound(a * (1.f - b) * (1 << W_BITS));
        int iw10 = cvRound((1.f - a) * b * (1 << W_BITS));
        int iw11 = (1 << W_BITS) - iw00 - iw01 - iw10;

        float iA11 = 0, iA12 = 0, iA22 = 0;
        float A11, A12, A22;
        float qA11[4] = {0, 0, 0, 0}, qA12[4] = {0, 0, 0, 0}, qA22[4] = {0, 0, 0, 0};
#if CVLITE_LK_NEON
        const int VSTEP_A = 4;  // NEON loop: 4 pixels per iteration, lane k <- pixel x+k
#else
        const int VSTEP_A = 8;  // SSE loop: 8 pixels per iteration, lane k <- pixels x+k, x+4+k
#endif

        // extract the patch from the first image, compute covariation matrix of derivatives
        const uchar* Ibase = I.ptr();
        const deriv_type* dbase = derivI.ptr<deriv_type>();
        for (int y = 0; y < winSize.height; y++) {
            const uchar* src = Ibase + (std::ptrdiff_t)(y + iprevPt.y) * stepI + iprevPt.x * cn;
            const deriv_type* dsrc = dbase + (std::ptrdiff_t)(y + iprevPt.y) * dstep + iprevPt.x * cn2;
            deriv_type* Iptr = IWin.data() + (size_t)y * Wcn;
            deriv_type* dIptr = dIWin.data() + (size_t)y * Wcn * 2;

            int x = 0;
            for (; x < Wcn; x++) {
                int ival = descale(src[x] * iw00 + src[x + cn] * iw01 + src[x + stepI] * iw10 + src[x + stepI + cn] * iw11, W_BITS1 - 5);
                const deriv_type* d = dsrc + x * 2;
                int ixval = descale(d[0] * iw00 + d[cn2] * iw01 + d[dstep] * iw10 + d[dstep + cn2] * iw11, W_BITS1);
                int iyval = descale(d[1] * iw00 + d[cn2 + 1] * iw01 + d[dstep + 1] * iw10 + d[dstep + cn2 + 1] * iw11, W_BITS1);
                Iptr[x] = (short)ival;
                dIptr[x * 2] = (short)ixval;
                dIptr[x * 2 + 1] = (short)iyval;
            }
            // accumulation with the exact SIMD/scalar split of OpenCV
            x = 0;
            for (; x <= Wcn - VSTEP_A; x += VSTEP_A)
                for (int k = 0; k < VSTEP_A; k++) {
                    int lane = k & 3;
                    int ix = dIptr[(x + k) * 2], iy = dIptr[(x + k) * 2 + 1];
#if CVLITE_LK_NEON
                    qA11[lane] = qA11[lane] + (float)(ix * ix);
                    qA12[lane] = qA12[lane] + (float)(ix * iy);
                    qA22[lane] = qA22[lane] + (float)(iy * iy);
#else
                    float fx = (float)ix, fy = (float)iy;  // v_muladd on the SSE baseline = mul + add
                    qA22[lane] = fy * fy + qA22[lane];
                    qA12[lane] = fx * fy + qA12[lane];
                    qA11[lane] = fx * fx + qA11[lane];
#endif
                }
            for (; x < Wcn; x++) {
                int ixval = dIptr[x * 2], iyval = dIptr[x * 2 + 1];
                iA11 += (float)(ixval * ixval);
                iA12 += (float)(ixval * iyval);
                iA22 += (float)(iyval * iyval);
            }
        }
#if CVLITE_LK_NEON
        iA11 += qA11[0] + qA11[1] + qA11[2] + qA11[3];
        iA12 += qA12[0] + qA12[1] + qA12[2] + qA12[3];
        iA22 += qA22[0] + qA22[1] + qA22[2] + qA22[3];
#else
        // v_reduce_sum (SSE): (l0 + l2) + (l1 + l3)
        iA11 += (qA11[0] + qA11[2]) + (qA11[1] + qA11[3]);
        iA12 += (qA12[0] + qA12[2]) + (qA12[1] + qA12[3]);
        iA22 += (qA22[0] + qA22[2]) + (qA22[1] + qA22[3]);
#endif

        A11 = iA11 * FLT_SCALE;
        A12 = iA12 * FLT_SCALE;
        A22 = iA22 * FLT_SCALE;

        float D = A11 * A22 - A12 * A12;
        float minEig = (A22 + A11 - std::sqrt((A11 - A22) * (A11 - A22) + 4.f * A12 * A12)) / (2 * winSize.width * winSize.height);

        if (err && (flags & OPTFLOW_LK_GET_MIN_EIGENVALS) != 0) err[ptidx] = (float)minEig;

        if (minEig < minEigThreshold || D < FLT_EPSILON) {
            if (level == 0) status[ptidx] = false;
            continue;
        }

        D = 1.f / D;

        Point2f nextPt(nextPts[ptidx].x - halfWin.x, nextPts[ptidx].y - halfWin.y);
        Point2f prevDelta;

        for (int j = 0; j < criteria.maxCount; j++) {
            inextPt.x = cvFloor(nextPt.x);
            inextPt.y = cvFloor(nextPt.y);

            if (inextPt.x < -winSize.width || inextPt.x >= J.cols || inextPt.y < -winSize.height || inextPt.y >= J.rows) {
                if (level == 0) status[ptidx] = false;
                break;
            }

            a = nextPt.x - inextPt.x;
            b = nextPt.y - inextPt.y;
            iw00 = cvRound((1.f - a) * (1.f - b) * (1 << W_BITS));
            iw01 = cvRound(a * (1.f - b) * (1 << W_BITS));
            iw10 = cvRound((1.f - a) * b * (1 << W_BITS));
            iw11 = (1 << W_BITS) - iw00 - iw01 - iw10;
            float ib1 = 0, ib2 = 0;
            float b1, b2;
            float qb0[4] = {0, 0, 0, 0}, qb1[4] = {0, 0, 0, 0};

            for (int y = 0; y < winSize.height; y++) {
                const uchar* Jptr = J.ptr() + (std::ptrdiff_t)(y + inextPt.y) * stepJ + inextPt.x * cn;
                const deriv_type* Iptr = IWin.data() + (size_t)y * Wcn;
                const deriv_type* dIptr = dIWin.data() + (size_t)y * Wcn * 2;

                int x = 0;
                for (; x <= Wcn - 8; x += 8) {
                    int d[8];
                    for (int k = 0; k < 8; k++) {
                        int xx = x + k;
                        d[k] = (short)(descale(Jptr[xx] * iw00 + Jptr[xx + cn] * iw01 + Jptr[xx + stepJ] * iw10 + Jptr[xx + stepJ + cn] * iw11,
                                               W_BITS1 - 5) -
                                       Iptr[xx]);
                    }
                    const deriv_type* g = dIptr + x * 2;  // Ix_k = g[2k], Iy_k = g[2k+1]
#if CVLITE_LK_NEON
                    for (int k = 0; k < 4; k++) {
                        qb0[k] = qb0[k] + (float)(d[k] * g[2 * k] + d[k + 4] * g[2 * (k + 4)]);
                        qb1[k] = qb1[k] + (float)(d[k] * g[2 * k + 1] + d[k + 4] * g[2 * (k + 4) + 1]);
                    }
#else
                    // qb0 = [Ix(0,4) Iy(0,4) Ix(1,5) Iy(1,5)], qb1 = [Ix(2,6) Iy(2,6) Ix(3,7) Iy(3,7)]
                    qb0[0] = qb0[0] + (float)(d[0] * g[0] + d[4] * g[8]);
                    qb0[1] = qb0[1] + (float)(d[0] * g[1] + d[4] * g[9]);
                    qb0[2] = qb0[2] + (float)(d[1] * g[2] + d[5] * g[10]);
                    qb0[3] = qb0[3] + (float)(d[1] * g[3] + d[5] * g[11]);
                    qb1[0] = qb1[0] + (float)(d[2] * g[4] + d[6] * g[12]);
                    qb1[1] = qb1[1] + (float)(d[2] * g[5] + d[6] * g[13]);
                    qb1[2] = qb1[2] + (float)(d[3] * g[6] + d[7] * g[14]);
                    qb1[3] = qb1[3] + (float)(d[3] * g[7] + d[7] * g[15]);
#endif
                }
                for (; x < Wcn; x++) {
                    int diff = descale(Jptr[x] * iw00 + Jptr[x + cn] * iw01 + Jptr[x + stepJ] * iw10 + Jptr[x + stepJ + cn] * iw11, W_BITS1 - 5) -
                               Iptr[x];
                    ib1 += (float)(diff * dIptr[x * 2]);
                    ib2 += (float)(diff * dIptr[x * 2 + 1]);
                }
            }
#if CVLITE_LK_NEON
            ib1 += (float)(qb0[0] + qb0[1] + qb0[2] + qb0[3]);
            ib2 += (float)(qb1[0] + qb1[1] + qb1[2] + qb1[3]);
#else
            {
                float s0 = qb0[0] + qb1[0], s1 = qb0[1] + qb1[1], s2 = qb0[2] + qb1[2], s3 = qb0[3] + qb1[3];
                // v_recombine(v_interleave_pairs(s), 0) -> [s0 s2 0 0], [s1 s3 0 0]; v_reduce_sum
                ib1 += (s0 + 0.f) + (s2 + 0.f);
                ib2 += (s1 + 0.f) + (s3 + 0.f);
            }
#endif
            b1 = ib1 * FLT_SCALE;
            b2 = ib2 * FLT_SCALE;

            Point2f delta((float)((A12 * b2 - A22 * b1) * D), (float)((A12 * b1 - A11 * b2) * D));

            nextPt.x += delta.x;
            nextPt.y += delta.y;
            nextPts[ptidx] = Point2f(nextPt.x + halfWin.x, nextPt.y + halfWin.y);

            if (delta.ddot(delta) <= criteria.epsilon) break;

            if (j > 0 && std::abs(delta.x + prevDelta.x) < 0.01 && std::abs(delta.y + prevDelta.y) < 0.01) {
                nextPts[ptidx].x -= delta.x * 0.5f;
                nextPts[ptidx].y -= delta.y * 0.5f;
                break;
            }
            prevDelta = delta;
        }

        if (status[ptidx] && err && level == 0 && (flags & OPTFLOW_LK_GET_MIN_EIGENVALS) == 0) {
            Point2f nextPoint(nextPts[ptidx].x - halfWin.x, nextPts[ptidx].y - halfWin.y);
            Point inextPoint;
            inextPoint.x = cvFloor(nextPoint.x);
            inextPoint.y = cvFloor(nextPoint.y);
            if (inextPoint.x < -winSize.width || inextPoint.x >= J.cols || inextPoint.y < -winSize.height || inextPoint.y >= J.rows) {
                status[ptidx] = false;
                continue;
            }
            float aa = nextPoint.x - inextPoint.x;
            float bb = nextPoint.y - inextPoint.y;
            iw00 = cvRound((1.f - aa) * (1.f - bb) * (1 << W_BITS));
            iw01 = cvRound(aa * (1.f - bb) * (1 << W_BITS));
            iw10 = cvRound((1.f - aa) * bb * (1 << W_BITS));
            iw11 = (1 << W_BITS) - iw00 - iw01 - iw10;
            float errval = 0.f;
            for (int y = 0; y < winSize.height; y++) {
                const uchar* Jptr = J.ptr() + (std::ptrdiff_t)(y + inextPoint.y) * stepJ + inextPoint.x * cn;
                const deriv_type* Iptr = IWin.data() + (size_t)y * Wcn;
                for (int x = 0; x < Wcn; x++) {
                    int diff = descale(Jptr[x] * iw00 + Jptr[x + cn] * iw01 + Jptr[x + stepJ] * iw10 + Jptr[x + stepJ + cn] * iw11, W_BITS1 - 5) -
                               Iptr[x];
                    errval += std::abs((float)diff);
                }
            }
            err[ptidx] = errval * 1.f / (32 * winSize.width * cn * winSize.height);
        }
    }
}

}  // namespace

int buildOpticalFlowPyramid(InputArray _img, OutputArrayOfArrays pyramid, Size winSize, int maxLevel, bool withDerivatives,
                            int pyrBorder, int derivBorder, bool tryReuseInputImage) {
    Mat img = _img.getMat();
    CV_Assert(img.depth() == CV_8U && winSize.width > 2 && winSize.height > 2);
    int pyrstep = withDerivatives ? 2 : 1;

    pyramid.create(1, (maxLevel + 1) * pyrstep, 0 /*type*/, -1, true);

    int derivType = CV_MAKETYPE(CV_16S, img.channels() * 2);

    // level 0
    bool lvl0IsSet = false;
    if (tryReuseInputImage && img.isSubmatrix() && (pyrBorder & BORDER_ISOLATED) == 0) {
        Size wholeSize;
        Point ofs;
        img.locateROI(wholeSize, ofs);
        if (ofs.x >= winSize.width && ofs.y >= winSize.height && ofs.x + img.cols + winSize.width <= wholeSize.width &&
            ofs.y + img.rows + winSize.height <= wholeSize.height) {
            pyramid.getMatRef(0) = img;
            lvl0IsSet = true;
        }
    }

    if (!lvl0IsSet) {
        Mat& temp = pyramid.getMatRef(0);
        if (!temp.empty()) temp.adjustROI(winSize.height, winSize.height, winSize.width, winSize.width);
        if (temp.type() != img.type() || temp.cols != winSize.width * 2 + img.cols || temp.rows != winSize.height * 2 + img.rows)
            temp.create(img.rows + winSize.height * 2, img.cols + winSize.width * 2, img.type());

        if (pyrBorder == BORDER_TRANSPARENT)
            img.copyTo(temp(Rect(winSize.width, winSize.height, img.cols, img.rows)));
        else
            copyMakeBorder(img, temp, winSize.height, winSize.height, winSize.width, winSize.width, pyrBorder);
        temp.adjustROI(-winSize.height, -winSize.height, -winSize.width, -winSize.width);
    }

    Size sz(img.cols, img.rows);
    Mat prevLevel = pyramid.getMatRef(0);
    Mat thisLevel = prevLevel;

    for (int level = 0; level <= maxLevel; ++level) {
        if (level != 0) {
            Mat& temp = pyramid.getMatRef(level * pyrstep);
            if (!temp.empty()) temp.adjustROI(winSize.height, winSize.height, winSize.width, winSize.width);
            if (temp.type() != img.type() || temp.cols != winSize.width * 2 + sz.width || temp.rows != winSize.height * 2 + sz.height)
                temp.create(sz.height + winSize.height * 2, sz.width + winSize.width * 2, img.type());

            thisLevel = temp(Rect(winSize.width, winSize.height, sz.width, sz.height));
            pyrDown(prevLevel, thisLevel, sz);

            if (pyrBorder != BORDER_TRANSPARENT)
                copyMakeBorder(thisLevel, temp, winSize.height, winSize.height, winSize.width, winSize.width, pyrBorder | BORDER_ISOLATED);
            temp.adjustROI(-winSize.height, -winSize.height, -winSize.width, -winSize.width);
        }

        if (withDerivatives) {
            Mat& deriv = pyramid.getMatRef(level * pyrstep + 1);
            if (!deriv.empty()) deriv.adjustROI(winSize.height, winSize.height, winSize.width, winSize.width);
            if (deriv.type() != derivType || deriv.cols != winSize.width * 2 + sz.width || deriv.rows != winSize.height * 2 + sz.height)
                deriv.create(sz.height + winSize.height * 2, sz.width + winSize.width * 2, derivType);

            Mat derivI = deriv(Rect(winSize.width, winSize.height, sz.width, sz.height));
            calcScharrDeriv(thisLevel, derivI);

            if (derivBorder != BORDER_TRANSPARENT)
                makeBorder(derivI, deriv, winSize.height, winSize.height, winSize.width, winSize.width, derivBorder | BORDER_ISOLATED);
            deriv.adjustROI(-winSize.height, -winSize.height, -winSize.width, -winSize.width);
        }

        sz = Size((sz.width + 1) / 2, (sz.height + 1) / 2);
        if (sz.width <= winSize.width || sz.height <= winSize.height) {
            pyramid.create(1, (level + 1) * pyrstep, 0 /*type*/, -1, true);
            return level;
        }
        prevLevel = thisLevel;
    }
    return maxLevel;
}

void calcOpticalFlowPyrLK(InputArray _prevImg, InputArray _nextImg, InputArray _prevPts, InputOutputArray _nextPts,
                          OutputArray _status, OutputArray _err, Size winSize, int maxLevel, TermCriteria criteria, int flags,
                          double minEigThreshold) {
    Mat prevPtsMat = _prevPts.getMat();
    const int derivDepth = CV_16S;

    CV_Assert(maxLevel >= 0 && winSize.width > 2 && winSize.height > 2);

    int level = 0, i, npoints;
    CV_Assert((npoints = prevPtsMat.checkVector(2, CV_32F, true)) >= 0);

    if (npoints == 0) {
        _nextPts.release();
        _status.release();
        _err.release();
        return;
    }

    if (!(flags & OPTFLOW_USE_INITIAL_FLOW)) _nextPts.create(prevPtsMat.rows, prevPtsMat.cols, prevPtsMat.type(), -1, true);

    Mat nextPtsMat = _nextPts.getMat();
    CV_Assert(nextPtsMat.checkVector(2, CV_32F, true) == npoints);

    const Point2f* prevPts = prevPtsMat.ptr<Point2f>();
    Point2f* nextPts = nextPtsMat.ptr<Point2f>();

    _status.create((int)npoints, 1, CV_8U, -1, true);
    Mat statusMat = _status.getMat(), errMat;
    CV_Assert(statusMat.isContinuous());
    uchar* status = statusMat.ptr();
    float* err = nullptr;

    for (i = 0; i < npoints; i++) status[i] = true;

    if (_err.needed()) {
        _err.create((int)npoints, 1, CV_32F, -1, true);
        errMat = _err.getMat();
        CV_Assert(errMat.isContinuous());
        err = errMat.ptr<float>();
    }

    std::vector<Mat> prevPyr, nextPyr;
    int levels1 = -1, lvlStep1 = 1, levels2 = -1, lvlStep2 = 1;

    if (_prevImg.kind() == _InputArray::STD_VECTOR_MAT) {
        _prevImg.getMatVector(prevPyr);
        levels1 = int(prevPyr.size()) - 1;
        CV_Assert(levels1 >= 0);
        if (levels1 % 2 == 1 && prevPyr[0].channels() * 2 == prevPyr[1].channels() && prevPyr[1].depth() == derivDepth) {
            lvlStep1 = 2;
            levels1 /= 2;
        }
        if (levels1 > 0) {
            Size fullSize;
            Point ofs;
            prevPyr[lvlStep1].locateROI(fullSize, ofs);
            CV_Assert(ofs.x >= winSize.width && ofs.y >= winSize.height && ofs.x + prevPyr[lvlStep1].cols + winSize.width <= fullSize.width &&
                      ofs.y + prevPyr[lvlStep1].rows + winSize.height <= fullSize.height);
        }
        if (levels1 < maxLevel) maxLevel = levels1;
    }

    if (_nextImg.kind() == _InputArray::STD_VECTOR_MAT) {
        _nextImg.getMatVector(nextPyr);
        levels2 = int(nextPyr.size()) - 1;
        CV_Assert(levels2 >= 0);
        if (levels2 % 2 == 1 && nextPyr[0].channels() * 2 == nextPyr[1].channels() && nextPyr[1].depth() == derivDepth) {
            lvlStep2 = 2;
            levels2 /= 2;
        }
        if (levels2 > 0) {
            Size fullSize;
            Point ofs;
            nextPyr[lvlStep2].locateROI(fullSize, ofs);
            CV_Assert(ofs.x >= winSize.width && ofs.y >= winSize.height && ofs.x + nextPyr[lvlStep2].cols + winSize.width <= fullSize.width &&
                      ofs.y + nextPyr[lvlStep2].rows + winSize.height <= fullSize.height);
        }
        if (levels2 < maxLevel) maxLevel = levels2;
    }

    if (levels1 < 0) maxLevel = buildOpticalFlowPyramid(_prevImg, prevPyr, winSize, maxLevel, false);
    if (levels2 < 0) maxLevel = buildOpticalFlowPyramid(_nextImg, nextPyr, winSize, maxLevel, false);

    if ((criteria.type & TermCriteria::COUNT) == 0)
        criteria.maxCount = 30;
    else
        criteria.maxCount = std::min(std::max(criteria.maxCount, 0), 100);
    if ((criteria.type & TermCriteria::EPS) == 0)
        criteria.epsilon = 0.01;
    else
        criteria.epsilon = std::min(std::max(criteria.epsilon, 0.), 10.);
    criteria.epsilon *= criteria.epsilon;

    // dI/dx ~ Ix, dI/dy ~ Iy
    Mat derivIBuf;
    if (lvlStep1 == 1)
        derivIBuf.create(prevPyr[0].rows + winSize.height * 2, prevPyr[0].cols + winSize.width * 2,
                         CV_MAKETYPE(derivDepth, prevPyr[0].channels() * 2));

    for (level = maxLevel; level >= 0; level--) {
        Mat derivI;
        if (lvlStep1 == 1) {
            Size imgSize(prevPyr[level * lvlStep1].cols, prevPyr[level * lvlStep1].rows);
            Mat _derivI(imgSize.height + winSize.height * 2, imgSize.width + winSize.width * 2, derivIBuf.type(), derivIBuf.ptr());
            derivI = _derivI(Rect(winSize.width, winSize.height, imgSize.width, imgSize.height));
            calcScharrDeriv(prevPyr[level * lvlStep1], derivI);
            makeBorder(derivI, _derivI, winSize.height, winSize.height, winSize.width, winSize.width, BORDER_CONSTANT | BORDER_ISOLATED);
        } else
            derivI = prevPyr[level * lvlStep1 + 1];

        CV_Assert(prevPyr[level * lvlStep1].sizeOf() == nextPyr[level * lvlStep2].sizeOf());
        CV_Assert(prevPyr[level * lvlStep1].type() == nextPyr[level * lvlStep2].type());

        LKTracker t;
        t.prevImg = &prevPyr[level * lvlStep1];
        t.prevDeriv = &derivI;
        t.nextImg = &nextPyr[level * lvlStep2];
        t.prevPts = prevPts;
        t.nextPts = nextPts;
        t.status = status;
        t.err = err;
        t.winSize = winSize;
        t.criteria = criteria;
        t.level = level;
        t.maxLevel = maxLevel;
        t.flags = flags;
        t.minEigThreshold = (float)minEigThreshold;
        t.run(npoints);
    }
}

}  // namespace CVLITE_NAMESPACE
