// cvlite floodFill — port of OpenCV 4.14 modules/imgproc/src/floodfill.cpp (Apache-2.0).
//
// The traversal (scan-line segments kept on a LIFO stack, neighbour scan order, the
// "gradient" comparison against the already-filled neighbour row) is reproduced
// exactly, so the filled region, the mask, the returned area and the bounding rect
// are identical to OpenCV even when lo/up ranges are asymmetric (where the filled set
// depends on the traversal order).
#include "cvlite/imgproc.hpp"

#include <vector>

namespace CVLITE_NAMESPACE {

namespace {

struct FFillSegment {
    ushort y, l, r, prevl, prevr;
    short dir;
};

enum { UP = 1, DOWN = -1 };

// LIFO stack of segments (ICV_PUSH / ICV_POP of OpenCV).
struct SegStack {
    std::vector<FFillSegment> v;
    explicit SegStack(size_t reserve) { v.reserve(reserve); }
    void push(int y, int l, int r, int pl, int pr, int dir) {
        FFillSegment s;
        s.y = (ushort)y;
        s.l = (ushort)l;
        s.r = (ushort)r;
        s.prevl = (ushort)pl;
        s.prevr = (ushort)pr;
        s.dir = (short)dir;
        v.push_back(s);
    }
    bool empty() const { return v.empty(); }
    void pop(int& y, int& l, int& r, int& pl, int& pr, int& dir) {
        const FFillSegment& s = v.back();
        y = s.y;
        l = s.l;
        r = s.r;
        pl = s.prevl;
        pr = s.prevr;
        dir = s.dir;
        v.pop_back();
    }
};

struct Comp {
    Rect rect;
    int area = 0;
};

// Pixel types (plain structs so == works like cv::Vec)
template <typename T, int cn> struct Px {
    T v[cn];
    bool operator==(const Px& o) const {
        for (int k = 0; k < cn; k++)
            if (!(v[k] == o.v[k])) return false;
        return true;
    }
};

// ------------------------------------------------------------------------------------
// Simple flood fill (repaint the connected component of exactly equal pixels)
// ------------------------------------------------------------------------------------
template <typename _Tp>
void floodFill_CnIR(Mat& image, Point seed, _Tp newVal, Comp* region, int flags, size_t reserve) {
    _Tp* img = image.ptr<_Tp>(seed.y);
    Size roi(image.cols, image.rows);
    int i, L, R;
    int area = 0;
    int XMin, XMax, YMin = seed.y, YMax = seed.y;
    int _8_connectivity = (flags & 255) == 8;
    SegStack st(reserve);

    L = R = XMin = XMax = seed.x;

    _Tp val0 = img[L];
    img[L] = newVal;

    while (++R < roi.width && img[R] == val0) img[R] = newVal;
    while (--L >= 0 && img[L] == val0) img[L] = newVal;

    XMax = --R;
    XMin = ++L;

    st.push(seed.y, L, R, R + 1, R, UP);

    while (!st.empty()) {
        int k, YC, PL, PR, dir;
        st.pop(YC, L, R, PL, PR, dir);

        int data[][3] = {{-dir, L - _8_connectivity, R + _8_connectivity},
                         {dir, L - _8_connectivity, PL - 1},
                         {dir, PR + 1, R + _8_connectivity}};

        if (region) {
            area += R - L + 1;
            if (XMax < R) XMax = R;
            if (XMin > L) XMin = L;
            if (YMax < YC) YMax = YC;
            if (YMin > YC) YMin = YC;
        }

        for (k = 0; k < 3; k++) {
            dir = data[k][0];
            if ((unsigned)(YC + dir) >= (unsigned)roi.height) continue;
            img = image.ptr<_Tp>(YC + dir);
            int left = data[k][1];
            int right = data[k][2];
            for (i = left; i <= right; i++) {
                if ((unsigned)i < (unsigned)roi.width && img[i] == val0) {
                    int j = i;
                    img[i] = newVal;
                    while (--j >= 0 && img[j] == val0) img[j] = newVal;
                    while (++i < roi.width && img[i] == val0) img[i] = newVal;
                    st.push(YC + dir, j + 1, i - 1, L, R, -dir);
                }
            }
        }
    }

    if (region) {
        region->area = area;
        region->rect.x = XMin;
        region->rect.y = YMin;
        region->rect.width = XMax - XMin + 1;
        region->rect.height = YMax - YMin + 1;
    }
}

// ------------------------------------------------------------------------------------
// Difference functors (same integer/float arithmetic as OpenCV)
// ------------------------------------------------------------------------------------
struct Diff8uC1 {
    Diff8uC1(uchar _lo, uchar _up) : lo(_lo), interval(_lo + _up) {}
    bool operator()(const uchar* a, const uchar* b) const { return (unsigned)(a[0] - b[0] + lo) <= interval; }
    unsigned lo, interval;
};

struct Diff8uC3 {
    Diff8uC3(const uchar* _lo, const uchar* _up) {
        for (int k = 0; k < 3; k++) lo[k] = _lo[k], interval[k] = _lo[k] + _up[k];
    }
    bool operator()(const Px<uchar, 3>* a, const Px<uchar, 3>* b) const {
        return (unsigned)(a->v[0] - b->v[0] + lo[0]) <= interval[0] && (unsigned)(a->v[1] - b->v[1] + lo[1]) <= interval[1] &&
               (unsigned)(a->v[2] - b->v[2] + lo[2]) <= interval[2];
    }
    unsigned lo[3], interval[3];
};

template <typename _Tp> struct DiffC1 {
    DiffC1(_Tp _lo, _Tp _up) : lo(-_lo), up(_up) {}
    bool operator()(const _Tp* a, const _Tp* b) const {
        _Tp d = a[0] - b[0];
        return lo <= d && d <= up;
    }
    _Tp lo, up;
};

template <typename _Tp> struct DiffC3 {
    DiffC3(const _Tp* _lo, const _Tp* _up) {
        for (int k = 0; k < 3; k++) lo[k] = -_lo[k], up[k] = _up[k];
    }
    bool operator()(const Px<_Tp, 3>* a, const Px<_Tp, 3>* b) const {
        // cv::Vec operator- uses saturate_cast<_Tp>(a - b), a no-op for int/float
        _Tp d0 = saturate_cast<_Tp>(a->v[0] - b->v[0]);
        _Tp d1 = saturate_cast<_Tp>(a->v[1] - b->v[1]);
        _Tp d2 = saturate_cast<_Tp>(a->v[2] - b->v[2]);
        return lo[0] <= d0 && d0 <= up[0] && lo[1] <= d1 && d1 <= up[1] && lo[2] <= d2 && d2 <= up[2];
    }
    _Tp lo[3], up[3];
};

// ------------------------------------------------------------------------------------
// Gradient flood fill (uses the mask; compares to neighbour or to the seed value)
// ------------------------------------------------------------------------------------
template <typename _Tp, class Diff>
void floodFillGrad_CnIR(Mat& image, Mat& msk, Point seed, _Tp newVal, uchar newMaskVal, Diff diff, Comp* region, int flags,
                        size_t reserve) {
    typedef uchar _MTp;
    std::ptrdiff_t step = (std::ptrdiff_t)image.step.p[0], maskStep = (std::ptrdiff_t)msk.step.p[0];
    uchar* pImage = image.ptr();
    _Tp* img = (_Tp*)(pImage + step * seed.y);
    uchar* pMask = msk.ptr() + maskStep + sizeof(_MTp);
    _MTp* mask = (_MTp*)(pMask + maskStep * seed.y);
    int i, L, R;
    int area = 0;
    int XMin, XMax, YMin = seed.y, YMax = seed.y;
    int _8_connectivity = (flags & 255) == 8;
    int fixedRange = flags & FLOODFILL_FIXED_RANGE;
    int fillImage = (flags & FLOODFILL_MASK_ONLY) == 0;
    SegStack st(reserve);

    L = R = seed.x;
    if (mask[L]) return;

    mask[L] = newMaskVal;
    _Tp val0 = img[L];

    if (fixedRange) {
        while (!mask[R + 1] && diff(img + (R + 1), &val0)) mask[++R] = newMaskVal;
        while (!mask[L - 1] && diff(img + (L - 1), &val0)) mask[--L] = newMaskVal;
    } else {
        while (!mask[R + 1] && diff(img + (R + 1), img + R)) mask[++R] = newMaskVal;
        while (!mask[L - 1] && diff(img + (L - 1), img + L)) mask[--L] = newMaskVal;
    }

    XMax = R;
    XMin = L;

    st.push(seed.y, L, R, R + 1, R, UP);

    while (!st.empty()) {
        int k, YC, PL, PR, dir;
        st.pop(YC, L, R, PL, PR, dir);

        int data[][3] = {{-dir, L - _8_connectivity, R + _8_connectivity},
                         {dir, L - _8_connectivity, PL - 1},
                         {dir, PR + 1, R + _8_connectivity}};

        unsigned length = (unsigned)(R - L);

        if (region) {
            area += (int)length + 1;
            if (XMax < R) XMax = R;
            if (XMin > L) XMin = L;
            if (YMax < YC) YMax = YC;
            if (YMin > YC) YMin = YC;
        }

        for (k = 0; k < 3; k++) {
            dir = data[k][0];
            img = (_Tp*)(pImage + (YC + dir) * step);
            _Tp* img1 = (_Tp*)(pImage + YC * step);
            mask = (_MTp*)(pMask + (YC + dir) * maskStep);
            int left = data[k][1];
            int right = data[k][2];

            if (fixedRange) {
                for (i = left; i <= right; i++) {
                    if (!mask[i] && diff(img + i, &val0)) {
                        int j = i;
                        mask[i] = newMaskVal;
                        while (!mask[--j] && diff(img + j, &val0)) mask[j] = newMaskVal;
                        while (!mask[++i] && diff(img + i, &val0)) mask[i] = newMaskVal;
                        st.push(YC + dir, j + 1, i - 1, L, R, -dir);
                    }
                }
            } else if (!_8_connectivity) {
                for (i = left; i <= right; i++) {
                    if (!mask[i] && diff(img + i, img1 + i)) {
                        int j = i;
                        mask[i] = newMaskVal;
                        while (!mask[--j] && diff(img + j, img + (j + 1))) mask[j] = newMaskVal;
                        while (!mask[++i] && (diff(img + i, img + (i - 1)) || (diff(img + i, img1 + i) && i <= R)))
                            mask[i] = newMaskVal;
                        st.push(YC + dir, j + 1, i - 1, L, R, -dir);
                    }
                }
            } else {
                for (i = left; i <= right; i++) {
                    int idx;
                    _Tp val;
                    if (!mask[i] && (((val = img[i], (unsigned)(idx = i - L - 1) <= length) && diff(&val, img1 + (i - 1))) ||
                                     ((unsigned)(++idx) <= length && diff(&val, img1 + i)) ||
                                     ((unsigned)(++idx) <= length && diff(&val, img1 + (i + 1))))) {
                        int j = i;
                        mask[i] = newMaskVal;
                        while (!mask[--j] && diff(img + j, img + (j + 1))) mask[j] = newMaskVal;
                        while (!mask[++i] && ((val = img[i], diff(&val, img + (i - 1))) ||
                                              (((unsigned)(idx = i - L - 1) <= length && diff(&val, img1 + (i - 1)))) ||
                                              ((unsigned)(++idx) <= length && diff(&val, img1 + i)) ||
                                              ((unsigned)(++idx) <= length && diff(&val, img1 + (i + 1)))))
                            mask[i] = newMaskVal;
                        st.push(YC + dir, j + 1, i - 1, L, R, -dir);
                    }
                }
            }
        }

        img = (_Tp*)(pImage + YC * step);
        if (fillImage)
            for (i = L; i <= R; i++) img[i] = newVal;
    }

    if (region) {
        region->area = area;
        region->rect.x = XMin;
        region->rect.y = YMin;
        region->rect.width = XMax - XMin + 1;
        region->rect.height = YMax - YMin + 1;
    }
}

}  // namespace

int floodFill(InputOutputArray _image, InputOutputArray _mask, Point seedPoint, Scalar newVal, Rect* rect, Scalar loDiff,
              Scalar upDiff, int flags) {
    Comp comp;
    if (rect) *rect = Rect();

    union {
        uchar b[32];
        int i[8];
        float f[8];
        double d[4];
    } nv_buf;
    nv_buf.d[0] = nv_buf.d[1] = nv_buf.d[2] = nv_buf.d[3] = 0;

    Mat img = _image.getMat(), mask;
    Size size(img.cols, img.rows);
    int type = img.type();
    int depth = img.depth();
    int cn = img.channels();

    if (cn != 1 && cn != 3) CV_Error(Error::StsBadArg, "Number of channels in input image must be 1 or 3");

    const int connectivity = flags & 255;
    if (connectivity != 0 && connectivity != 4 && connectivity != 8)
        CV_Error(Error::StsBadFlag, "Connectivity must be 4, 0(=4) or 8");

    bool noUserMask = _mask.empty();
    if (noUserMask) {
        _mask.create(size.height + 2, size.width + 2, CV_8UC1);
        _mask.setTo(Scalar(0));
    }

    mask = _mask.getMat();
    CV_Assert(mask.type() == CV_8U);
    CV_Assert(mask.rows == size.height + 2);
    CV_Assert(mask.cols == size.width + 2);

    // copyMakeBorder(mask_inner, mask, 1,1,1,1, BORDER_ISOLATED|BORDER_CONSTANT, Scalar(1)):
    // the 1-pixel frame of the mask is set to 1 (this is visible to the caller, as in OpenCV).
    for (int x = 0; x < mask.cols; x++) {
        mask.ptr(0)[x] = 1;
        mask.ptr(mask.rows - 1)[x] = 1;
    }
    for (int y = 1; y < mask.rows - 1; y++) {
        mask.ptr(y)[0] = 1;
        mask.ptr(y)[mask.cols - 1] = 1;
    }

    bool is_simple = noUserMask && (flags & FLOODFILL_MASK_ONLY) == 0;

    for (int i = 0; i < cn; i++) {
        if (loDiff[i] < 0 || upDiff[i] < 0) CV_Error(Error::StsBadArg, "lo_diff and up_diff must be non-negative");
        is_simple = is_simple && std::fabs(loDiff[i]) < DBL_EPSILON && std::fabs(upDiff[i]) < DBL_EPSILON;
    }

    if ((unsigned)seedPoint.x >= (unsigned)size.width || (unsigned)seedPoint.y >= (unsigned)size.height)
        CV_Error(Error::StsOutOfRange, "Seed point is outside of image");

    scalarToRawData(newVal, &nv_buf, type, 0);
    size_t buffer_size = (size_t)std::max(size.width, size.height) * 2;

    if (is_simple) {
        size_t elem_size = img.elemSize();
        const uchar* seed_ptr = img.ptr(seedPoint.y) + elem_size * seedPoint.x;
        size_t k = 0;
        for (; k < elem_size; k++)
            if (seed_ptr[k] != nv_buf.b[k]) break;

        if (k != elem_size) {
            if (type == CV_8UC1)
                floodFill_CnIR<uchar>(img, seedPoint, nv_buf.b[0], &comp, flags, buffer_size);
            else if (type == CV_8UC3) {
                Px<uchar, 3> v = {{nv_buf.b[0], nv_buf.b[1], nv_buf.b[2]}};
                floodFill_CnIR<Px<uchar, 3>>(img, seedPoint, v, &comp, flags, buffer_size);
            } else if (type == CV_32SC1)
                floodFill_CnIR<int>(img, seedPoint, nv_buf.i[0], &comp, flags, buffer_size);
            else if (type == CV_32FC1)
                floodFill_CnIR<float>(img, seedPoint, nv_buf.f[0], &comp, flags, buffer_size);
            else if (type == CV_32SC3) {
                Px<int, 3> v = {{nv_buf.i[0], nv_buf.i[1], nv_buf.i[2]}};
                floodFill_CnIR<Px<int, 3>>(img, seedPoint, v, &comp, flags, buffer_size);
            } else if (type == CV_32FC3) {
                Px<float, 3> v = {{nv_buf.f[0], nv_buf.f[1], nv_buf.f[2]}};
                floodFill_CnIR<Px<float, 3>>(img, seedPoint, v, &comp, flags, buffer_size);
            } else
                CV_Error(Error::StsUnsupportedFormat, "");
            if (rect) *rect = comp.rect;
            return comp.area;
        }
    }

    uchar ldb[3] = {0, 0, 0}, udb[3] = {0, 0, 0};
    int ldi[3] = {0, 0, 0}, udi[3] = {0, 0, 0};
    float ldf[3] = {0, 0, 0}, udf[3] = {0, 0, 0};
    if (depth == CV_8U)
        for (int i = 0; i < cn; i++) {
            ldb[i] = saturate_cast<uchar>(cvFloor(loDiff[i]));
            udb[i] = saturate_cast<uchar>(cvFloor(upDiff[i]));
        }
    else if (depth == CV_32S)
        for (int i = 0; i < cn; i++) {
            ldi[i] = cvFloor(loDiff[i]);
            udi[i] = cvFloor(upDiff[i]);
        }
    else if (depth == CV_32F)
        for (int i = 0; i < cn; i++) {
            ldf[i] = (float)loDiff[i];
            udf[i] = (float)upDiff[i];
        }
    else
        CV_Error(Error::StsUnsupportedFormat, "");

    uchar newMaskVal = (uchar)((flags & 0xff00) == 0 ? 1 : ((flags >> 8) & 255));

    if (type == CV_8UC1)
        floodFillGrad_CnIR<uchar, Diff8uC1>(img, mask, seedPoint, nv_buf.b[0], newMaskVal, Diff8uC1(ldb[0], udb[0]), &comp, flags,
                                            buffer_size);
    else if (type == CV_8UC3) {
        Px<uchar, 3> v = {{nv_buf.b[0], nv_buf.b[1], nv_buf.b[2]}};
        floodFillGrad_CnIR<Px<uchar, 3>, Diff8uC3>(img, mask, seedPoint, v, newMaskVal, Diff8uC3(ldb, udb), &comp, flags,
                                                   buffer_size);
    } else if (type == CV_32SC1)
        floodFillGrad_CnIR<int, DiffC1<int>>(img, mask, seedPoint, nv_buf.i[0], newMaskVal, DiffC1<int>(ldi[0], udi[0]), &comp,
                                             flags, buffer_size);
    else if (type == CV_32SC3) {
        Px<int, 3> v = {{nv_buf.i[0], nv_buf.i[1], nv_buf.i[2]}};
        floodFillGrad_CnIR<Px<int, 3>, DiffC3<int>>(img, mask, seedPoint, v, newMaskVal, DiffC3<int>(ldi, udi), &comp, flags,
                                                    buffer_size);
    } else if (type == CV_32FC1)
        floodFillGrad_CnIR<float, DiffC1<float>>(img, mask, seedPoint, nv_buf.f[0], newMaskVal, DiffC1<float>(ldf[0], udf[0]),
                                                 &comp, flags, buffer_size);
    else if (type == CV_32FC3) {
        Px<float, 3> v = {{nv_buf.f[0], nv_buf.f[1], nv_buf.f[2]}};
        floodFillGrad_CnIR<Px<float, 3>, DiffC3<float>>(img, mask, seedPoint, v, newMaskVal, DiffC3<float>(ldf, udf), &comp,
                                                        flags, buffer_size);
    } else
        CV_Error(Error::StsUnsupportedFormat, "");

    if (rect) *rect = comp.rect;
    return comp.area;
}

int floodFill(InputOutputArray _image, Point seedPoint, Scalar newVal, Rect* rect, Scalar loDiff, Scalar upDiff, int flags) {
    Mat mask;
    return floodFill(_image, mask, seedPoint, newVal, rect, loDiff, upDiff, flags);
}

}  // namespace CVLITE_NAMESPACE
