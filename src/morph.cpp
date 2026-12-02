// cvlite morphology: getStructuringElement, dilate, erode.
// Port of OpenCV 4.14 modules/imgproc/src/morph.dispatch.cpp / morph.simd.hpp (Apache-2.0).
// Min/max are exact, so the only things that matter for bit-exactness are the
// structuring element, the anchor/iteration rewriting, and the border semantics
// (parent-ROI pixels, borderInterpolate, and the default border value).
#include "cvlite/imgproc.hpp"
#include "cvlite/detail_filter.hpp"

#include <limits>

namespace CVLITE_NAMESPACE {

namespace {

inline Point normalizeAnchor(Point anchor, Size ksize) {
    if (anchor.x == -1) anchor.x = ksize.width / 2;
    if (anchor.y == -1) anchor.y = ksize.height / 2;
    CV_Assert(0 <= anchor.x && anchor.x < ksize.width && 0 <= anchor.y && anchor.y < ksize.height);
    return anchor;
}

}  // namespace

Mat getStructuringElement(int shape, Size ksize, Point anchor) {
    int r = 0, c = 0;
    double inv_r2 = 0;
    CV_Assert(shape == MORPH_RECT || shape == MORPH_CROSS || shape == MORPH_ELLIPSE || shape == MORPH_DIAMOND);
    anchor = normalizeAnchor(anchor, ksize);
    if (ksize == Size(1, 1)) shape = MORPH_RECT;
    if (shape == MORPH_ELLIPSE) {
        r = ksize.height / 2;
        c = ksize.width / 2;
        inv_r2 = r ? 1. / ((double)r * r) : 0;
    } else if (shape == MORPH_DIAMOND) {
        r = ksize.height / 2;
        c = ksize.width / 2;
    }
    Mat elem(ksize, CV_8U);
    for (int i = 0; i < ksize.height; i++) {
        uchar* ptr = elem.ptr(i);
        int j1 = 0, j2 = 0;
        if (shape == MORPH_RECT || (shape == MORPH_CROSS && i == anchor.y))
            j2 = ksize.width;
        else if (shape == MORPH_CROSS)
            j1 = anchor.x, j2 = j1 + 1;
        else if (shape == MORPH_DIAMOND) {
            int dy = std::abs(i - r);
            if (dy <= r) {
                int dx = r - dy;
                j1 = std::max(c - dx, 0);
                j2 = std::min(c + dx + 1, ksize.width);
            }
        } else {
            int dy = i - r;
            if (std::abs(dy) <= r) {
                int dx = saturate_cast<int>(c * std::sqrt((r * r - dy * dy) * inv_r2));
                j1 = std::max(c - dx, 0);
                j2 = std::min(c + dx + 1, ksize.width);
            }
        }
        int j = 0;
        for (; j < j1; j++) ptr[j] = 0;
        for (; j < j2; j++) ptr[j] = 1;
        for (; j < ksize.width; j++) ptr[j] = 0;
    }
    return elem;
}

namespace {

template <typename T, bool IS_MAX> struct MorphOp {
    static inline T apply(T a, T b) { return IS_MAX ? std::max(a, b) : std::min(a, b); }
};

// One FilterEngine::apply of a morphology filter (row/column filter for rectangular
// elements, MorphFilter for general ones).  Min/max are exact, so the evaluation order
// does not matter: loops are written x-inner (vectorisable) and row blocks run in parallel.
template <typename T, bool IS_MAX>
static inline void morphAcc(T* D, const T* S, int n) {
    if (IS_MAX)
        for (int x = 0; x < n; x++) D[x] = std::max(D[x], S[x]);
    else
        for (int x = 0; x < n; x++) D[x] = std::min(D[x], S[x]);
}

template <typename T, bool IS_MAX>
static void morphApply(const Mat& src, Mat& dst, const Mat& kernel, Point anchor, int borderType, bool isolated,
                       const uchar* constPix) {
    Size ks(kernel.cols, kernel.rows);
    detail::BorderedSource bs(src, ks, anchor, borderType, isolated, constPix, &dst);
    const int width = src.cols, height = src.rows, cn = src.channels(), Wn = width * cn;
    const int W1 = width + ks.width - 1;
    const int kh = ks.height, kw = ks.width;
    // kernel coordinates (MorphFilter) / rectangular test (MorphRowFilter + MorphColumnFilter)
    std::vector<Point> coords;
    bool rect = true;
    for (int i = 0; i < kernel.rows; i++)
        for (int j = 0; j < kernel.cols; j++) {
            if (kernel.at<uchar>(i, j)) coords.push_back(Point(j, i));
            else rect = false;
        }
    int minRows = std::max(8, (int)(65536 / std::max(1, Wn)));
    detail::parallelFor(0, height, minRows, [&](int y0, int y1) {
        std::vector<T> ring((size_t)kh * W1 * cn);
        std::vector<T> rowRes((size_t)kh * Wn);
        auto padded = [&](int vy) { return &ring[(size_t)((vy - y0) % kh) * W1 * cn]; };
        auto rowr = [&](int vy) { return &rowRes[(size_t)((vy - y0) % kh) * Wn]; };
        for (int vy = y0; vy < y1 + kh - 1; vy++) {
            T* P = padded(vy);
            bs.row(vy, (uchar*)P);
            if (rect) {
                T* R = rowr(vy);
                std::copy(P, P + Wn, R);
                for (int k = 1; k < kw; k++) morphAcc<T, IS_MAX>(R, P + k * cn, Wn);
            }
            if (vy - y0 < kh - 1) continue;
            int y = vy - (kh - 1);
            T* D = dst.ptr<T>(y);
            if (rect) {
                const T* R0 = rowr(y);
                std::copy(R0, R0 + Wn, D);
                for (int k = 1; k < kh; k++) morphAcc<T, IS_MAX>(D, rowr(y + k), Wn);
            } else if (coords.empty()) {
                // empty element: OpenCV's MorphFilter leaves the initial value (min/max of nothing)
                for (int x = 0; x < Wn; x++) D[x] = IS_MAX ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max();
            } else {
                const T* S0 = padded(y + coords[0].y) + coords[0].x * cn;
                std::copy(S0, S0 + Wn, D);
                for (size_t k = 1; k < coords.size(); k++) morphAcc<T, IS_MAX>(D, padded(y + coords[k].y) + coords[k].x * cn, Wn);
            }
        }
    });
}

static void morphOp(int op, InputArray _src, OutputArray _dst, InputArray _kernel, Point anchor, int iterations, int borderType,
                    const Scalar& borderValue) {
    CV_Assert(!_src.empty());
    Mat kernel = _kernel.getMat();
    Size ksize = !kernel.empty() ? Size(kernel.cols, kernel.rows) : Size(3, 3);
    anchor = normalizeAnchor(anchor, ksize);
    if (iterations == 0 || kernel.rows * kernel.cols == 1) {
        _src.copyTo(_dst);
        return;
    }
    if (kernel.empty()) {
        kernel = getStructuringElement(MORPH_RECT, Size(1 + iterations * 2, 1 + iterations * 2));
        anchor = Point(iterations, iterations);
        iterations = 1;
    } else if (iterations > 1 && countNonZero(kernel) == kernel.rows * kernel.cols) {
        anchor = Point(anchor.x * iterations, anchor.y * iterations);
        kernel = getStructuringElement(
            MORPH_RECT, Size(ksize.width + (iterations - 1) * (ksize.width - 1), ksize.height + (iterations - 1) * (ksize.height - 1)), anchor);
        iterations = 1;
    }
    if (kernel.type() != CV_8U) {
        Mat k8;
        kernel.convertTo(k8, CV_8U);
        kernel = k8;
    }
    Mat src = _src.getMat();
    _dst.create(src.rows, src.cols, src.type());
    Mat dst = _dst.getMat();
    bool isolated = (borderType & BORDER_ISOLATED) != 0;
    borderType &= ~BORDER_ISOLATED;

    int depth = src.depth(), type = src.type();
    CV_Assert(depth == CV_8U || depth == CV_16U || depth == CV_16S || depth == CV_32F || depth == CV_64F);
    // FilterEngine::init asserts columnBorderType != BORDER_WRAP (also for morphology)
    CV_Assert(borderType != BORDER_WRAP);
    // createMorphologyFilter: default border value
    Scalar bv = borderValue;
    if (borderType == BORDER_CONSTANT && bv == morphologyDefaultBorderValue()) {
        if (op == MORPH_ERODE)
            bv = Scalar::all(depth == CV_8U ? (double)UCHAR_MAX : depth == CV_16U ? (double)USHRT_MAX : depth == CV_16S ? (double)SHRT_MAX
                             : depth == CV_32F ? (double)FLT_MAX : DBL_MAX);
        else
            bv = Scalar::all(depth == CV_8U || depth == CV_16U ? 0. : depth == CV_16S ? (double)SHRT_MIN : depth == CV_32F ? (double)-FLT_MAX : -DBL_MAX);
    }
    uchar constPix[64] = {0};
    if (borderType == BORDER_CONSTANT) {
        // FilterEngine::init: scalarToRawData(borderValue, buf, CV_MAKETYPE(depth, min(cn, 4)), cn)
        int cn = src.channels();
        std::vector<uchar> tmp((size_t)CV_ELEM_SIZE1(depth) * std::max(cn, 4) + 64);
        scalarToRawData(bv, tmp.data(), CV_MAKETYPE(depth, std::min(cn, 4)), cn);
        CV_Assert(src.elemSize() <= sizeof(constPix));
        std::memcpy(constPix, tmp.data(), src.elemSize());
    }
    (void)type;
    auto run = [&](const Mat& s, Mat& d, bool iso) {
        bool isMax = op == MORPH_DILATE;
        switch (depth) {
        case CV_8U: isMax ? morphApply<uchar, true>(s, d, kernel, anchor, borderType, iso, constPix) : morphApply<uchar, false>(s, d, kernel, anchor, borderType, iso, constPix); break;
        case CV_16U: isMax ? morphApply<ushort, true>(s, d, kernel, anchor, borderType, iso, constPix) : morphApply<ushort, false>(s, d, kernel, anchor, borderType, iso, constPix); break;
        case CV_16S: isMax ? morphApply<short, true>(s, d, kernel, anchor, borderType, iso, constPix) : morphApply<short, false>(s, d, kernel, anchor, borderType, iso, constPix); break;
        case CV_32F: isMax ? morphApply<float, true>(s, d, kernel, anchor, borderType, iso, constPix) : morphApply<float, false>(s, d, kernel, anchor, borderType, iso, constPix); break;
        case CV_64F: isMax ? morphApply<double, true>(s, d, kernel, anchor, borderType, iso, constPix) : morphApply<double, false>(s, d, kernel, anchor, borderType, iso, constPix); break;
        }
    };
    run(src, dst, isolated);
    // further iterations work in place on dst, using dst's own parent for the border
    for (int i = 1; i < iterations; i++) run(dst, dst, isolated);
}

}  // namespace

void erode(InputArray src, OutputArray dst, InputArray kernel, Point anchor, int iterations, int borderType, const Scalar& borderValue) {
    morphOp(MORPH_ERODE, src, dst, kernel, anchor, iterations, borderType, borderValue);
}

void dilate(InputArray src, OutputArray dst, InputArray kernel, Point anchor, int iterations, int borderType, const Scalar& borderValue) {
    morphOp(MORPH_DILATE, src, dst, kernel, anchor, iterations, borderType, borderValue);
}

}  // namespace CVLITE_NAMESPACE
