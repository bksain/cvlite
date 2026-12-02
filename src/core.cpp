// cvlite core: Mat, InputArray proxies, copy/convert/set, bitwise and basic arithmetic.
// Semantics follow OpenCV 4.14 modules/core (Apache-2.0).
#include "cvlite/core.hpp"
#include "cvlite/private.hpp"

#include <cstdio>
#include <iomanip>
#include <sstream>

namespace CVLITE_NAMESPACE {

void error(int code, const std::string& err, const char* func, const char* file, int line) {
    throw Exception(code, err, func ? func : "", file ? file : "", line);
}

int borderInterpolate(int p, int len, int borderType) {
    if ((unsigned)p < (unsigned)len)
        ;
    else if (borderType == BORDER_REPLICATE)
        p = p < 0 ? 0 : len - 1;
    else if (borderType == BORDER_REFLECT || borderType == BORDER_REFLECT_101) {
        int delta = borderType == BORDER_REFLECT_101;
        if (len == 1) return 0;
        do {
            if (p < 0)
                p = -p - 1 + delta;
            else
                p = len - 1 - (p - len) - delta;
        } while ((unsigned)p >= (unsigned)len);
    } else if (borderType == BORDER_WRAP) {
        CV_Assert(len > 0);
        if (p < 0) p -= ((p - len + 1) / len) * len;
        if (p >= len) p %= len;
    } else if (borderType == BORDER_CONSTANT)
        p = -1;
    else
        CV_Error(Error::StsBadArg, "Unknown/unsupported border type");
    return p;
}

// =====================================================================================
// Mat
// =====================================================================================
static uchar* allocAligned(size_t sz, std::shared_ptr<uchar>& owner) {
    // 64-byte alignment like cv::fastMalloc (CV_MALLOC_ALIGN = 64)
    void* p = nullptr;
    size_t asz = ((sz + 63) / 64) * 64;
    if (asz == 0) asz = 64;
#if defined(_MSC_VER)
    p = _aligned_malloc(asz, 64);
    if (!p) CV_Error(Error::StsNoMem, "Failed to allocate memory");
    owner = std::shared_ptr<uchar>((uchar*)p, [](uchar* q) { _aligned_free(q); });
#else
    if (posix_memalign(&p, 64, asz) != 0 || !p) CV_Error(Error::StsNoMem, "Failed to allocate memory");
    owner = std::shared_ptr<uchar>((uchar*)p, [](uchar* q) { free(q); });
#endif
    return (uchar*)p;
}

void Mat::initEmpty() {
    flags = MAGIC_VAL;
    dims = rows = cols = 0;
    data = nullptr;
    datastart = dataend = datalimit = nullptr;
    u.reset();
    step.p[0] = step.p[1] = 0;
}

void Mat::updateContinuityFlag() {
    bool cont = rows <= 1 || step.p[0] == (size_t)cols * elemSize();
    if (cont) flags |= CONTINUOUS_FLAG;
    else flags &= ~CONTINUOUS_FLAG;
}

void Mat::copyHeader(const Mat& m) {
    flags = m.flags;
    dims = m.dims;
    rows = m.rows;
    cols = m.cols;
    data = m.data;
    datastart = m.datastart;
    dataend = m.dataend;
    datalimit = m.datalimit;
    u = m.u;
    step.p[0] = m.step.p[0];
    step.p[1] = m.step.p[1];
}

Mat::Mat() : size(&rows) { initEmpty(); }
Mat::Mat(int _rows, int _cols, int _type) : size(&rows) { initEmpty(); create(_rows, _cols, _type); }
Mat::Mat(Size _sz, int _type) : size(&rows) { initEmpty(); create(_sz.height, _sz.width, _type); }
Mat::Mat(int _rows, int _cols, int _type, const Scalar& s) : size(&rows) {
    initEmpty();
    create(_rows, _cols, _type);
    *this = s;
}
Mat::Mat(Size _sz, int _type, const Scalar& s) : size(&rows) {
    initEmpty();
    create(_sz.height, _sz.width, _type);
    *this = s;
}
Mat::Mat(int _rows, int _cols, int _type, void* _data, size_t _step) : size(&rows) {
    initEmpty();
    _type = CV_MAT_TYPE(_type);
    flags = MAGIC_VAL | _type;
    dims = 2;
    rows = _rows;
    cols = _cols;
    data = (uchar*)_data;
    datastart = data;
    size_t esz = CV_ELEM_SIZE(_type), esz1 = CV_ELEM_SIZE1(_type);
    size_t minstep = cols * esz;
    if (_step == AUTO_STEP) {
        _step = minstep;
    } else {
        CV_Assert(_step >= minstep);
        if (_step % esz1 != 0) CV_Error(Error::StsBadArg, "Step must be a multiple of esz1");
    }
    step.p[0] = _step;
    step.p[1] = esz;
    datalimit = datastart + _step * rows;
    dataend = datalimit - _step + minstep;
    updateContinuityFlag();
}
Mat::Mat(Size _sz, int _type, void* _data, size_t _step) : Mat(_sz.height, _sz.width, _type, _data, _step) {}

Mat::Mat(const Mat& m) : size(&rows) { copyHeader(m); }
Mat::Mat(Mat&& m) noexcept : size(&rows) {
    copyHeader(m);
    m.initEmpty();
}

Mat::Mat(const Mat& m, const Range& _rowRange, const Range& _colRange) : size(&rows) {
    initEmpty();
    CV_Assert(m.dims <= 2);
    copyHeader(m);
    Range rr = _rowRange, cr = _colRange;
    if (rr != Range::all() && rr != Range(0, rows)) {
        CV_Assert(0 <= rr.start && rr.start <= rr.end && rr.end <= m.rows);
        rows = rr.size();
        data += step.p[0] * rr.start;
        flags |= SUBMATRIX_FLAG;
    }
    if (cr != Range::all() && cr != Range(0, cols)) {
        CV_Assert(0 <= cr.start && cr.start <= cr.end && cr.end <= m.cols);
        cols = cr.size();
        data += cr.start * elemSize();
        flags |= SUBMATRIX_FLAG;
    }
    updateContinuityFlag();
    if (rows <= 0 || cols <= 0) {
        rows = cols = 0;
        release();
    }
}

Mat::Mat(const Mat& m, const Rect& roi) : size(&rows) {
    initEmpty();
    CV_Assert(m.dims <= 2);
    copyHeader(m);
    rows = roi.height;
    cols = roi.width;
    data = m.data + roi.y * step.p[0];
    size_t esz = CV_ELEM_SIZE(flags);
    data += roi.x * esz;
    CV_Assert(0 <= roi.x && 0 <= roi.width && roi.x + roi.width <= m.cols && 0 <= roi.y && 0 <= roi.height &&
              roi.y + roi.height <= m.rows);
    if (roi.width < m.cols || roi.height < m.rows) flags |= SUBMATRIX_FLAG;
    updateContinuityFlag();
    if (rows <= 0 || cols <= 0) {
        rows = cols = 0;
        release();
    }
}


Mat::~Mat() {}

Mat& Mat::operator=(const Mat& m) {
    if (this != &m) copyHeader(m);
    return *this;
}
Mat& Mat::operator=(Mat&& m) noexcept {
    if (this != &m) {
        copyHeader(m);
        m.initEmpty();
    }
    return *this;
}
Mat& Mat::operator=(const Scalar& s) {
    setTo(s);
    return *this;
}
Mat& Mat::operator=(const MatExpr& e) {
    // OpenCV: e.op->assign(e, *this) -> create() reuses the buffer if size/type match.
    if (e.a.data == data && e.a.rows == rows && e.a.cols == cols && e.a.type() == type() && e.a.step.p[0] == step.p[0])
        return *this;
    if (e.a.empty()) {
        release();
        return *this;
    }
    e.a.copyTo(*this);
    return *this;
}

void Mat::create(int _rows, int _cols, int _type) {
    _type &= TYPE_MASK;
    if (data && dims <= 2 && _rows == rows && _cols == cols && _type == type()) return;
    CV_Assert(_rows >= 0 && _cols >= 0);
    release();
    flags = MAGIC_VAL | _type | CONTINUOUS_FLAG;
    dims = 2;
    rows = _rows;
    cols = _cols;
    size_t esz = CV_ELEM_SIZE(_type);
    step.p[1] = esz;
    step.p[0] = esz * cols;
    if (rows * (size_t)cols > 0) {
        size_t total = step.p[0] * rows;
        data = allocAligned(total, u);
        datastart = data;
        datalimit = datastart + total;
        dataend = datalimit;
    }
}

void Mat::release() {
    u.reset();
    data = nullptr;
    datastart = dataend = datalimit = nullptr;
    rows = cols = 0;
    // keep the type bits (OpenCV keeps them too)
    flags = MAGIC_VAL | (flags & TYPE_MASK);
    step.p[0] = step.p[1] = 0;
}

void Mat::locateROI(Size& wholeSize, Point& ofs) const {
    CV_Assert(dims <= 2 && step.p[0] > 0);
    size_t esz = elemSize(), minstep;
    ptrdiff_t delta1 = data - datastart, delta2 = dataend - datastart;
    if (delta1 == 0)
        ofs.x = ofs.y = 0;
    else {
        ofs.y = (int)(delta1 / step.p[0]);
        ofs.x = (int)((delta1 - step.p[0] * ofs.y) / esz);
    }
    minstep = (ofs.x + cols) * esz;
    wholeSize.height = (int)((delta2 - minstep) / step.p[0] + 1);
    wholeSize.height = std::max(wholeSize.height, ofs.y + rows);
    wholeSize.width = (int)((delta2 - step.p[0] * (wholeSize.height - 1)) / esz);
    wholeSize.width = std::max(wholeSize.width, ofs.x + cols);
}

Mat& Mat::adjustROI(int dtop, int dbottom, int dleft, int dright) {
    CV_Assert(dims <= 2 && step.p[0] > 0);
    Size wholeSize;
    Point ofs;
    size_t esz = elemSize();
    locateROI(wholeSize, ofs);
    int row1 = std::min(std::max(ofs.y - dtop, 0), wholeSize.height), row2 = std::max(0, std::min(ofs.y + rows + dbottom, wholeSize.height));
    int col1 = std::min(std::max(ofs.x - dleft, 0), wholeSize.width), col2 = std::max(0, std::min(ofs.x + cols + dright, wholeSize.width));
    if (row1 > row2) std::swap(row1, row2);
    if (col1 > col2) std::swap(col1, col2);
    data += (row1 - ofs.y) * (std::ptrdiff_t)step.p[0] + (col1 - ofs.x) * (std::ptrdiff_t)esz;
    rows = row2 - row1;
    cols = col2 - col1;
    if (esz * cols == step.p[0] || rows == 1) flags |= CONTINUOUS_FLAG;
    else flags &= ~CONTINUOUS_FLAG;
    if (rows < wholeSize.height || cols < wholeSize.width) flags |= SUBMATRIX_FLAG;
    else flags &= ~SUBMATRIX_FLAG;
    return *this;
}

int Mat::checkVector(int _elemChannels, int _depth, bool _requireContinuous) const {
    return data && (depth() == _depth || _depth <= 0) && (isContinuous() || !_requireContinuous) &&
                   (dims == 2 && (((rows == 1 || cols == 1) && channels() == _elemChannels) ||
                                  (cols == _elemChannels && channels() == 1)))
               ? (int)(total() * channels() / _elemChannels)
               : -1;
}

Mat Mat::reshape(int new_cn, int new_rows) const {
    int cn = channels();
    Mat hdr = *this;
    if (new_cn == 0) new_cn = cn;
    int total_width = cols * cn;
    if ((new_cn > total_width || total_width % new_cn != 0) && new_rows == 0) new_rows = rows * total_width / new_cn;
    if (new_rows != 0 && new_rows != rows) {
        int total_size = total_width * rows;
        if (!isContinuous()) CV_Error(Error::StsBadArg, "The matrix is not continuous, thus its number of rows can not be changed");
        if ((unsigned)new_rows > (unsigned)total_size) CV_Error(Error::StsOutOfRange, "Bad new number of rows");
        total_width = total_size / new_rows;
        if (total_width * new_rows != total_size) CV_Error(Error::StsBadArg, "The total number of matrix elements is not divisible by the new number of rows");
        hdr.rows = new_rows;
        hdr.step.p[0] = total_width * elemSize1();
    }
    int new_width = total_width / new_cn;
    if (new_width * new_cn != total_width) CV_Error(Error::StsBadArg, "The total width is not divisible by the new number of channels");
    hdr.cols = new_width;
    hdr.flags = (hdr.flags & ~CV_MAT_CN_MASK) | ((new_cn - 1) << CV_CN_SHIFT);
    hdr.step.p[1] = CV_ELEM_SIZE(hdr.flags);
    return hdr;
}

Mat Mat::clone() const {
    Mat m;
    copyTo(m);
    return m;
}

// Copies rows; handles overlapping-free case only (like OpenCV).
static void copyRows(const Mat& src, Mat& dst) {
    size_t len = (size_t)src.cols * src.elemSize();
    if (src.isContinuous() && dst.isContinuous()) {
        if (src.data != dst.data) std::memcpy(dst.data, src.data, len * src.rows);
        return;
    }
    for (int y = 0; y < src.rows; y++)
        if (src.ptr(y) != dst.ptr(y)) std::memcpy(dst.ptr(y), src.ptr(y), len);
}

void Mat::copyTo(OutputArray _dst) const {
    if (empty()) {
        _dst.release();
        return;
    }
    if (_dst.kind() == _InputArray::MAT) {
        Mat& d = _dst.getMatRef();
        if (d.data == data && d.rows == rows && d.cols == cols && d.type() == type()) return;
    }
    Mat src = *this;  // keep the source buffer alive if dst gets reallocated
    _dst.create(rows, cols, type());
    Mat dst = _dst.getMat();
    if (src.data == dst.data) return;
    copyRows(src, dst);
}

// Masked element copy specialised on the element size (memory-bound, like OpenCV's copyMask).
template <size_t ESZ> static void maskedCopyT(const uchar* s, const uchar* m, uchar* d, int w) {
    for (int x = 0; x < w; x++)
        if (m[x]) std::memcpy(d + x * ESZ, s + x * ESZ, ESZ);
}
static void maskedCopyRow(const uchar* s, const uchar* m, uchar* d, int w, size_t esz) {
    switch (esz) {
    case 1:
        for (int x = 0; x < w; x++) d[x] = m[x] ? s[x] : d[x];
        break;
    case 2: maskedCopyT<2>(s, m, d, w); break;
    case 3: maskedCopyT<3>(s, m, d, w); break;
    case 4: maskedCopyT<4>(s, m, d, w); break;
    case 6: maskedCopyT<6>(s, m, d, w); break;
    case 8: maskedCopyT<8>(s, m, d, w); break;
    case 12: maskedCopyT<12>(s, m, d, w); break;
    case 16: maskedCopyT<16>(s, m, d, w); break;
    case 24: maskedCopyT<24>(s, m, d, w); break;
    case 32: maskedCopyT<32>(s, m, d, w); break;
    default:
        for (int x = 0; x < w; x++)
            if (m[x]) std::memcpy(d + x * esz, s + x * esz, esz);
    }
}

void Mat::copyTo(OutputArray _dst, InputArray _mask) const {
    Mat mask = _mask.getMat();
    if (!mask.data) {
        copyTo(_dst);
        return;
    }
    int cn = channels(), mcn = mask.channels();
    CV_Assert(mask.depth() == CV_8U && (mcn == 1 || mcn == cn));
    bool colorMask = mcn > 1;
    CV_Assert(sizeOf() == mask.sizeOf());
    Mat src = *this;
    Mat dst;
    {
        Mat dst0 = _dst.getMat();
        _dst.create(rows, cols, type());
        dst = _dst.getMat();
        if (dst.data != dst0.data) dst = Scalar(0);  // do not leave dst uninitialized
    }
    size_t esz = colorMask ? elemSize1() : elemSize();
    int w = colorMask ? cols * cn : cols;
    for (int y = 0; y < rows; y++) maskedCopyRow(src.ptr(y), mask.ptr(y), dst.ptr(y), w, esz);
}

void scalarToRawData(const Scalar& s, void* _buf, int type, int unroll_to) {
    int i, depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    CV_Assert(cn <= 4);
    switch (depth) {
    case CV_8U: { uchar* buf = (uchar*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<uchar>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_8S: { schar* buf = (schar*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<schar>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_16U: { ushort* buf = (ushort*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<ushort>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_16S: { short* buf = (short*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<short>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_32S: { int* buf = (int*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<int>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_32F: { float* buf = (float*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<float>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    case CV_64F: { double* buf = (double*)_buf; for (i = 0; i < cn; i++) buf[i] = saturate_cast<double>(s.val[i]); for (; i < unroll_to; i++) buf[i] = buf[i - cn]; } break;
    default: CV_Error(Error::StsUnsupportedFormat, "");
    }
}

// Reads a "scalar-like" InputArray (Scalar, double, Vec, 1x1..4x1 Mat) into a Scalar.
static Scalar inputToScalar(const Mat& v) {
    Scalar s;
    CV_Assert(v.total() * v.channels() <= 4);
    Mat d;
    v.convertTo(d, CV_64F);
    d = d.reshape(1, 1);
    for (int i = 0; i < d.cols; i++) s.val[i] = d.at<double>(0, i);
    return s;
}

Mat& Mat::setTo(InputArray _value, InputArray _mask) {
    if (empty()) return *this;
    Mat value = _value.getMat(), mask = _mask.getMat();
    int cn = channels();
    CV_Assert(value.total() * value.channels() == 1 || (int)(value.total() * value.channels()) == cn ||
              (value.total() * value.channels() == 4 && value.depth() == CV_64F));
    CV_Assert(mask.empty() || ((mask.type() == CV_8U || mask.type() == CV_8SC1 || mask.type() == CV_8UC(cn)) && mask.sizeOf() == sizeOf()));
    Scalar s = inputToScalar(value);
    if (value.total() * value.channels() == 1) s = Scalar::all(s.val[0]);
    size_t esz = elemSize();
    uchar scalar[64];
    scalarToRawData(s, scalar, type(), 0);
    bool colorMask = !mask.empty() && mask.channels() > 1;
    size_t esz1 = elemSize1();
    const size_t rowBytes = (size_t)cols * esz;
    bool uniformByte = true;  // pattern is one repeated byte -> memset
    for (size_t i = 1; i < esz; i++) uniformByte &= scalar[i] == scalar[0];
    std::vector<uchar> rowbuf;
    if (!uniformByte) {  // one full row of the pattern, built by doubling
        rowbuf.resize(rowBytes);
        std::memcpy(rowbuf.data(), scalar, esz);
        for (size_t filled = esz; filled < rowBytes;) {
            size_t n = std::min(filled, rowBytes - filled);
            std::memcpy(rowbuf.data() + filled, rowbuf.data(), n);
            filled += n;
        }
    }
    if (mask.empty()) {
        if (isContinuous() && uniformByte) {
            std::memset(data, scalar[0], rowBytes * rows);
        } else {
            for (int y = 0; y < rows; y++) {
                if (uniformByte) std::memset(ptr(y), scalar[0], rowBytes);
                else std::memcpy(ptr(y), rowbuf.data(), rowBytes);
            }
        }
    } else if (!colorMask) {
        if (uniformByte) {  // maskedCopyRow needs a source row
            rowbuf.assign(rowBytes, scalar[0]);
        }
        for (int y = 0; y < rows; y++) maskedCopyRow(rowbuf.data(), mask.ptr(y), ptr(y), cols, esz);
    } else {
        int cn = channels();
        for (int y = 0; y < rows; y++) {
            uchar* d = ptr(y);
            const uchar* m = mask.ptr(y);
            for (int x = 0; x < cols * cn; x++)
                if (m[x]) std::memcpy(d + x * esz1, scalar + (x % cn) * esz1, esz1);
        }
    }
    return *this;
}

// ---------------------------------------------------------------------------------
// convertTo: no-scale path = exact saturate_cast; scale path mirrors
// convert_scale.simd.hpp (float work type for <=32F, double for 64F/32S outputs,
// SIMD part uses fused multiply-add on FMA-capable targets).
// ---------------------------------------------------------------------------------
namespace {
template <typename S, typename D> void cvtNoScale(const Mat& src, Mat& dst, int width, int height, bool cont) {
    for (int y = 0; y < height; y++) {
        const S* s = cont ? (const S*)src.data : src.ptr<S>(y);
        D* d = cont ? (D*)dst.data : dst.ptr<D>(y);
        for (int x = 0; x < width; x++) d[x] = saturate_cast<D>(s[x]);
    }
}

template <typename S> inline float toWorkF(S v) { return (float)v; }

// WT = float: vector lanes do fma(float(src), a, b) in float; scalar tail is the plain C++ expression.
template <typename S, typename D>
void cvtScaleF(const Mat& src, Mat& dst, int width, int height, bool cont, float a, float b) {
    const int VECSZ = detail::kSimdLanesF32 * 2;
    for (int y = 0; y < height; y++) {
        const S* s = cont ? (const S*)src.data : src.ptr<S>(y);
        D* d = cont ? (D*)dst.data : dst.ptr<D>(y);
        int j = 0;
        for (; j < width; j += VECSZ) {
            if (j > width - VECSZ) {
                if (j == 0 || (const void*)s == (const void*)d) break;
                j = width - VECSZ;
            }
            for (int k = 0; k < VECSZ; k++) d[j + k] = saturate_cast<D>(detail::simd_fma(toWorkF(s[j + k]), a, b));
        }
        for (; j < width; j++) d[j] = saturate_cast<D>(detail::scalar_madd(s[j], a, b));
    }
}
template <typename S, typename D>
void cvtScaleD(const Mat& src, Mat& dst, int width, int height, bool cont, double a, double b) {
    const int VECSZ = detail::kSimdLanesF64 * 2;
    for (int y = 0; y < height; y++) {
        const S* s = cont ? (const S*)src.data : src.ptr<S>(y);
        D* d = cont ? (D*)dst.data : dst.ptr<D>(y);
        int j = 0;
        for (; j < width; j += VECSZ) {
            if (j > width - VECSZ) {
                if (j == 0 || (const void*)s == (const void*)d) break;
                j = width - VECSZ;
            }
            for (int k = 0; k < VECSZ; k++) d[j + k] = saturate_cast<D>(detail::simd_fma((double)s[j + k], a, b));
        }
        for (; j < width; j++) d[j] = saturate_cast<D>(detail::scalar_madd(s[j], a, b));
    }
}

template <typename S> void cvtNoScaleFrom(const Mat& src, Mat& dst, int ddepth, int w, int h, bool c) {
    switch (ddepth) {
    case CV_8U: cvtNoScale<S, uchar>(src, dst, w, h, c); break;
    case CV_8S: cvtNoScale<S, schar>(src, dst, w, h, c); break;
    case CV_16U: cvtNoScale<S, ushort>(src, dst, w, h, c); break;
    case CV_16S: cvtNoScale<S, short>(src, dst, w, h, c); break;
    case CV_32S: cvtNoScale<S, int>(src, dst, w, h, c); break;
    case CV_32F: cvtNoScale<S, float>(src, dst, w, h, c); break;
    case CV_64F: cvtNoScale<S, double>(src, dst, w, h, c); break;
    default: CV_Error(Error::StsUnsupportedFormat, "convertTo: unsupported depth");
    }
}
template <typename S> void cvtScaleFrom(const Mat& src, Mat& dst, int ddepth, int w, int h, bool c, double alpha, double beta) {
    // Work type selection from convert_scale.simd.hpp DEF_CVT_SCALE_FUNC table.
    const int sdepth = DataType<S>::depth;
    switch (ddepth) {
    case CV_8U: cvtScaleF<S, uchar>(src, dst, w, h, c, (float)alpha, (float)beta); break;
    case CV_8S: cvtScaleF<S, schar>(src, dst, w, h, c, (float)alpha, (float)beta); break;
    case CV_16U: cvtScaleF<S, ushort>(src, dst, w, h, c, (float)alpha, (float)beta); break;
    case CV_16S: cvtScaleF<S, short>(src, dst, w, h, c, (float)alpha, (float)beta); break;
    case CV_32S:
        if (sdepth == CV_32S || sdepth == CV_64F) cvtScaleD<S, int>(src, dst, w, h, c, alpha, beta);
        else cvtScaleF<S, int>(src, dst, w, h, c, (float)alpha, (float)beta);
        break;
    case CV_32F:
        if (sdepth == CV_64F) cvtScaleD<S, float>(src, dst, w, h, c, alpha, beta);
        else cvtScaleF<S, float>(src, dst, w, h, c, (float)alpha, (float)beta);
        break;
    case CV_64F: cvtScaleD<S, double>(src, dst, w, h, c, alpha, beta); break;
    default: CV_Error(Error::StsUnsupportedFormat, "convertTo: unsupported depth");
    }
}
}  // namespace

void Mat::convertTo(OutputArray _dst, int _type, double alpha, double beta) const {
    if (empty()) {
        _dst.release();
        return;
    }
    bool noScale = std::fabs(alpha - 1) < DBL_EPSILON && std::fabs(beta) < DBL_EPSILON;
    if (_type < 0)
        _type = _dst.fixedType() ? _dst.type() : type();
    else
        _type = CV_MAKETYPE(CV_MAT_DEPTH(_type), channels());
    int sdepth = depth(), ddepth = CV_MAT_DEPTH(_type);
    if (sdepth == ddepth && noScale) {
        copyTo(_dst);
        return;
    }
    Mat src = *this;
    _dst.create(rows, cols, _type);
    Mat dst = _dst.getMat();
    int cn = channels();
    bool cont = src.isContinuous() && dst.isContinuous();
    int w = cont ? (int)(total() * cn) : cols * cn, h = cont ? 1 : rows;
    if (noScale) {
        switch (sdepth) {
        case CV_8U: cvtNoScaleFrom<uchar>(src, dst, ddepth, w, h, cont); break;
        case CV_8S: cvtNoScaleFrom<schar>(src, dst, ddepth, w, h, cont); break;
        case CV_16U: cvtNoScaleFrom<ushort>(src, dst, ddepth, w, h, cont); break;
        case CV_16S: cvtNoScaleFrom<short>(src, dst, ddepth, w, h, cont); break;
        case CV_32S: cvtNoScaleFrom<int>(src, dst, ddepth, w, h, cont); break;
        case CV_32F: cvtNoScaleFrom<float>(src, dst, ddepth, w, h, cont); break;
        case CV_64F: cvtNoScaleFrom<double>(src, dst, ddepth, w, h, cont); break;
        default: CV_Error(Error::StsUnsupportedFormat, "convertTo: unsupported depth");
        }
    } else {
        switch (sdepth) {
        case CV_8U: cvtScaleFrom<uchar>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_8S: cvtScaleFrom<schar>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_16U: cvtScaleFrom<ushort>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_16S: cvtScaleFrom<short>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_32S: cvtScaleFrom<int>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_32F: cvtScaleFrom<float>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        case CV_64F: cvtScaleFrom<double>(src, dst, ddepth, w, h, cont, alpha, beta); break;
        default: CV_Error(Error::StsUnsupportedFormat, "convertTo: unsupported depth");
        }
    }
}

// ---------------------------------------------------------------------------------
// Static initializers
// ---------------------------------------------------------------------------------
MatExpr Mat::zeros(int r, int c, int type) { return MatExpr(Mat(r, c, type, Scalar(0))); }
MatExpr Mat::zeros(Size s, int type) { return zeros(s.height, s.width, type); }
MatExpr Mat::ones(int r, int c, int type) {
    // MatOp_Initializer with alpha=1 -> m = Scalar(1) (only the first channel is 1, like OpenCV)
    return MatExpr(Mat(r, c, type, Scalar(1)));
}
MatExpr Mat::ones(Size s, int type) { return ones(s.height, s.width, type); }
MatExpr Mat::eye(int r, int c, int type) {
    Mat m(r, c, type, Scalar(0));
    setIdentity(m, Scalar(1));
    return MatExpr(m);
}
MatExpr Mat::eye(Size s, int type) { return eye(s.height, s.width, type); }

void setIdentity(InputOutputArray _m, const Scalar& s) {
    Mat m = _m.getMat();
    int rows = m.rows, cols = m.cols, type = m.type();
    if (type == CV_32FC1) {
        float val = (float)s[0];
        for (int i = 0; i < rows; i++) {
            float* d = m.ptr<float>(i);
            for (int j = 0; j < cols; j++) d[j] = 0;
            if (i < cols) d[i] = val;
        }
    } else if (type == CV_64FC1) {
        double val = s[0];
        for (int i = 0; i < rows; i++) {
            double* d = m.ptr<double>(i);
            for (int j = 0; j < cols; j++) d[j] = 0;
            if (i < cols) d[i] = val;
        }
    } else {
        m = Scalar(0);
        uchar buf[64];
        scalarToRawData(s, buf, type, 0);
        size_t esz = m.elemSize();
        for (int i = 0; i < std::min(rows, cols); i++) std::memcpy(m.ptr(i) + i * esz, buf, esz);
    }
}

// =====================================================================================
// InputArray / OutputArray
// =====================================================================================
Mat _InputArray::getMat(int i) const {
    int k = kind();
    if (k == MAT) return *(const Mat*)obj;
    if (k == STD_VECTOR_MAT) {
        const std::vector<Mat>& v = *(const std::vector<Mat>*)obj;
        CV_Assert(i >= 0 && i < (int)v.size());
        return v[i];
    }
    if (k == EXPR || k == MATX) return *tmp_;
    if (k == STD_VECTOR) {
        size_t n = vecSize_(obj);
        if (n == 0) return Mat();
        return Mat((int)n, 1, vecType_, vecData_(obj));
    }
    return Mat();
}

void _InputArray::getMatVector(std::vector<Mat>& mv) const {
    int k = kind();
    if (k == STD_VECTOR_MAT) { mv = *(const std::vector<Mat>*)obj; return; }
    if (k == NONE) { mv.clear(); return; }
    mv.assign(1, getMat());
}

Size _InputArray::size(int i) const {
    int k = kind();
    if (k == STD_VECTOR_MAT) {
        const std::vector<Mat>& v = *(const std::vector<Mat>*)obj;
        if (i < 0) return Size((int)v.size(), 1);
        return v[i].sizeOf();
    }
    if (k == MAT) return ((const Mat*)obj)->sizeOf();
    if (k == EXPR || k == MATX) return tmp_->sizeOf();
    if (k == STD_VECTOR) return Size((int)vecSize_(obj), 1);
    return Size();
}

int _InputArray::type(int i) const {
    int k = kind();
    if (k == STD_VECTOR_MAT) {
        const std::vector<Mat>& v = *(const std::vector<Mat>*)obj;
        if (v.empty()) return -1;
        return v[i >= 0 ? i : 0].type();
    }
    if (k == MAT) return ((const Mat*)obj)->type();
    if (k == EXPR || k == MATX) return tmp_->type();
    if (k == STD_VECTOR) return vecType_;
    return -1;
}

bool _InputArray::empty() const {
    int k = kind();
    if (k == NONE) return true;
    if (k == MAT) return ((const Mat*)obj)->empty();
    if (k == EXPR || k == MATX) return tmp_->empty();
    if (k == STD_VECTOR) return vecSize_(obj) == 0;
    if (k == STD_VECTOR_MAT) return ((const std::vector<Mat>*)obj)->empty();
    return true;
}

void _InputArray::copyTo(const _OutputArray& arr) const {
    int k = kind();
    if (k == NONE) arr.release();
    else getMat().copyTo(arr);
}
void _InputArray::copyTo(const _OutputArray& arr, const _InputArray& mask) const {
    int k = kind();
    if (k == NONE) arr.release();
    else getMat().copyTo(arr, mask);
}

Mat& _OutputArray::getMatRef(int i) const {
    if (kind() == STD_VECTOR_MAT) {
        std::vector<Mat>& v = *(std::vector<Mat>*)obj;
        CV_Assert(i >= 0 && i < (int)v.size());
        return v[i];
    }
    CV_Assert(kind() == MAT);
    return *(Mat*)obj;
}

void _OutputArray::create(Size sz, int mtype, int i, bool allowTransposed, int fixedDepthMask) const {
    create(sz.height, sz.width, mtype, i, allowTransposed, fixedDepthMask);
}

void _OutputArray::create(int rows, int cols, int mtype, int i, bool allowTransposed, int fixedDepthMask) const {
    int k = kind();
    mtype = CV_MAT_TYPE(mtype);
    if (k == STD_VECTOR_MAT) {
        std::vector<Mat>& v = *(std::vector<Mat>*)obj;
        if (i < 0) {
            CV_Assert(rows == 1 || cols == 1 || rows * cols == 0);
            v.resize((size_t)rows * cols);
            return;
        }
        CV_Assert(i < (int)v.size());
        v[i].create(rows, cols, mtype);
        return;
    }
    if (k == MAT) {
        Mat& m = *(Mat*)obj;
        if (allowTransposed && !m.empty() && m.rows == cols && m.cols == rows && m.type() == mtype && m.isContinuous()) return;
        if (fixedType()) {
            if (CV_MAT_CN(mtype) == m.channels() && ((1 << CV_MAT_TYPE(flags)) & fixedDepthMask) != 0)
                mtype = m.type();
            else
                CV_Assert(CV_MAT_TYPE(mtype) == m.type() || (CV_MAT_CN(mtype) == m.channels() && CV_MAT_DEPTH(m.type()) == CV_MAT_DEPTH(mtype)));
            mtype = m.type();
        }
        if (fixedSize()) {
            CV_Assert(m.rows == rows && m.cols == cols);
        }
        m.create(rows, cols, mtype);
        return;
    }
    if (k == STD_VECTOR) {
        CV_Assert(rows == 1 || cols == 1 || rows * cols == 0);
        size_t len = (size_t)rows * cols;
        int type0 = vecType_;
        CV_Assert(mtype == type0 || (CV_MAT_CN(mtype) == CV_MAT_CN(type0) && ((1 << type0) & fixedDepthMask) != 0) ||
                  CV_ELEM_SIZE(mtype) == CV_ELEM_SIZE(type0));
        if (fixedSize()) CV_Assert(vecSize_(obj) == len);
        vecResize_(obj, len);
        return;
    }
    if (k == NONE) CV_Error(Error::StsNullPtr, "create() called for the missing output array");
    CV_Error(Error::StsNotImplemented, "Unsupported output array kind");
}

void _OutputArray::release() const {
    int k = kind();
    if (k == MAT) {
        CV_Assert(!fixedSize());
        ((Mat*)obj)->release();
    } else if (k == STD_VECTOR) {
        vecResize_(obj, 0);
    } else if (k == STD_VECTOR_MAT) {
        ((std::vector<Mat>*)obj)->clear();
    }
}

void _OutputArray::setTo(const _InputArray& value, const _InputArray& mask) const {
    int k = kind();
    if (k == NONE) return;
    if (k == MAT) {
        ((Mat*)obj)->setTo(value, mask);
    } else {
        Mat m = getMat();
        m.setTo(value, mask);
    }
}

void _OutputArray::assign(const Mat& m) const {
    int k = kind();
    if (k == MAT) {
        Mat& d = *(Mat*)obj;
        if (fixedSize() || fixedType()) m.copyTo(*this);
        else d = m;
    } else {
        m.copyTo(*this);
    }
}

InputOutputArray noArray() {
    static _InputOutputArray none;
    return none;
}

// =====================================================================================
// Bitwise operations (arithm.cpp binary_op semantics)
// =====================================================================================
namespace {
enum BitOp { OP_AND, OP_OR, OP_XOR, OP_NOT };

static bool isScalarLike(const _InputArray& a, int atype, bool otherIsMatx) {
    if (a.kind() != _InputArray::MATX && otherIsMatx) return false;
    Size sz = a.size();
    if (sz.width != 1 && sz.height != 1) return false;
    int cn = CV_MAT_CN(atype);
    return sz == Size(1, 1) || sz == Size(1, cn) || sz == Size(cn, 1) || (sz == Size(1, 4) && a.type() == CV_64F && cn <= 4);
}

static void bitwiseOp(const _InputArray& _src1, const _InputArray& _src2, const _OutputArray& _dst, const _InputArray& _mask, BitOp op) {
    const _InputArray *psrc1 = &_src1, *psrc2 = &_src2;
    bool haveMask = !_mask.empty(), haveScalar = false;
    int type1 = psrc1->type(), type2 = psrc2->type();
    if (op == OP_NOT) {
        haveScalar = true;
    } else if ((psrc1->kind() == _InputArray::MATX) + (psrc2->kind() == _InputArray::MATX) == 1 ||
               psrc1->size() != psrc2->size() || type1 != type2) {
        if (isScalarLike(*psrc1, type2, psrc2->kind() == _InputArray::MATX) && psrc1->kind() != _InputArray::MAT) {
            std::swap(psrc1, psrc2);
            std::swap(type1, type2);
        } else if (!isScalarLike(*psrc2, type1, psrc1->kind() == _InputArray::MATX))
            CV_Error(Error::StsUnmatchedSizes,
                     "The operation is neither 'array op array' (where arrays have the same size and type), nor 'array op scalar', nor 'scalar op array'");
        haveScalar = true;
    }
    Mat src1 = psrc1->getMat();
    size_t esz = CV_ELEM_SIZE(type1);
    bool reallocate = false;
    if (haveMask) {
        int mtype = _mask.type();
        CV_Assert((mtype == CV_8U || mtype == CV_8S) && _mask.size() == psrc1->size());
        reallocate = _dst.size() != psrc1->size() || _dst.type() != type1;
    }
    Mat src2;
    uchar scbuf[64] = {0};
    if (!haveScalar)
        src2 = psrc2->getMat();
    else if (op != OP_NOT) {
        Mat sm = psrc2->getMat();
        Scalar s = inputToScalar(sm);
        if (sm.total() * sm.channels() == 1) s = Scalar::all(s.val[0]);
        scalarToRawData(s, scbuf, type1, 0);
    }
    _dst.create(src1.rows, src1.cols, type1);
    if (haveMask && reallocate) _dst.setTo(0.);
    Mat dst = _dst.getMat(), mask = _mask.getMat();

    const size_t n = (size_t)src1.cols * esz;
    std::vector<uchar> rowbuf(haveMask ? n : 0), pattern(haveScalar ? n : 0);
    for (size_t i = 0; i < pattern.size(); i++) pattern[i] = scbuf[i % esz];  // once per call
    for (int y = 0; y < src1.rows; y++) {
        const uchar* a = src1.ptr(y);
        const uchar* b = haveScalar ? pattern.data() : src2.ptr(y);
        uchar* d = haveMask ? rowbuf.data() : dst.ptr(y);
        switch (op) {  // plain byte loops: auto-vectorised
        case OP_AND: for (size_t i = 0; i < n; i++) d[i] = a[i] & b[i]; break;
        case OP_OR: for (size_t i = 0; i < n; i++) d[i] = a[i] | b[i]; break;
        case OP_XOR: for (size_t i = 0; i < n; i++) d[i] = a[i] ^ b[i]; break;
        default: for (size_t i = 0; i < n; i++) d[i] = (uchar)~a[i]; break;
        }
        if (haveMask) maskedCopyRow(rowbuf.data(), mask.ptr(y), dst.ptr(y), src1.cols, esz);
    }
}}  // namespace

void bitwise_and(InputArray a, InputArray b, OutputArray c, InputArray mask) { bitwiseOp(a, b, c, mask, OP_AND); }
void bitwise_or(InputArray a, InputArray b, OutputArray c, InputArray mask) { bitwiseOp(a, b, c, mask, OP_OR); }
void bitwise_xor(InputArray a, InputArray b, OutputArray c, InputArray mask) { bitwiseOp(a, b, c, mask, OP_XOR); }
void bitwise_not(InputArray a, OutputArray c, InputArray mask) { bitwiseOp(a, a, c, mask, OP_NOT); }

// =====================================================================================
// Element-wise arithmetic (used by MatExpr; computed in double then saturated, which is
// bit-identical to OpenCV for single +,-,*,/ on all depths)
// =====================================================================================
namespace {
template <typename T> inline double rd(const uchar* p, int i) { return (double)((const T*)p)[i]; }
static double readElem(const uchar* p, int depth, int i) {
    switch (depth) {
    case CV_8U: return rd<uchar>(p, i);
    case CV_8S: return rd<schar>(p, i);
    case CV_16U: return rd<ushort>(p, i);
    case CV_16S: return rd<short>(p, i);
    case CV_32S: return rd<int>(p, i);
    case CV_32F: return rd<float>(p, i);
    default: return rd<double>(p, i);
    }
}
static void writeElem(uchar* p, int depth, int i, double v) {
    switch (depth) {
    case CV_8U: ((uchar*)p)[i] = saturate_cast<uchar>(v); break;
    case CV_8S: ((schar*)p)[i] = saturate_cast<schar>(v); break;
    case CV_16U: ((ushort*)p)[i] = saturate_cast<ushort>(v); break;
    case CV_16S: ((short*)p)[i] = saturate_cast<short>(v); break;
    case CV_32S: ((int*)p)[i] = saturate_cast<int>(v); break;
    case CV_32F: ((float*)p)[i] = (float)v; break;
    default: ((double*)p)[i] = v; break;
    }
}

template <typename F>
void elementwise(const _InputArray& _a, const _InputArray& _b, const _OutputArray& _dst, const _InputArray& _mask, int dtype, F f) {
    Mat a = _a.getMat();
    Mat b = _b.getMat();
    bool bScalar = false, aScalar = false;
    Scalar sb, sa;
    if (b.sizeOf() != a.sizeOf() || (_b.kind() == _InputArray::MATX && _a.kind() != _InputArray::MATX)) {
        bScalar = true;
        sb = inputToScalar(b);
        if (b.total() * b.channels() == 1) sb = Scalar::all(sb.val[0]);
    } else if (_a.kind() == _InputArray::MATX && _b.kind() != _InputArray::MATX) {
        aScalar = true;
        sa = inputToScalar(a);
        if (a.total() * a.channels() == 1) sa = Scalar::all(sa.val[0]);
        std::swap(a, b);
    }
    int cn = a.channels(), sdepth = a.depth(), bdepth = bScalar || aScalar ? CV_64F : b.depth();
    if (dtype < 0) dtype = a.depth();
    dtype = CV_MAKETYPE(CV_MAT_DEPTH(dtype), cn);
    int ddepth = CV_MAT_DEPTH(dtype);
    // OpenCV converts the scalar to the work type of integer images first
    auto scalarVal = [&](const Scalar& s, int c) {
        double v = s.val[c];
        if (sdepth <= CV_32S && ddepth <= CV_32S) v = (double)saturate_cast<int>(v);
        return v;
    };
    Mat mask = _mask.getMat();
    bool reallocate = !mask.empty() && (_dst.size() != a.sizeOf() || _dst.type() != dtype);
    Mat src_a = a, src_b = b;
    _dst.create(a.rows, a.cols, dtype);
    if (reallocate) _dst.setTo(0.);
    Mat dst = _dst.getMat();
    for (int y = 0; y < a.rows; y++) {
        const uchar* pa = src_a.ptr(y);
        const uchar* pb = (bScalar || aScalar) ? nullptr : src_b.ptr(y);
        uchar* pd = dst.ptr(y);
        const uchar* pm = mask.empty() ? nullptr : mask.ptr(y);
        for (int x = 0; x < a.cols; x++) {
            if (pm && !pm[x]) continue;
            for (int c = 0; c < cn; c++) {
                int i = x * cn + c;
                double va = readElem(pa, sdepth, i);
                double vb = bScalar ? scalarVal(sb, c) : aScalar ? scalarVal(sa, c) : readElem(pb, bdepth, i);
                double r = aScalar ? f(vb, va) : f(va, vb);
                writeElem(pd, ddepth, i, r);
            }
        }
    }
}
}  // namespace

void add(InputArray a, InputArray b, OutputArray c, InputArray mask, int dtype) {
    elementwise(a, b, c, mask, dtype, [](double x, double y) { return x + y; });
}
void subtract(InputArray a, InputArray b, OutputArray c, InputArray mask, int dtype) {
    elementwise(a, b, c, mask, dtype, [](double x, double y) { return x - y; });
}
void multiply(InputArray a, InputArray b, OutputArray c, double scale, int dtype) {
    if (scale == 1)
        elementwise(a, b, c, noArray(), dtype, [](double x, double y) { return x * y; });
    else
        elementwise(a, b, c, noArray(), dtype, [scale](double x, double y) { return x * y * scale; });
}
void divide(InputArray a, InputArray b, OutputArray c, double scale, int dtype) {
    Mat am = a.getMat();
    bool isInt = am.depth() <= CV_32S;
    elementwise(a, b, c, noArray(), dtype, [scale, isInt](double x, double y) {
        if (isInt && y == 0) return 0.0;
        return scale == 1 ? x / y : x * scale / y;
    });
}
void absdiff(InputArray a, InputArray b, OutputArray c) {
    elementwise(a, b, c, noArray(), -1, [](double x, double y) { return std::fabs(x - y); });
}
void compare(InputArray _a, InputArray _b, OutputArray _dst, int cmpop) {
    Mat a = _a.getMat();
    Mat tmp;
    elementwise(_a, _b, tmp, noArray(), CV_64F, [cmpop](double x, double y) {
        bool r = false;
        switch (cmpop) {
        case CMP_EQ: r = x == y; break;
        case CMP_GT: r = x > y; break;
        case CMP_GE: r = x >= y; break;
        case CMP_LT: r = x < y; break;
        case CMP_LE: r = x <= y; break;
        case CMP_NE: r = x != y; break;
        }
        return r ? 255.0 : 0.0;
    });
    tmp.convertTo(_dst, CV_8U);
}

// ---------------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------------
void minMaxLoc(InputArray _src, double* minVal, double* maxVal, Point* minLoc, Point* maxLoc, InputArray _mask) {
    Mat src = _src.getMat(), mask = _mask.getMat();
    CV_Assert(src.channels() == 1 || (minLoc == 0 && maxLoc == 0));
    if (src.channels() > 1) src = src.reshape(1);
    int depth = src.depth();
    double minv = DBL_MAX, maxv = -DBL_MAX;
    int minIdx = -1, maxIdx = -1;
    // Linear-index order scan, first occurrence wins (same as OpenCV minMaxIdx)
    for (int y = 0; y < src.rows; y++) {
        const uchar* p = src.ptr(y);
        const uchar* m = mask.empty() ? nullptr : mask.ptr(y);
        for (int x = 0; x < src.cols; x++) {
            if (m && !m[x]) continue;
            double v = readElem(p, depth, x);
            int idx = y * src.cols + x;
            if (v < minv) { minv = v; minIdx = idx; }
            if (v > maxv) { maxv = v; maxIdx = idx; }
        }
    }
    if (minIdx < 0) {  // empty / fully masked
        minv = maxv = 0;
    }
    if (minVal) *minVal = minv;
    if (maxVal) *maxVal = maxv;
    if (minLoc) *minLoc = minIdx >= 0 ? Point(minIdx % src.cols, minIdx / src.cols) : Point(-1, -1);
    if (maxLoc) *maxLoc = maxIdx >= 0 ? Point(maxIdx % src.cols, maxIdx / src.cols) : Point(-1, -1);
}

double norm(InputArray _src, int normType, InputArray _mask) {
    Mat src = _src.getMat(), mask = _mask.getMat();
    normType &= NORM_TYPE_MASK;
    int cn = src.channels(), depth = src.depth();
    double r = 0;
    for (int y = 0; y < src.rows; y++) {
        const uchar* p = src.ptr(y);
        const uchar* m = mask.empty() ? nullptr : mask.ptr(y);
        for (int x = 0; x < src.cols; x++) {
            if (m && !m[x]) continue;
            for (int c = 0; c < cn; c++) {
                double v = readElem(p, depth, x * cn + c);
                if (normType == NORM_INF) r = std::max(r, std::fabs(v));
                else if (normType == NORM_L1) r += std::fabs(v);
                else r += v * v;
            }
        }
    }
    return normType == NORM_L2 ? std::sqrt(r) : r;
}

double norm(InputArray a, InputArray b, int normType, InputArray mask) {
    Mat d;
    Mat am = a.getMat(), bm = b.getMat();
    Mat ad, bd;
    am.convertTo(ad, CV_64F);
    bm.convertTo(bd, CV_64F);
    subtract(ad, bd, d);
    return norm(d, normType, mask);
}

Scalar sum(InputArray _src) {
    Mat src = _src.getMat();
    int cn = src.channels(), depth = src.depth();
    Scalar s;
    for (int y = 0; y < src.rows; y++) {
        const uchar* p = src.ptr(y);
        for (int x = 0; x < src.cols; x++)
            for (int c = 0; c < cn; c++) s.val[c] += readElem(p, depth, x * cn + c);
    }
    return s;
}

int countNonZero(InputArray _src) {
    Mat src = _src.getMat();
    CV_Assert(src.channels() == 1);
    int n = 0, depth = src.depth();
    for (int y = 0; y < src.rows; y++) {
        const uchar* p = src.ptr(y);
        for (int x = 0; x < src.cols; x++) n += readElem(p, depth, x) != 0;
    }
    return n;
}

// ---------------------------------------------------------------------------------
// copyMakeBorder (copymakeborder.cpp)
// ---------------------------------------------------------------------------------
void copyMakeBorder(InputArray _src, OutputArray _dst, int top, int bottom, int left, int right, int borderType, const Scalar& value) {
    Mat src = _src.getMat();
    int type = src.type();
    CV_Assert(top >= 0 && bottom >= 0 && left >= 0 && right >= 0);
    if (src.isSubmatrix() && (borderType & BORDER_ISOLATED) == 0) {
        Size wholeSize;
        Point ofs;
        src.locateROI(wholeSize, ofs);
        int dtop = std::min(ofs.y, top);
        int dbottom = std::min(wholeSize.height - src.rows - ofs.y, bottom);
        int dleft = std::min(ofs.x, left);
        int dright = std::min(wholeSize.width - src.cols - ofs.x, right);
        src.adjustROI(dtop, dbottom, dleft, dright);
        top -= dtop;
        left -= dleft;
        bottom -= dbottom;
        right -= dright;
    }
    Mat src0 = src;
    _dst.create(src.rows + top + bottom, src.cols + left + right, type);
    Mat dst = _dst.getMat();
    if (top == 0 && left == 0 && bottom == 0 && right == 0) {
        if (src0.data != dst.data || src0.step != dst.step) src0.copyTo(dst);
        return;
    }
    borderType &= ~BORDER_ISOLATED;
    size_t esz = src.elemSize();
    if (borderType != BORDER_CONSTANT) {
        std::vector<int> tab(left + right);
        for (int i = 0; i < left; i++) tab[i] = borderInterpolate(i - left, src.cols, borderType);
        for (int i = 0; i < right; i++) tab[i + left] = borderInterpolate(src.cols + i, src.cols, borderType);
        for (int y = 0; y < src.rows; y++) {
            uchar* d = dst.ptr(y + top);
            const uchar* s = src0.ptr(y);
            if (d + left * esz != s) std::memmove(d + left * esz, s, src.cols * esz);
            for (int i = 0; i < left; i++) std::memcpy(d + i * esz, s + tab[i] * esz, esz);
            for (int i = 0; i < right; i++) std::memcpy(d + (left + src.cols + i) * esz, s + tab[i + left] * esz, esz);
        }
        for (int y = 0; y < top; y++) {
            int sy = borderInterpolate(y - top, src.rows, borderType);
            std::memcpy(dst.ptr(y), dst.ptr(sy + top), dst.cols * esz);
        }
        for (int y = 0; y < bottom; y++) {
            int sy = borderInterpolate(src.rows + y, src.rows, borderType);
            std::memcpy(dst.ptr(y + top + src.rows), dst.ptr(sy + top), dst.cols * esz);
        }
    } else {
        // copymakeborder.cpp: for cn > 4 the scalar must be uniform and is unrolled from 1 channel
        int cn = src.channels(), cn1 = cn;
        if (cn > 4) {
            CV_Assert(value[0] == value[1] && value[0] == value[2] && value[0] == value[3]);
            cn1 = 1;
        }
        std::vector<uchar> bufv(esz + 64);
        uchar* buf = bufv.data();
        scalarToRawData(value, buf, CV_MAKETYPE(src.depth(), cn1), cn);
        for (int y = 0; y < dst.rows; y++) {
            uchar* d = dst.ptr(y);
            bool inside = y >= top && y < top + src.rows;
            if (inside) {
                const uchar* s = src0.ptr(y - top);
                if (d + left * esz != s) std::memmove(d + left * esz, s, src.cols * esz);
                for (int x = 0; x < left; x++) std::memcpy(d + x * esz, buf, esz);
                for (int x = left + src.cols; x < dst.cols; x++) std::memcpy(d + x * esz, buf, esz);
            } else {
                for (int x = 0; x < dst.cols; x++) std::memcpy(d + x * esz, buf, esz);
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// transpose, gemm, mulTransposed, transform
// ---------------------------------------------------------------------------------
void transpose(InputArray _src, OutputArray _dst) {
    Mat src = _src.getMat();
    if (src.empty()) {
        _dst.release();
        return;
    }
    size_t esz = src.elemSize();
    Mat s = src;
    if (_dst.kind() == _InputArray::MAT && _dst.getMatRef().data == src.data) s = src.clone();
    _dst.create(src.cols, src.rows, src.type());
    Mat dst = _dst.getMat();
    for (int y = 0; y < s.rows; y++)
        for (int x = 0; x < s.cols; x++) std::memcpy(dst.ptr(x) + y * esz, s.ptr(y) + x * esz, esz);
}

MatExpr Mat::t() const {
    Mat d;
    transpose(*this, d);
    return MatExpr(d);
}

// Products are accumulated exactly like matmul.simd.hpp. OpenCV's matmul is CPU-dispatched
// (AVX2/AVX-512) and GCC contracts its scalar expressions there:  a0*b0 + a1*b1 + a2*b2  is
// evaluated as fma(a2,b2, fma(a0,b0, a1*b1))  (verified on 20000 random products).
template <typename T> static inline T dot_small(const T* a, const T* b, int K) {
    if (!detail::kFma) {
        T t = a[0] * b[0];
        for (int k = 1; k < K; k++) t = t + a[k] * b[k];
        return t;
    }
    T t = detail::simd_fma(a[0], b[0], a[1] * b[1]);
    for (int k = 2; k < K; k++) t = detail::simd_fma(a[k], b[k], t);
    return t;
}

template <typename T, typename WT>
static void gemmImplT(const Mat& A, const Mat& B, double alpha, const Mat& C, double beta, Mat& D, int flags) {
    bool at = (flags & GEMM_1_T) != 0, bt = (flags & GEMM_2_T) != 0, ct = (flags & GEMM_3_T) != 0;
    int M = at ? A.cols : A.rows, K = at ? A.rows : A.cols, N = bt ? B.rows : B.cols;
    auto a = [&](int i, int k) -> T { return at ? A.at<T>(k, i) : A.at<T>(i, k); };
    auto b = [&](int k, int j) -> T { return bt ? B.at<T>(j, k) : B.at<T>(k, j); };
    // Small-matrix fast path of matmul.simd.hpp (flags == 0, 2 <= len <= 4)
    if (flags == 0 && 2 <= K && K <= 4 && (K == N || K == M)) {
        T av[4], bv[4];
        for (int i = 0; i < M; i++)
            for (int j = 0; j < N; j++) {
                for (int k = 0; k < K; k++) { av[k] = a(i, k); bv[k] = b(k, j); }
                T t = dot_small(av, bv, K);
                T c = C.data ? C.at<T>(i, j) : T(0);
                D.at<T>(i, j) = (T)detail::simd_fma((double)t, alpha, (double)c * beta);
            }
        return;
    }
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            WT s = 0;
            for (int k = 0; k < K; k++) s = detail::simd_fma(WT(a(i, k)), WT(b(k, j)), s);
            WT c = 0;
            if (C.data) c = ct ? WT(C.at<T>(j, i)) : WT(C.at<T>(i, j));
            D.at<T>(i, j) = (T)detail::simd_fma(s, (WT)alpha, c * beta);
        }
}

void gemm(InputArray matA, InputArray matB, double alpha, InputArray matC, double beta, OutputArray _matD, int flags) {
    Mat A = matA.getMat(), B = matB.getMat(), C = beta != 0.0 ? matC.getMat() : Mat();
    int type = A.type();
    CV_Assert(type == B.type() && (type == CV_32FC1 || type == CV_64FC1));
    int M = (flags & GEMM_1_T) ? A.cols : A.rows, K = (flags & GEMM_1_T) ? A.rows : A.cols;
    int K2 = (flags & GEMM_2_T) ? B.cols : B.rows, N = (flags & GEMM_2_T) ? B.rows : B.cols;
    CV_Assert(K == K2);
    if (!C.empty())
        CV_Assert(C.type() == type && (((flags & GEMM_3_T) == 0 && C.rows == M && C.cols == N) || ((flags & GEMM_3_T) != 0 && C.rows == N && C.cols == M)));
    Mat Ak = A, Bk = B, Ck = C;
    _matD.create(M, N, type);
    Mat D = _matD.getMat();
    if (D.data == A.data) Ak = A.clone();
    if (D.data == B.data) Bk = B.clone();
    if (C.data && D.data == C.data) Ck = C.clone();
    if (type == CV_32F) gemmImplT<float, double>(Ak, Bk, alpha, Ck, beta, D, flags);
    else gemmImplT<double, double>(Ak, Bk, alpha, Ck, beta, D, flags);
}

void mulTransposed(InputArray _src, OutputArray _dst, bool ata, InputArray _delta, double scale, int dtype) {
    Mat src = _src.getMat(), delta = _delta.getMat();
    CV_Assert(delta.empty());
    int stype = src.type();
    dtype = std::max(std::max(CV_MAT_DEPTH(dtype >= 0 ? dtype : stype), delta.depth()), CV_32F);
    int dsize = ata ? src.cols : src.rows;
    _dst.create(dsize, dsize, dtype);
    Mat dst = _dst.getMat();
    Mat s64;
    src.convertTo(s64, CV_64F);
    for (int i = 0; i < dsize; i++)
        for (int j = i; j < dsize; j++) {
            double acc = 0;
            int n = ata ? src.rows : src.cols;
            for (int k = 0; k < n; k++) acc += ata ? s64.at<double>(k, i) * s64.at<double>(k, j) : s64.at<double>(i, k) * s64.at<double>(j, k);
            acc *= scale;
            if (dtype == CV_32F) dst.at<float>(i, j) = dst.at<float>(j, i) = (float)acc;
            else dst.at<double>(i, j) = dst.at<double>(j, i) = acc;
        }
}

void completeSymm(InputOutputArray _m, bool LtoR) {
    Mat m = _m.getMat();
    size_t step = m.step, esz = m.elemSize();
    CV_Assert(m.dims <= 2 && m.rows == m.cols);
    int rows = m.rows;
    int j0 = 0, j1 = rows;
    uchar* data = m.ptr();
    for (int i = 0; i < rows; i++) {
        if (!LtoR) j1 = i;
        else j0 = i + 1;
        for (int j = j0; j < j1; j++) std::memcpy(data + (i * step + j * esz), data + (j * step + i * esz), esz);
    }
}

void transform(InputArray _src, OutputArray _dst, InputArray _m) {
    Mat src = _src.getMat(), m = _m.getMat();
    int scn = src.channels(), dcn = m.rows;
    CV_Assert(scn == m.cols || scn + 1 == m.cols);
    Mat md;
    m.convertTo(md, CV_64F);
    Mat s = src;
    _dst.create(src.rows, src.cols, CV_MAKETYPE(src.depth(), dcn));
    Mat dst = _dst.getMat();
    for (int y = 0; y < s.rows; y++)
        for (int x = 0; x < s.cols; x++) {
            double in[5], out[5];
            for (int c = 0; c < scn; c++) in[c] = readElem(s.ptr(y), s.depth(), x * scn + c);
            for (int r = 0; r < dcn; r++) {
                double acc = 0;
                for (int c = 0; c < scn; c++) acc += md.at<double>(r, c) * in[c];
                if (m.cols == scn + 1) acc += md.at<double>(r, scn);
                out[r] = acc;
            }
            for (int r = 0; r < dcn; r++) writeElem(dst.ptr(y), dst.depth(), x * dcn + r, out[r]);
        }
}

void perspectiveTransform(InputArray _src, OutputArray _dst, InputArray _m) {
    // matmul.simd.hpp perspectiveTransform_ for 2D points (double math, same order)
    Mat src = _src.getMat(), m = _m.getMat();
    int depth = src.depth(), scn = src.channels(), dcn = m.rows - 1;
    CV_Assert(scn + 1 == m.cols && (depth == CV_32F || depth == CV_64F));
    Mat md;
    m.convertTo(md, CV_64F);
    const double* M = md.ptr<double>();
    Mat s = src;
    _dst.create(src.rows, src.cols, CV_MAKETYPE(depth, dcn));
    Mat dst = _dst.getMat();
    const double eps = FLT_EPSILON;
    for (int y = 0; y < s.rows; y++)
        for (int x = 0; x < s.cols; x++) {
            if (scn == 2 && dcn == 2) {
                double X = readElem(s.ptr(y), depth, x * 2), Y = readElem(s.ptr(y), depth, x * 2 + 1);
                double w = X * M[6] + Y * M[7] + M[8];
                double ox = 0, oy = 0;
                if (std::fabs(w) > eps) {
                    w = 1. / w;
                    ox = (X * M[0] + Y * M[1] + M[2]) * w;
                    oy = (X * M[3] + Y * M[4] + M[5]) * w;
                }
                writeElem(dst.ptr(y), depth, x * 2, ox);
                writeElem(dst.ptr(y), depth, x * 2 + 1, oy);
            } else {
                CV_Error(Error::StsNotImplemented, "perspectiveTransform: only 2D points supported");
            }
        }
}

// ---------------------------------------------------------------------------------
// MatExpr operators
// ---------------------------------------------------------------------------------
static Mat scalarMat(const Scalar& s) { return Mat(4, 1, CV_64F, (void*)s.val).clone(); }

MatExpr operator+(const Mat& a, const Mat& b) { Mat d; add(a, b, d); return MatExpr(d); }
MatExpr operator+(const Mat& a, const Scalar& s) { Mat d; add(a, s, d); return MatExpr(d); }
MatExpr operator+(const Scalar& s, const Mat& a) { return a + s; }
MatExpr operator-(const Mat& a, const Mat& b) { Mat d; subtract(a, b, d); return MatExpr(d); }
MatExpr operator-(const Mat& a, const Scalar& s) { Mat d; subtract(a, s, d); return MatExpr(d); }
MatExpr operator-(const Scalar& s, const Mat& a) {
    Mat d;
    elementwise(a, s, d, noArray(), -1, [](double x, double y) { return y - x; });
    return MatExpr(d);
}
MatExpr operator-(const Mat& m) { Mat d; m.convertTo(d, -1, -1, 0); return MatExpr(d); }
MatExpr operator*(const Mat& a, const Mat& b) { Mat d; gemm(a, b, 1, Mat(), 0, d); return MatExpr(d); }
MatExpr operator*(const Mat& a, double s) { Mat d; a.convertTo(d, -1, s, 0); return MatExpr(d); }
MatExpr operator*(double s, const Mat& a) { return a * s; }
MatExpr operator/(const Mat& a, double s) { Mat d; a.convertTo(d, -1, 1. / s, 0); return MatExpr(d); }
MatExpr operator/(double s, const Mat& a) {
    Mat d;
    elementwise(a, Scalar::all(s), d, noArray(), -1, [](double x, double y) { return x == 0 ? 0.0 : y / x; });
    return MatExpr(d);
}
MatExpr operator/(const Mat& a, const Mat& b) { Mat d; divide(a, b, d); return MatExpr(d); }
#define CVLITE_CMP(op, code)                                                                         \
    MatExpr operator op(const Mat& a, const Mat& b) { Mat d; compare(a, b, d, code); return MatExpr(d); } \
    MatExpr operator op(const Mat& a, double s) { Mat d; compare(a, s, d, code); return MatExpr(d); }
CVLITE_CMP(<, CMP_LT)
CVLITE_CMP(<=, CMP_LE)
CVLITE_CMP(==, CMP_EQ)
CVLITE_CMP(!=, CMP_NE)
CVLITE_CMP(>=, CMP_GE)
CVLITE_CMP(>, CMP_GT)
#undef CVLITE_CMP
MatExpr operator&(const Mat& a, const Mat& b) { Mat d; bitwise_and(a, b, d); return MatExpr(d); }
MatExpr operator&(const Mat& a, const Scalar& s) { Mat d; bitwise_and(a, s, d); return MatExpr(d); }
MatExpr operator|(const Mat& a, const Mat& b) { Mat d; bitwise_or(a, b, d); return MatExpr(d); }
MatExpr operator|(const Mat& a, const Scalar& s) { Mat d; bitwise_or(a, s, d); return MatExpr(d); }
MatExpr operator^(const Mat& a, const Mat& b) { Mat d; bitwise_xor(a, b, d); return MatExpr(d); }
MatExpr operator~(const Mat& m) { Mat d; bitwise_not(m, d); return MatExpr(d); }

Mat& operator+=(Mat& a, const Mat& b) { add(a, b, a); return a; }
Mat& operator+=(Mat& a, const Scalar& s) { add(a, s, a); return a; }
Mat& operator-=(Mat& a, const Mat& b) { subtract(a, b, a); return a; }
Mat& operator-=(Mat& a, const Scalar& s) { subtract(a, s, a); return a; }
Mat& operator*=(Mat& a, const Mat& b) { Mat d; gemm(a, b, 1, Mat(), 0, d); a = MatExpr(d); return a; }
Mat& operator*=(Mat& a, double s) { a.convertTo(a, -1, s, 0); return a; }
Mat& operator/=(Mat& a, double s) { a.convertTo(a, -1, 1. / s, 0); return a; }
Mat& operator&=(Mat& a, const Mat& b) { bitwise_and(a, b, a); return a; }
Mat& operator|=(Mat& a, const Mat& b) { bitwise_or(a, b, a); return a; }

MatExpr Mat::mul(InputArray m, double scale) const { Mat d; multiply(*this, m, d, scale); return MatExpr(d); }
MatExpr MatExpr::mul(InputArray m, double scale) const { return a.mul(m, scale); }

double Mat::dot(InputArray _m) const {
    Mat m = _m.getMat();
    CV_Assert(m.sizeOf() == sizeOf() && m.type() == type());
    double r = 0;
    int cn = channels();
    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols * cn; x++) r += readElem(ptr(y), depth(), x) * readElem(m.ptr(y), depth(), x);
    return r;
}

MatExpr Mat::inv(int method) const {
    Mat d;
    invert(*this, d, method);
    return MatExpr(d);
}

// ---------------------------------------------------------------------------------
// Printing (roughly the default OpenCV formatter)
// ---------------------------------------------------------------------------------
std::ostream& operator<<(std::ostream& out, const Mat& m) {
    int cn = m.channels(), depth = m.depth();
    out << "[";
    for (int y = 0; y < m.rows; y++) {
        for (int x = 0; x < m.cols * cn; x++) {
            double v = readElem(m.ptr(y), depth, x);
            if (depth == CV_32F) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.8g", v);
                out << buf;
            } else if (depth == CV_64F) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.16g", v);
                out << buf;
            } else
                out << (long long)v;
            if (x + 1 < m.cols * cn) out << ", ";
        }
        if (y + 1 < m.rows) out << ";\n ";
    }
    return out << "]";
}

}  // namespace CVLITE_NAMESPACE
