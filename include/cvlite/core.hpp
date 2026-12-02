// cvlite - dependency-free re-implementation of a subset of OpenCV 4.x.
//
// The numerical algorithms in this library follow the reference (scalar / generic)
// code paths of OpenCV 4.14.0 (Apache License 2.0, https://github.com/opencv/opencv)
// so that results match OpenCV bit-for-bit wherever that is possible. See NOTICE.
//
// By default everything lives in namespace `cv` so that existing code compiles
// unchanged.  Define CVLITE_NAMESPACE (e.g. -DCVLITE_NAMESPACE=cvl) to use another
// namespace, which is how the verification tests link cvlite next to real OpenCV.
#pragma once

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define CVLITE_HAVE_SSE2 1
#endif

#ifndef CVLITE_NAMESPACE
#define CVLITE_NAMESPACE cv
#endif

// ---------------------------------------------------------------------------------
// Type macros (identical to OpenCV's, guarded so both headers can coexist in tests)
// ---------------------------------------------------------------------------------
#ifndef CV_CN_MAX
#define CV_CN_MAX 512
#define CV_CN_SHIFT 3
#define CV_DEPTH_MAX (1 << CV_CN_SHIFT)
#define CV_8U 0
#define CV_8S 1
#define CV_16U 2
#define CV_16S 3
#define CV_32S 4
#define CV_32F 5
#define CV_64F 6
#define CV_16F 7
#define CV_MAT_DEPTH_MASK (CV_DEPTH_MAX - 1)
#define CV_MAT_DEPTH(flags) ((flags) & CV_MAT_DEPTH_MASK)
#define CV_MAKETYPE(depth, cn) (CV_MAT_DEPTH(depth) + (((cn) - 1) << CV_CN_SHIFT))
#define CV_MAKE_TYPE CV_MAKETYPE
#define CV_8UC1 CV_MAKETYPE(CV_8U, 1)
#define CV_8UC2 CV_MAKETYPE(CV_8U, 2)
#define CV_8UC3 CV_MAKETYPE(CV_8U, 3)
#define CV_8UC4 CV_MAKETYPE(CV_8U, 4)
#define CV_8UC(n) CV_MAKETYPE(CV_8U, (n))
#define CV_8SC1 CV_MAKETYPE(CV_8S, 1)
#define CV_8SC2 CV_MAKETYPE(CV_8S, 2)
#define CV_8SC3 CV_MAKETYPE(CV_8S, 3)
#define CV_8SC4 CV_MAKETYPE(CV_8S, 4)
#define CV_8SC(n) CV_MAKETYPE(CV_8S, (n))
#define CV_16UC1 CV_MAKETYPE(CV_16U, 1)
#define CV_16UC2 CV_MAKETYPE(CV_16U, 2)
#define CV_16UC3 CV_MAKETYPE(CV_16U, 3)
#define CV_16UC4 CV_MAKETYPE(CV_16U, 4)
#define CV_16UC(n) CV_MAKETYPE(CV_16U, (n))
#define CV_16SC1 CV_MAKETYPE(CV_16S, 1)
#define CV_16SC2 CV_MAKETYPE(CV_16S, 2)
#define CV_16SC3 CV_MAKETYPE(CV_16S, 3)
#define CV_16SC4 CV_MAKETYPE(CV_16S, 4)
#define CV_16SC(n) CV_MAKETYPE(CV_16S, (n))
#define CV_32SC1 CV_MAKETYPE(CV_32S, 1)
#define CV_32SC2 CV_MAKETYPE(CV_32S, 2)
#define CV_32SC3 CV_MAKETYPE(CV_32S, 3)
#define CV_32SC4 CV_MAKETYPE(CV_32S, 4)
#define CV_32SC(n) CV_MAKETYPE(CV_32S, (n))
#define CV_32FC1 CV_MAKETYPE(CV_32F, 1)
#define CV_32FC2 CV_MAKETYPE(CV_32F, 2)
#define CV_32FC3 CV_MAKETYPE(CV_32F, 3)
#define CV_32FC4 CV_MAKETYPE(CV_32F, 4)
#define CV_32FC(n) CV_MAKETYPE(CV_32F, (n))
#define CV_64FC1 CV_MAKETYPE(CV_64F, 1)
#define CV_64FC2 CV_MAKETYPE(CV_64F, 2)
#define CV_64FC3 CV_MAKETYPE(CV_64F, 3)
#define CV_64FC4 CV_MAKETYPE(CV_64F, 4)
#define CV_64FC(n) CV_MAKETYPE(CV_64F, (n))
#define CV_MAT_CN_MASK ((CV_CN_MAX - 1) << CV_CN_SHIFT)
#define CV_MAT_CN(flags) ((((flags) & CV_MAT_CN_MASK) >> CV_CN_SHIFT) + 1)
#define CV_MAT_TYPE_MASK (CV_DEPTH_MAX * CV_CN_MAX - 1)
#define CV_MAT_TYPE(flags) ((flags) & CV_MAT_TYPE_MASK)
#define CV_ELEM_SIZE1(type) ((0x28442211 >> CV_MAT_DEPTH(type) * 4) & 15)
#define CV_ELEM_SIZE(type) (CV_MAT_CN(type) * CV_ELEM_SIZE1(type))
#endif

#ifndef CV_PI
#define CV_PI 3.1415926535897932384626433832795
#define CV_2PI 6.283185307179586476925286766559
#define CV_LOG2 0.69314718055994530941723212145818
#endif

// OpenCV declares these at global scope (cvdef.h); identical typedefs may be repeated.
typedef unsigned char uchar;
typedef signed char schar;
typedef unsigned short ushort;

// ---------------------------------------------------------------------------------
// Rounding helpers. Same implementation choices as opencv2/core/fast_math.hpp so the
// platform-specific behaviour (e.g. x86 cvtsd2si -> INT_MIN on overflow) is identical.
// ---------------------------------------------------------------------------------
#ifndef OPENCV_CORE_FAST_MATH_HPP
inline int cvRound(double value) {
#if defined(CVLITE_HAVE_SSE2)
    __m128d t = _mm_set_sd(value);
    return _mm_cvtsd_si32(t);
#elif defined(__GNUC__)
    return (int)__builtin_lrint(value);
#else
    return (int)lrint(value);
#endif
}
inline int cvRound(float value) {
#if defined(CVLITE_HAVE_SSE2)
    __m128 t = _mm_set_ss(value);
    return _mm_cvtss_si32(t);
#elif defined(__GNUC__)
    return (int)__builtin_lrintf(value);
#else
    return (int)lrintf(value);
#endif
}
inline int cvRound(int value) { return value; }
inline int cvFloor(double value) {
#if defined(__GNUC__)
    return (int)__builtin_floor(value);
#else
    int i = (int)value;
    return i - (i > value);
#endif
}
inline int cvFloor(float value) {
#if defined(__GNUC__)
    return (int)__builtin_floorf(value);
#else
    int i = (int)value;
    return i - (i > value);
#endif
}
inline int cvFloor(int value) { return value; }
inline int cvCeil(double value) {
#if defined(__GNUC__)
    return (int)__builtin_ceil(value);
#else
    int i = (int)value;
    return i + (i < value);
#endif
}
inline int cvCeil(float value) {
#if defined(__GNUC__)
    return (int)__builtin_ceilf(value);
#else
    int i = (int)value;
    return i + (i < value);
#endif
}
inline int cvCeil(int value) { return value; }
inline int cvIsNaN(double value) {
    union { double f; uint64_t u; } ieee754;
    ieee754.f = value;
    return ((unsigned)(ieee754.u >> 32) & 0x7fffffff) + ((unsigned)ieee754.u != 0) > 0x7ff00000;
}
inline int cvIsNaN(float value) {
    union { float f; uint32_t u; } ieee754;
    ieee754.f = value;
    return (ieee754.u & 0x7fffffff) > 0x7f800000;
}
inline int cvIsInf(double value) {
    union { double f; uint64_t u; } ieee754;
    ieee754.f = value;
    return ((unsigned)(ieee754.u >> 32) & 0x7fffffff) == 0x7ff00000 && (unsigned)ieee754.u == 0;
}
inline int cvIsInf(float value) {
    union { float f; uint32_t u; } ieee754;
    ieee754.f = value;
    return (ieee754.u & 0x7fffffff) == 0x7f800000;
}
#endif

namespace CVLITE_NAMESPACE {

using ::uchar;
using ::schar;
using ::ushort;
typedef int64_t int64;
typedef uint64_t uint64;

// ---------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------
class Exception : public std::runtime_error {
public:
    Exception(int code_, const std::string& err_, const std::string& func_, const std::string& file_, int line_)
        : std::runtime_error(file_ + ":" + std::to_string(line_) + ": error: (" + std::to_string(code_) + ") " +
                             err_ + " in function '" + func_ + "'"),
          code(code_), err(err_), func(func_), file(file_), line(line_) {}
    int code;
    std::string err, func, file;
    int line;
};

namespace Error {
enum Code {
    StsOk = 0, StsError = -2, StsInternal = -3, StsNoMem = -4, StsBadArg = -5, StsBadFunc = -6,
    StsNoConv = -7, StsAutoTrace = -8, StsOutOfRange = -211, StsUnmatchedFormats = -205,
    StsUnmatchedSizes = -209, StsUnsupportedFormat = -210, StsBadSize = -201, StsNullPtr = -27,
    StsVecLengthErr = -28, StsAssert = -215, StsNotImplemented = -213, StsBadFlag = -206
};
}

[[noreturn]] void error(int code, const std::string& err, const char* func, const char* file, int line);

#define CVLITE_Error(code, msg) ::CVLITE_NAMESPACE::error(code, msg, __func__, __FILE__, __LINE__)
#define CVLITE_Assert(expr)                                                                        \
    do {                                                                                           \
        if (!!(expr)) ;                                                                            \
        else ::CVLITE_NAMESPACE::error(::CVLITE_NAMESPACE::Error::StsAssert, #expr, __func__,     \
                                       __FILE__, __LINE__);                                        \
    } while (0)
#ifndef CV_Assert
#define CV_Assert(expr) CVLITE_Assert(expr)
#define CV_Error(code, msg) CVLITE_Error(code, msg)
#define CV_DbgAssert(expr)
#endif

// ---------------------------------------------------------------------------------
// saturate_cast (identical semantics to opencv2/core/saturate.hpp)
// ---------------------------------------------------------------------------------
template <typename _Tp> static inline _Tp saturate_cast(uchar v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(schar v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(ushort v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(short v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(unsigned v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(int v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(float v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(double v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(int64 v) { return _Tp(v); }
template <typename _Tp> static inline _Tp saturate_cast(uint64 v) { return _Tp(v); }

template <> inline uchar saturate_cast<uchar>(schar v) { return (uchar)std::max((int)v, 0); }
template <> inline uchar saturate_cast<uchar>(ushort v) { return (uchar)std::min((unsigned)v, (unsigned)UCHAR_MAX); }
template <> inline uchar saturate_cast<uchar>(int v) { return (uchar)((unsigned)v <= UCHAR_MAX ? v : v > 0 ? UCHAR_MAX : 0); }
template <> inline uchar saturate_cast<uchar>(short v) { return saturate_cast<uchar>((int)v); }
template <> inline uchar saturate_cast<uchar>(unsigned v) { return (uchar)std::min(v, (unsigned)UCHAR_MAX); }
template <> inline uchar saturate_cast<uchar>(float v) { int iv = cvRound(v); return saturate_cast<uchar>(iv); }
template <> inline uchar saturate_cast<uchar>(double v) { int iv = cvRound(v); return saturate_cast<uchar>(iv); }
template <> inline uchar saturate_cast<uchar>(int64 v) { return (uchar)((uint64)v <= (uint64)UCHAR_MAX ? v : v > 0 ? UCHAR_MAX : 0); }
template <> inline uchar saturate_cast<uchar>(uint64 v) { return (uchar)std::min(v, (uint64)UCHAR_MAX); }

template <> inline schar saturate_cast<schar>(uchar v) { return (schar)std::min((int)v, SCHAR_MAX); }
template <> inline schar saturate_cast<schar>(ushort v) { return (schar)std::min((unsigned)v, (unsigned)SCHAR_MAX); }
template <> inline schar saturate_cast<schar>(int v) { return (schar)((unsigned)(v - SCHAR_MIN) <= (unsigned)UCHAR_MAX ? v : v > 0 ? SCHAR_MAX : SCHAR_MIN); }
template <> inline schar saturate_cast<schar>(short v) { return saturate_cast<schar>((int)v); }
template <> inline schar saturate_cast<schar>(unsigned v) { return (schar)std::min(v, (unsigned)SCHAR_MAX); }
template <> inline schar saturate_cast<schar>(float v) { int iv = cvRound(v); return saturate_cast<schar>(iv); }
template <> inline schar saturate_cast<schar>(double v) { int iv = cvRound(v); return saturate_cast<schar>(iv); }
template <> inline schar saturate_cast<schar>(int64 v) { return (schar)((uint64)((int64)v - SCHAR_MIN) <= (uint64)UCHAR_MAX ? v : v > 0 ? SCHAR_MAX : SCHAR_MIN); }
template <> inline schar saturate_cast<schar>(uint64 v) { return (schar)std::min(v, (uint64)SCHAR_MAX); }

template <> inline ushort saturate_cast<ushort>(schar v) { return (ushort)std::max((int)v, 0); }
template <> inline ushort saturate_cast<ushort>(short v) { return (ushort)std::max((int)v, 0); }
template <> inline ushort saturate_cast<ushort>(int v) { return (ushort)((unsigned)v <= (unsigned)USHRT_MAX ? v : v > 0 ? USHRT_MAX : 0); }
template <> inline ushort saturate_cast<ushort>(unsigned v) { return (ushort)std::min(v, (unsigned)USHRT_MAX); }
template <> inline ushort saturate_cast<ushort>(float v) { int iv = cvRound(v); return saturate_cast<ushort>(iv); }
template <> inline ushort saturate_cast<ushort>(double v) { int iv = cvRound(v); return saturate_cast<ushort>(iv); }
template <> inline ushort saturate_cast<ushort>(int64 v) { return (ushort)((uint64)v <= (uint64)USHRT_MAX ? v : v > 0 ? USHRT_MAX : 0); }
template <> inline ushort saturate_cast<ushort>(uint64 v) { return (ushort)std::min(v, (uint64)USHRT_MAX); }

template <> inline short saturate_cast<short>(ushort v) { return (short)std::min((int)v, SHRT_MAX); }
template <> inline short saturate_cast<short>(int v) { return (short)((unsigned)(v - SHRT_MIN) <= (unsigned)USHRT_MAX ? v : v > 0 ? SHRT_MAX : SHRT_MIN); }
template <> inline short saturate_cast<short>(unsigned v) { return (short)std::min(v, (unsigned)SHRT_MAX); }
template <> inline short saturate_cast<short>(float v) { int iv = cvRound(v); return saturate_cast<short>(iv); }
template <> inline short saturate_cast<short>(double v) { int iv = cvRound(v); return saturate_cast<short>(iv); }
template <> inline short saturate_cast<short>(int64 v) { return (short)((uint64)((int64)v - SHRT_MIN) <= (uint64)USHRT_MAX ? v : v > 0 ? SHRT_MAX : SHRT_MIN); }
template <> inline short saturate_cast<short>(uint64 v) { return (short)std::min(v, (uint64)SHRT_MAX); }

template <> inline int saturate_cast<int>(unsigned v) { return (int)std::min(v, (unsigned)INT_MAX); }
template <> inline int saturate_cast<int>(int64 v) { return (int)((uint64)(v - INT_MIN) <= (uint64)UINT_MAX ? v : v > 0 ? INT_MAX : INT_MIN); }
template <> inline int saturate_cast<int>(uint64 v) { return (int)std::min(v, (uint64)INT_MAX); }
template <> inline int saturate_cast<int>(float v) { return cvRound(v); }
template <> inline int saturate_cast<int>(double v) { return cvRound(v); }

template <> inline unsigned saturate_cast<unsigned>(schar v) { return (unsigned)std::max(v, (schar)0); }
template <> inline unsigned saturate_cast<unsigned>(short v) { return (unsigned)std::max(v, (short)0); }
template <> inline unsigned saturate_cast<unsigned>(int v) { return (unsigned)std::max(v, (int)0); }
template <> inline unsigned saturate_cast<unsigned>(int64 v) { return (unsigned)((uint64)v <= (uint64)UINT_MAX ? v : v > 0 ? UINT_MAX : 0); }
template <> inline unsigned saturate_cast<unsigned>(uint64 v) { return (unsigned)std::min(v, (uint64)UINT_MAX); }
template <> inline unsigned saturate_cast<unsigned>(float v) { return static_cast<unsigned>(cvRound(v)); }
template <> inline unsigned saturate_cast<unsigned>(double v) { return static_cast<unsigned>(cvRound(v)); }

// ---------------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------------
enum BorderTypes {
    BORDER_CONSTANT = 0, BORDER_REPLICATE = 1, BORDER_REFLECT = 2, BORDER_WRAP = 3,
    BORDER_REFLECT_101 = 4, BORDER_TRANSPARENT = 5, BORDER_REFLECT101 = BORDER_REFLECT_101,
    BORDER_DEFAULT = BORDER_REFLECT_101, BORDER_ISOLATED = 16
};
enum InterpolationFlags {
    INTER_NEAREST = 0, INTER_LINEAR = 1, INTER_CUBIC = 2, INTER_AREA = 3, INTER_LANCZOS4 = 4,
    INTER_LINEAR_EXACT = 5, INTER_NEAREST_EXACT = 6, INTER_MAX = 7, WARP_FILL_OUTLIERS = 8,
    WARP_INVERSE_MAP = 16, WARP_RELATIVE_MAP = 32
};
enum DecompTypes { DECOMP_LU = 0, DECOMP_SVD = 1, DECOMP_EIG = 2, DECOMP_CHOLESKY = 3, DECOMP_QR = 4, DECOMP_NORMAL = 16 };
enum DftFlags {
    DFT_INVERSE = 1, DFT_SCALE = 2, DFT_ROWS = 4, DFT_COMPLEX_OUTPUT = 16, DFT_REAL_OUTPUT = 32,
    DFT_COMPLEX_INPUT = 64, DCT_INVERSE = DFT_INVERSE, DCT_ROWS = DFT_ROWS
};
enum NormTypes { NORM_INF = 1, NORM_L1 = 2, NORM_L2 = 4, NORM_L2SQR = 5, NORM_HAMMING = 6, NORM_HAMMING2 = 7, NORM_TYPE_MASK = 7, NORM_RELATIVE = 8, NORM_MINMAX = 32 };
enum CmpTypes { CMP_EQ = 0, CMP_GT = 1, CMP_GE = 2, CMP_LT = 3, CMP_LE = 4, CMP_NE = 5 };
enum GemmFlags { GEMM_1_T = 1, GEMM_2_T = 2, GEMM_3_T = 4 };
enum AlgorithmHint { ALGO_HINT_DEFAULT = 0, ALGO_HINT_ACCURATE = 1, ALGO_HINT_APPROX = 2 };

// ---------------------------------------------------------------------------------
// Basic geometric / value types
// ---------------------------------------------------------------------------------
template <typename _Tp> class Point_ {
public:
    typedef _Tp value_type;
    Point_() : x(0), y(0) {}
    Point_(_Tp _x, _Tp _y) : x(_x), y(_y) {}
    template <typename _Tp2> operator Point_<_Tp2>() const {
        return Point_<_Tp2>(saturate_cast<_Tp2>(x), saturate_cast<_Tp2>(y));
    }
    _Tp dot(const Point_& pt) const { return saturate_cast<_Tp>(x * pt.x + y * pt.y); }
    double ddot(const Point_& pt) const { return (double)x * (double)(pt.x) + (double)y * (double)(pt.y); }
    double cross(const Point_& pt) const { return (double)x * pt.y - (double)y * pt.x; }
    _Tp x, y;
};
typedef Point_<int> Point2i;
typedef Point_<int64> Point2l;
typedef Point_<float> Point2f;
typedef Point_<double> Point2d;
typedef Point2i Point;

template <typename _Tp> static inline Point_<_Tp>& operator+=(Point_<_Tp>& a, const Point_<_Tp>& b) { a.x += b.x; a.y += b.y; return a; }
template <typename _Tp> static inline Point_<_Tp>& operator-=(Point_<_Tp>& a, const Point_<_Tp>& b) { a.x -= b.x; a.y -= b.y; return a; }
template <typename _Tp> static inline Point_<_Tp>& operator*=(Point_<_Tp>& a, double b) { a.x = saturate_cast<_Tp>(a.x * b); a.y = saturate_cast<_Tp>(a.y * b); return a; }
template <typename _Tp> static inline Point_<_Tp>& operator/=(Point_<_Tp>& a, double b) { a.x = saturate_cast<_Tp>(a.x / b); a.y = saturate_cast<_Tp>(a.y / b); return a; }
template <typename _Tp> static inline bool operator==(const Point_<_Tp>& a, const Point_<_Tp>& b) { return a.x == b.x && a.y == b.y; }
template <typename _Tp> static inline bool operator!=(const Point_<_Tp>& a, const Point_<_Tp>& b) { return a.x != b.x || a.y != b.y; }
template <typename _Tp> static inline Point_<_Tp> operator+(const Point_<_Tp>& a, const Point_<_Tp>& b) { return Point_<_Tp>(saturate_cast<_Tp>(a.x + b.x), saturate_cast<_Tp>(a.y + b.y)); }
template <typename _Tp> static inline Point_<_Tp> operator-(const Point_<_Tp>& a, const Point_<_Tp>& b) { return Point_<_Tp>(saturate_cast<_Tp>(a.x - b.x), saturate_cast<_Tp>(a.y - b.y)); }
template <typename _Tp> static inline Point_<_Tp> operator-(const Point_<_Tp>& a) { return Point_<_Tp>(saturate_cast<_Tp>(-a.x), saturate_cast<_Tp>(-a.y)); }
template <typename _Tp> static inline Point_<_Tp> operator*(const Point_<_Tp>& a, double b) { return Point_<_Tp>(saturate_cast<_Tp>(a.x * b), saturate_cast<_Tp>(a.y * b)); }
template <typename _Tp> static inline Point_<_Tp> operator*(double a, const Point_<_Tp>& b) { return b * a; }
template <typename _Tp> static inline Point_<_Tp> operator/(const Point_<_Tp>& a, double b) { return Point_<_Tp>(saturate_cast<_Tp>(a.x / b), saturate_cast<_Tp>(a.y / b)); }
template <typename _Tp> static inline double norm(const Point_<_Tp>& pt) { return std::sqrt((double)pt.x * pt.x + (double)pt.y * pt.y); }
template <typename _Tp> static inline std::ostream& operator<<(std::ostream& o, const Point_<_Tp>& p) { return o << "[" << p.x << ", " << p.y << "]"; }

template <typename _Tp> class Point3_ {
public:
    typedef _Tp value_type;
    Point3_() : x(0), y(0), z(0) {}
    Point3_(_Tp _x, _Tp _y, _Tp _z) : x(_x), y(_y), z(_z) {}
    _Tp x, y, z;
};
typedef Point3_<int> Point3i;
typedef Point3_<float> Point3f;
typedef Point3_<double> Point3d;

template <typename _Tp> class Size_ {
public:
    typedef _Tp value_type;
    Size_() : width(0), height(0) {}
    Size_(_Tp _width, _Tp _height) : width(_width), height(_height) {}
    explicit Size_(const Point_<_Tp>& pt) : width(pt.x), height(pt.y) {}
    _Tp area() const { return width * height; }
    double aspectRatio() const { return width / static_cast<double>(height); }
    bool empty() const { return width <= 0 || height <= 0; }
    template <typename _Tp2> operator Size_<_Tp2>() const {
        return Size_<_Tp2>(saturate_cast<_Tp2>(width), saturate_cast<_Tp2>(height));
    }
    _Tp width, height;
};
typedef Size_<int> Size2i;
typedef Size_<int64> Size2l;
typedef Size_<float> Size2f;
typedef Size_<double> Size2d;
typedef Size2i Size;
template <typename _Tp> static inline bool operator==(const Size_<_Tp>& a, const Size_<_Tp>& b) { return a.width == b.width && a.height == b.height; }
template <typename _Tp> static inline bool operator!=(const Size_<_Tp>& a, const Size_<_Tp>& b) { return !(a == b); }
template <typename _Tp> static inline std::ostream& operator<<(std::ostream& o, const Size_<_Tp>& s) { return o << "[" << s.width << " x " << s.height << "]"; }

template <typename _Tp> class Rect_ {
public:
    typedef _Tp value_type;
    Rect_() : x(0), y(0), width(0), height(0) {}
    Rect_(_Tp _x, _Tp _y, _Tp _width, _Tp _height) : x(_x), y(_y), width(_width), height(_height) {}
    Rect_(const Point_<_Tp>& org, const Size_<_Tp>& sz) : x(org.x), y(org.y), width(sz.width), height(sz.height) {}
    Rect_(const Point_<_Tp>& pt1, const Point_<_Tp>& pt2) {
        x = std::min(pt1.x, pt2.x); y = std::min(pt1.y, pt2.y);
        width = std::max(pt1.x, pt2.x) - x; height = std::max(pt1.y, pt2.y) - y;
    }
    Point_<_Tp> tl() const { return Point_<_Tp>(x, y); }
    Point_<_Tp> br() const { return Point_<_Tp>(x + width, y + height); }
    Size_<_Tp> size() const { return Size_<_Tp>(width, height); }
    _Tp area() const { return width * height; }
    bool empty() const { return width <= 0 || height <= 0; }
    template <typename _Tp2> operator Rect_<_Tp2>() const {
        return Rect_<_Tp2>(saturate_cast<_Tp2>(x), saturate_cast<_Tp2>(y), saturate_cast<_Tp2>(width), saturate_cast<_Tp2>(height));
    }
    template <typename _Tp2> bool contains(const Point_<_Tp2>& pt) const {
        return x <= pt.x && pt.x < x + width && y <= pt.y && pt.y < y + height;
    }
    _Tp x, y, width, height;
};
typedef Rect_<int> Rect2i;
typedef Rect_<float> Rect2f;
typedef Rect_<double> Rect2d;
typedef Rect2i Rect;
template <typename _Tp> static inline bool operator==(const Rect_<_Tp>& a, const Rect_<_Tp>& b) { return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height; }
template <typename _Tp> static inline bool operator!=(const Rect_<_Tp>& a, const Rect_<_Tp>& b) { return !(a == b); }
template <typename _Tp> static inline Rect_<_Tp>& operator&=(Rect_<_Tp>& a, const Rect_<_Tp>& b) {
    if (a.empty() || b.empty()) { a = Rect_<_Tp>(); return a; }
    _Tp x1 = std::max(a.x, b.x), y1 = std::max(a.y, b.y);
    a.width = std::min(a.x + a.width, b.x + b.width) - x1;
    a.height = std::min(a.y + a.height, b.y + b.height) - y1;
    a.x = x1; a.y = y1;
    if (a.width <= 0 || a.height <= 0) a = Rect_<_Tp>();
    return a;
}
template <typename _Tp> static inline Rect_<_Tp> operator&(const Rect_<_Tp>& a, const Rect_<_Tp>& b) { Rect_<_Tp> c = a; return c &= b; }
template <typename _Tp> static inline std::ostream& operator<<(std::ostream& o, const Rect_<_Tp>& r) { return o << "[" << r.width << " x " << r.height << " from (" << r.x << ", " << r.y << ")]"; }

class Range {
public:
    Range() : start(0), end(0) {}
    Range(int _start, int _end) : start(_start), end(_end) {}
    int size() const { return end - start; }
    bool empty() const { return start == end; }
    static Range all() { return Range(INT_MIN, INT_MAX); }
    int start, end;
};
static inline bool operator==(const Range& a, const Range& b) { return a.start == b.start && a.end == b.end; }
static inline bool operator!=(const Range& a, const Range& b) { return !(a == b); }

template <typename _Tp, int cn> class Vec {
public:
    typedef _Tp value_type;
    enum { channels = cn };
    Vec() { for (int i = 0; i < cn; i++) val[i] = _Tp(0); }
    Vec(_Tp v0) { for (int i = 0; i < cn; i++) val[i] = _Tp(0); val[0] = v0; }
    Vec(_Tp v0, _Tp v1) { static_assert(cn >= 2, "bad size"); for (int i = 0; i < cn; i++) val[i] = _Tp(0); val[0] = v0; val[1] = v1; }
    Vec(_Tp v0, _Tp v1, _Tp v2) { static_assert(cn >= 3, "bad size"); for (int i = 0; i < cn; i++) val[i] = _Tp(0); val[0] = v0; val[1] = v1; val[2] = v2; }
    Vec(_Tp v0, _Tp v1, _Tp v2, _Tp v3) { static_assert(cn >= 4, "bad size"); for (int i = 0; i < cn; i++) val[i] = _Tp(0); val[0] = v0; val[1] = v1; val[2] = v2; val[3] = v3; }
    explicit Vec(const _Tp* values) { for (int i = 0; i < cn; i++) val[i] = values[i]; }
    static Vec all(_Tp alpha) { Vec v; for (int i = 0; i < cn; i++) v.val[i] = alpha; return v; }
    const _Tp& operator[](int i) const { return val[i]; }
    _Tp& operator[](int i) { return val[i]; }
    const _Tp& operator()(int i) const { return val[i]; }
    _Tp& operator()(int i) { return val[i]; }
    template <typename T2> operator Vec<T2, cn>() const { Vec<T2, cn> v; for (int i = 0; i < cn; i++) v.val[i] = saturate_cast<T2>(val[i]); return v; }
    _Tp val[cn];
};
template <typename _Tp, int cn> static inline bool operator==(const Vec<_Tp, cn>& a, const Vec<_Tp, cn>& b) { for (int i = 0; i < cn; i++) if (a.val[i] != b.val[i]) return false; return true; }
template <typename _Tp, int cn> static inline bool operator!=(const Vec<_Tp, cn>& a, const Vec<_Tp, cn>& b) { return !(a == b); }
typedef Vec<uchar, 2> Vec2b; typedef Vec<uchar, 3> Vec3b; typedef Vec<uchar, 4> Vec4b;
typedef Vec<short, 2> Vec2s; typedef Vec<short, 3> Vec3s; typedef Vec<short, 4> Vec4s;
typedef Vec<ushort, 2> Vec2w; typedef Vec<ushort, 3> Vec3w; typedef Vec<ushort, 4> Vec4w;
typedef Vec<int, 2> Vec2i; typedef Vec<int, 3> Vec3i; typedef Vec<int, 4> Vec4i;
typedef Vec<float, 2> Vec2f; typedef Vec<float, 3> Vec3f; typedef Vec<float, 4> Vec4f;
typedef Vec<double, 2> Vec2d; typedef Vec<double, 3> Vec3d; typedef Vec<double, 4> Vec4d;

template <typename _Tp> class Scalar_ : public Vec<_Tp, 4> {
public:
    Scalar_() : Vec<_Tp, 4>() {}
    Scalar_(_Tp v0, _Tp v1, _Tp v2 = 0, _Tp v3 = 0) : Vec<_Tp, 4>(v0, v1, v2, v3) {}
    Scalar_(_Tp v0) : Vec<_Tp, 4>(v0, 0, 0, 0) {}
    template <typename _Tp2, int cn> Scalar_(const Vec<_Tp2, cn>& v) {
        int i = 0;
        for (; i < (cn < 4 ? cn : 4); i++) this->val[i] = (_Tp)v.val[i];
        for (; i < 4; i++) this->val[i] = 0;
    }
    static Scalar_<_Tp> all(_Tp v0) { return Scalar_<_Tp>(v0, v0, v0, v0); }
    bool isReal() const { return this->val[1] == 0 && this->val[2] == 0 && this->val[3] == 0; }
    template <typename T2> operator Scalar_<T2>() const {
        return Scalar_<T2>(saturate_cast<T2>(this->val[0]), saturate_cast<T2>(this->val[1]), saturate_cast<T2>(this->val[2]), saturate_cast<T2>(this->val[3]));
    }
};
typedef Scalar_<double> Scalar;

class TermCriteria {
public:
    enum Type { COUNT = 1, MAX_ITER = COUNT, EPS = 2 };
    TermCriteria() : type(0), maxCount(0), epsilon(0) {}
    TermCriteria(int _type, int _maxCount, double _epsilon) : type(_type), maxCount(_maxCount), epsilon(_epsilon) {}
    bool isValid() const {
        const bool isCount = (type & COUNT) && maxCount > 0;
        const bool isEps = (type & EPS) && !cvIsNaN(epsilon);
        return isCount || isEps;
    }
    int type, maxCount;
    double epsilon;
};

// ---------------------------------------------------------------------------------
// DataType traits
// ---------------------------------------------------------------------------------
template <typename _Tp> class DataType {};
#define CVLITE_DEF_DATATYPE(T, d, c)                                                     \
    template <> class DataType<T> {                                                      \
    public:                                                                              \
        typedef T value_type;                                                            \
        enum { generic_type = 0, depth = d, channels = c, fmt = 0, type = CV_MAKETYPE(d, c) }; \
    };
CVLITE_DEF_DATATYPE(bool, CV_8U, 1)
CVLITE_DEF_DATATYPE(uchar, CV_8U, 1)
CVLITE_DEF_DATATYPE(schar, CV_8S, 1)
CVLITE_DEF_DATATYPE(char, CV_8S, 1)
CVLITE_DEF_DATATYPE(ushort, CV_16U, 1)
CVLITE_DEF_DATATYPE(short, CV_16S, 1)
CVLITE_DEF_DATATYPE(int, CV_32S, 1)
CVLITE_DEF_DATATYPE(float, CV_32F, 1)
CVLITE_DEF_DATATYPE(double, CV_64F, 1)
#undef CVLITE_DEF_DATATYPE
template <typename _Tp> class DataType<Point_<_Tp>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = 2, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp> class DataType<Point3_<_Tp>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = 3, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp> class DataType<Size_<_Tp>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = 2, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp> class DataType<Rect_<_Tp>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = 4, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp, int cn> class DataType<Vec<_Tp, cn>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = cn, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp> class DataType<Scalar_<_Tp>> {
public:
    enum { depth = DataType<_Tp>::depth, channels = 4, type = CV_MAKETYPE(depth, channels) };
};
template <typename _Tp> class DataDepth {
public:
    enum { value = DataType<_Tp>::depth };
};
template <typename _Tp> class Mat_;

// ---------------------------------------------------------------------------------
// Border interpolation (opencv2/core/base.hpp semantics)
// ---------------------------------------------------------------------------------
int borderInterpolate(int p, int len, int borderType);

// ---------------------------------------------------------------------------------
// Mat
// ---------------------------------------------------------------------------------
class Mat;
class MatExpr;
class _InputArray;
class _OutputArray;
class _InputOutputArray;
typedef const _InputArray& InputArray;
typedef InputArray InputArrayOfArrays;
typedef const _OutputArray& OutputArray;
typedef OutputArray OutputArrayOfArrays;
typedef const _InputOutputArray& InputOutputArray;
typedef InputOutputArray InputOutputArrayOfArrays;
InputOutputArray noArray();

// ---------------------------------------------------------------------------------
// InputArray / OutputArray proxies (Mat, Mat_<T>, MatExpr, std::vector<T>, Scalar, double)
// ---------------------------------------------------------------------------------
class _InputArray {
public:
    enum KindFlag {
        KIND_SHIFT = 16, FIXED_TYPE = 0x8000 << KIND_SHIFT, FIXED_SIZE = 0x4000 << KIND_SHIFT,
        KIND_MASK = 31 << KIND_SHIFT, NONE = 0 << KIND_SHIFT, MAT = 1 << KIND_SHIFT,
        MATX = 2 << KIND_SHIFT, STD_VECTOR = 3 << KIND_SHIFT, STD_VECTOR_MAT = 5 << KIND_SHIFT,
        EXPR = 6 << KIND_SHIFT
    };
    _InputArray() { init(NONE, nullptr); }
    _InputArray(const Mat& m) { init(MAT, &m); }
    template <typename _Tp> _InputArray(const Mat_<_Tp>& m) { init(MAT | FIXED_TYPE, &m); }
    _InputArray(const MatExpr& e);
    template <typename _Tp> _InputArray(const std::vector<_Tp>& vec) { initVec<_Tp>(STD_VECTOR | FIXED_TYPE, &vec); }
    _InputArray(const std::vector<Mat>& vec) { init(STD_VECTOR_MAT, &vec); }
    _InputArray(const Scalar& s);
    _InputArray(const double& val);
    template <typename _Tp, int n> _InputArray(const Vec<_Tp, n>& v);

    Mat getMat(int idx = -1) const;
    void getMatVector(std::vector<Mat>& mv) const;
    int kind() const { return flags & KIND_MASK; }
    Size size(int i = -1) const;
    int rows(int i = -1) const { return size(i).height; }
    int cols(int i = -1) const { return size(i).width; }
    size_t total(int i = -1) const { Size s = size(i); return (size_t)s.width * s.height; }
    int type(int i = -1) const;
    int depth(int i = -1) const { return CV_MAT_DEPTH(type(i)); }
    int channels(int i = -1) const { return CV_MAT_CN(type(i)); }
    int dims(int i = -1) const { return kind() == NONE ? 0 : 2; }
    bool empty() const;
    bool isMat() const { return kind() == MAT; }
    bool isVector() const { return kind() == STD_VECTOR || kind() == STD_VECTOR_MAT; }
    bool isMatx() const { return kind() == MATX; }
    bool isContinuous(int i = -1) const;
    bool isSubmatrix(int i = -1) const;
    void copyTo(const _OutputArray& arr) const;
    void copyTo(const _OutputArray& arr, const _InputArray& mask) const;
    void* getObj() const { return obj; }
    int getFlags() const { return flags; }

protected:
    void init(int _flags, const void* _obj) {
        flags = _flags; obj = (void*)_obj; vecType_ = -1; vecSize_ = nullptr; vecData_ = nullptr; vecResize_ = nullptr;
    }
    template <typename _Tp> void initVec(int _flags, const std::vector<_Tp>* v) {
        init(_flags, v);
        vecType_ = DataType<_Tp>::type;
        vecSize_ = [](const void* p) -> size_t { return ((const std::vector<_Tp>*)p)->size(); };
        vecData_ = [](void* p) -> void* { auto* vv = (std::vector<_Tp>*)p; return vv->empty() ? nullptr : (void*)vv->data(); };
        vecResize_ = [](void* p, size_t n) { ((std::vector<_Tp>*)p)->resize(n); };
    }
    int flags;
    void* obj;
    std::shared_ptr<Mat> tmp_;  // header for MatExpr / Scalar / Vec inputs
    int vecType_;
    size_t (*vecSize_)(const void*);
    void* (*vecData_)(void*);
    void (*vecResize_)(void*, size_t);
};

class _OutputArray : public _InputArray {
public:
    _OutputArray() { init(NONE, nullptr); }
    _OutputArray(Mat& m) { init(MAT, &m); }
    _OutputArray(const Mat& m) { init(MAT | FIXED_SIZE | FIXED_TYPE, &m); }
    template <typename _Tp> _OutputArray(Mat_<_Tp>& m) { init(MAT | FIXED_TYPE, &m); }
    template <typename _Tp> _OutputArray(const Mat_<_Tp>& m) { init(MAT | FIXED_TYPE | FIXED_SIZE, &m); }
    template <typename _Tp> _OutputArray(std::vector<_Tp>& vec) { initVec<_Tp>(STD_VECTOR | FIXED_TYPE, &vec); }
    template <typename _Tp> _OutputArray(const std::vector<_Tp>& vec) { initVec<_Tp>(STD_VECTOR | FIXED_TYPE | FIXED_SIZE, &vec); }
    _OutputArray(std::vector<Mat>& vec) { init(STD_VECTOR_MAT, &vec); }

    bool fixedSize() const { return (flags & FIXED_SIZE) == FIXED_SIZE; }
    bool fixedType() const { return (flags & FIXED_TYPE) == FIXED_TYPE; }
    bool needed() const { return kind() != NONE; }
    Mat& getMatRef(int i = -1) const;
    void create(Size sz, int type, int i = -1, bool allowTransposed = false, int fixedDepthMask = 0) const;
    void create(int rows, int cols, int type, int i = -1, bool allowTransposed = false, int fixedDepthMask = 0) const;
    void createSameSize(const _InputArray& arr, int mtype) const { create(arr.size(), mtype); }
    void release() const;
    void clear() const { release(); }
    void setTo(const _InputArray& value, const _InputArray& mask = _InputArray()) const;
    void assign(const Mat& m) const;
};

class _InputOutputArray : public _OutputArray {
public:
    _InputOutputArray() : _OutputArray() {}
    _InputOutputArray(Mat& m) : _OutputArray(m) {}
    _InputOutputArray(const Mat& m) : _OutputArray(m) {}
    template <typename _Tp> _InputOutputArray(Mat_<_Tp>& m) : _OutputArray(m) {}
    template <typename _Tp> _InputOutputArray(std::vector<_Tp>& vec) : _OutputArray(vec) {}
    template <typename _Tp> _InputOutputArray(const std::vector<_Tp>& vec) : _OutputArray(vec) {}
    _InputOutputArray(std::vector<Mat>& vec) : _OutputArray(vec) {}
};

struct MatSize {
    explicit MatSize(int* _p) : p(_p) {}
    int dims() const { return p[-1]; }
    Size operator()() const { return Size(p[1], p[0]); }
    const int& operator[](int i) const { return p[i]; }
    int& operator[](int i) { return p[i]; }
    operator const int*() const { return p; }
    bool operator==(const MatSize& sz) const { return p[-1] == sz.p[-1] && p[0] == sz.p[0] && p[1] == sz.p[1]; }
    bool operator!=(const MatSize& sz) const { return !(*this == sz); }
    int* p;
};
struct MatStep {
    MatStep() { p = buf; p[0] = p[1] = 0; }
    explicit MatStep(size_t s) { p = buf; p[0] = s; p[1] = 0; }
    const size_t& operator[](int i) const { return p[i]; }
    size_t& operator[](int i) { return p[i]; }
    operator size_t() const { return p[0]; }
    MatStep& operator=(size_t s) { p[0] = s; return *this; }
    size_t* p;
    size_t buf[2];
private:
    MatStep(const MatStep&);
    MatStep& operator=(const MatStep&);
};

class Mat {
public:
    enum { MAGIC_VAL = 0x42FF0000, AUTO_STEP = 0, CONTINUOUS_FLAG = (1 << 14), SUBMATRIX_FLAG = (1 << 15),
           MAGIC_MASK = 0xFFFF0000, TYPE_MASK = 0x00000FFF, DEPTH_MASK = 7 };

    Mat();
    Mat(int rows, int cols, int type);
    Mat(Size size, int type);
    Mat(int rows, int cols, int type, const Scalar& s);
    Mat(Size size, int type, const Scalar& s);
    Mat(int rows, int cols, int type, void* data, size_t step = AUTO_STEP);
    Mat(Size size, int type, void* data, size_t step = AUTO_STEP);
    Mat(const Mat& m);
    Mat(Mat&& m) noexcept;
    Mat(const Mat& m, const Range& rowRange, const Range& colRange = Range::all());
    Mat(const Mat& m, const Rect& roi);
    template <typename _Tp> explicit Mat(const std::vector<_Tp>& vec, bool copyData = false);
    template <typename _Tp> explicit Mat(const Point_<_Tp>& pt, bool copyData = true);
    Mat(const MatExpr& e);
    ~Mat();

    Mat& operator=(const Mat& m);
    Mat& operator=(Mat&& m) noexcept;
    Mat& operator=(const Scalar& s);
    Mat& operator=(const MatExpr& e);

    Mat row(int y) const { return Mat(*this, Range(y, y + 1), Range::all()); }
    Mat col(int x) const { return Mat(*this, Range::all(), Range(x, x + 1)); }
    Mat rowRange(int startrow, int endrow) const { return Mat(*this, Range(startrow, endrow), Range::all()); }
    Mat rowRange(const Range& r) const { return Mat(*this, r, Range::all()); }
    Mat colRange(int startcol, int endcol) const { return Mat(*this, Range::all(), Range(startcol, endcol)); }
    Mat colRange(const Range& r) const { return Mat(*this, Range::all(), r); }
    Mat operator()(Range rowRange, Range colRange) const { return Mat(*this, rowRange, colRange); }
    Mat operator()(const Rect& roi) const { return Mat(*this, roi); }

    Mat clone() const;
    void copyTo(OutputArray m) const;
    void copyTo(OutputArray m, InputArray mask) const;
    void convertTo(OutputArray m, int rtype, double alpha = 1, double beta = 0) const;
    Mat& setTo(InputArray value, InputArray mask = noArray());
    Mat reshape(int cn, int rows = 0) const;
    MatExpr t() const;
    MatExpr inv(int method = DECOMP_LU) const;
    MatExpr mul(InputArray m, double scale = 1) const;
    double dot(InputArray m) const;

    static MatExpr zeros(int rows, int cols, int type);
    static MatExpr zeros(Size size, int type);
    static MatExpr ones(int rows, int cols, int type);
    static MatExpr ones(Size size, int type);
    static MatExpr eye(int rows, int cols, int type);
    static MatExpr eye(Size size, int type);

    void create(int rows, int cols, int type);
    void create(Size size, int type) { create(size.height, size.width, type); }
    void release();
    void locateROI(Size& wholeSize, Point& ofs) const;
    Mat& adjustROI(int dtop, int dbottom, int dleft, int dright);

    bool isContinuous() const { return (flags & CONTINUOUS_FLAG) != 0; }
    bool isSubmatrix() const { return (flags & SUBMATRIX_FLAG) != 0; }
    size_t elemSize() const { return CV_ELEM_SIZE(flags); }
    size_t elemSize1() const { return CV_ELEM_SIZE1(flags); }
    int type() const { return CV_MAT_TYPE(flags); }
    int depth() const { return CV_MAT_DEPTH(flags); }
    int channels() const { return CV_MAT_CN(flags); }
    size_t step1(int i = 0) const { return step.p[i] / elemSize1(); }
    bool empty() const { return data == 0 || total() == 0; }
    size_t total() const { return dims <= 0 ? 0 : (size_t)rows * cols; }
    int checkVector(int elemChannels, int depth = -1, bool requireContinuous = true) const;

    uchar* ptr(int i0 = 0) { return data + step.p[0] * i0; }
    const uchar* ptr(int i0 = 0) const { return data + step.p[0] * i0; }
    uchar* ptr(int row, int col) { return data + step.p[0] * row + step.p[1] * col; }
    const uchar* ptr(int row, int col) const { return data + step.p[0] * row + step.p[1] * col; }
    template <typename _Tp> _Tp* ptr(int i0 = 0) { return (_Tp*)(data + step.p[0] * i0); }
    template <typename _Tp> const _Tp* ptr(int i0 = 0) const { return (const _Tp*)(data + step.p[0] * i0); }
    template <typename _Tp> _Tp* ptr(int row, int col) { return (_Tp*)(data + step.p[0] * row + step.p[1] * col); }
    template <typename _Tp> const _Tp* ptr(int row, int col) const { return (const _Tp*)(data + step.p[0] * row + step.p[1] * col); }

    template <typename _Tp> _Tp& at(int i0, int i1) { return ((_Tp*)(data + step.p[0] * i0))[i1]; }
    template <typename _Tp> const _Tp& at(int i0, int i1) const { return ((const _Tp*)(data + step.p[0] * i0))[i1]; }
    template <typename _Tp> _Tp& at(Point pt) { return ((_Tp*)(data + step.p[0] * pt.y))[pt.x]; }
    template <typename _Tp> const _Tp& at(Point pt) const { return ((const _Tp*)(data + step.p[0] * pt.y))[pt.x]; }
    template <typename _Tp> _Tp& at(int i0) {
        if (isContinuous() || size.p[0] == 1) return ((_Tp*)data)[i0];
        if (size.p[1] == 1) return *(_Tp*)(data + step.p[0] * i0);
        int i = i0 / cols, j = i0 - i * cols;
        return ((_Tp*)(data + step.p[0] * i))[j];
    }
    template <typename _Tp> const _Tp& at(int i0) const { return const_cast<Mat*>(this)->at<_Tp>(i0); }

    Size sizeOf() const { return Size(cols, rows); }

    int flags;
    int dims;
    int rows, cols;
    uchar* data;
    const uchar* datastart;
    const uchar* dataend;
    const uchar* datalimit;
    std::shared_ptr<uchar> u;  // owner of the buffer (null for user-provided data)
    MatSize size;
    MatStep step;

protected:
    void initEmpty();
    void updateContinuityFlag();
    void copyHeader(const Mat& m);
};

std::ostream& operator<<(std::ostream& out, const Mat& m);

template <typename _Tp> Mat::Mat(const std::vector<_Tp>& vec, bool copyData) : size(&rows) {
    initEmpty();
    if (vec.empty()) return;
    if (!copyData) {
        flags = MAGIC_VAL | DataType<_Tp>::type | CONTINUOUS_FLAG;
        dims = 2;
        rows = (int)vec.size();
        cols = 1;
        step.p[0] = sizeof(_Tp);
        step.p[1] = sizeof(_Tp);
        datastart = data = (uchar*)&vec[0];
        datalimit = dataend = datastart + rows * step.p[0];
    } else {
        Mat((int)vec.size(), 1, DataType<_Tp>::type, (uchar*)&vec[0]).copyTo(*this);
    }
}
template <typename _Tp> Mat::Mat(const Point_<_Tp>& pt, bool copyData) : size(&rows) {
    initEmpty();
    if (!copyData) {
        flags = MAGIC_VAL | DataType<_Tp>::type | CONTINUOUS_FLAG;
        dims = 2; rows = 2; cols = 1;
        step.p[0] = sizeof(_Tp); step.p[1] = sizeof(_Tp);
        datastart = data = (uchar*)&pt.x;
        datalimit = dataend = datastart + rows * step.p[0];
    } else {
        create(2, 1, DataType<_Tp>::type);
        ((_Tp*)data)[0] = pt.x;
        ((_Tp*)data)[1] = pt.y;
    }
}

// ---------------------------------------------------------------------------------
// MatExpr: OpenCV evaluates lazily; cvlite evaluates eagerly but keeps OpenCV's
// assignment semantics (assigning into an existing Mat of the same size/type writes
// into its buffer, exactly like MatOp::assign -> Mat::create does).
// ---------------------------------------------------------------------------------
class MatExpr {
public:
    MatExpr() {}
    explicit MatExpr(const Mat& m) : a(m) {}
    operator Mat() const { return a; }
    template <typename _Tp> operator Mat_<_Tp>() const;
    Size size() const { return Size(a.cols, a.rows); }
    int type() const { return a.type(); }
    MatExpr row(int y) const { return MatExpr(a.row(y)); }
    MatExpr col(int x) const { return MatExpr(a.col(x)); }
    MatExpr operator()(const Range& r, const Range& c) const { return MatExpr(a(r, c)); }
    MatExpr operator()(const Rect& roi) const { return MatExpr(a(roi)); }
    MatExpr t() const { return a.t(); }
    MatExpr inv(int method = DECOMP_LU) const { return a.inv(method); }
    MatExpr mul(InputArray m, double scale = 1) const;
    double dot(const Mat& m) const { return a.dot(m); }
    Mat a;
};


// ---- _InputArray members that need complete Mat / MatExpr ----
inline bool _InputArray::isContinuous(int) const { return kind() == MAT ? ((const Mat*)obj)->isContinuous() : true; }
inline bool _InputArray::isSubmatrix(int) const { return kind() == MAT ? ((const Mat*)obj)->isSubmatrix() : false; }
inline _InputArray::_InputArray(const MatExpr& e) { init(EXPR, &e); tmp_ = std::make_shared<Mat>(e.a); }
inline _InputArray::_InputArray(const Scalar& s) {
    init(MATX | FIXED_TYPE | FIXED_SIZE, &s);
    tmp_ = std::make_shared<Mat>(4, 1, CV_64F, (void*)s.val);
}
inline _InputArray::_InputArray(const double& val) {
    init(MATX | FIXED_TYPE | FIXED_SIZE, &val);
    tmp_ = std::make_shared<Mat>(1, 1, CV_64F, (void*)&val);
}
template <typename _Tp, int n> inline _InputArray::_InputArray(const Vec<_Tp, n>& v) {
    init(MATX | FIXED_TYPE | FIXED_SIZE, &v);
    tmp_ = std::make_shared<Mat>(n, 1, DataType<_Tp>::type, (void*)v.val);
}

MatExpr operator+(const Mat& a, const Mat& b);
MatExpr operator+(const Mat& a, const Scalar& s);
MatExpr operator+(const Scalar& s, const Mat& a);
MatExpr operator-(const Mat& a, const Mat& b);
MatExpr operator-(const Mat& a, const Scalar& s);
MatExpr operator-(const Scalar& s, const Mat& a);
MatExpr operator-(const Mat& m);
MatExpr operator*(const Mat& a, const Mat& b);
MatExpr operator*(const Mat& a, double s);
MatExpr operator*(double s, const Mat& a);
MatExpr operator/(const Mat& a, double s);
MatExpr operator/(double s, const Mat& a);
MatExpr operator/(const Mat& a, const Mat& b);
MatExpr operator<(const Mat& a, const Mat& b);
MatExpr operator<(const Mat& a, double s);
MatExpr operator<=(const Mat& a, const Mat& b);
MatExpr operator<=(const Mat& a, double s);
MatExpr operator==(const Mat& a, const Mat& b);
MatExpr operator==(const Mat& a, double s);
MatExpr operator!=(const Mat& a, const Mat& b);
MatExpr operator!=(const Mat& a, double s);
MatExpr operator>=(const Mat& a, const Mat& b);
MatExpr operator>=(const Mat& a, double s);
MatExpr operator>(const Mat& a, const Mat& b);
MatExpr operator>(const Mat& a, double s);
MatExpr operator&(const Mat& a, const Mat& b);
MatExpr operator&(const Mat& a, const Scalar& s);
MatExpr operator|(const Mat& a, const Mat& b);
MatExpr operator|(const Mat& a, const Scalar& s);
MatExpr operator^(const Mat& a, const Mat& b);
MatExpr operator~(const Mat& m);
// MatExpr overloads simply forward to the evaluated matrix
#define CVLITE_EXPR_BINOP(op)                                                                  \
    static inline MatExpr operator op(const MatExpr& a, const MatExpr& b) { return a.a op b.a; } \
    static inline MatExpr operator op(const MatExpr& a, const Mat& b) { return a.a op b; }      \
    static inline MatExpr operator op(const Mat& a, const MatExpr& b) { return a op b.a; }
CVLITE_EXPR_BINOP(+) CVLITE_EXPR_BINOP(-) CVLITE_EXPR_BINOP(*) CVLITE_EXPR_BINOP(/)
CVLITE_EXPR_BINOP(&) CVLITE_EXPR_BINOP(|) CVLITE_EXPR_BINOP(^)
#undef CVLITE_EXPR_BINOP
static inline MatExpr operator*(const MatExpr& a, double s) { return a.a * s; }
static inline MatExpr operator*(double s, const MatExpr& a) { return a.a * s; }
static inline MatExpr operator/(const MatExpr& a, double s) { return a.a / s; }
static inline MatExpr operator+(const MatExpr& a, const Scalar& s) { return a.a + s; }
static inline MatExpr operator-(const MatExpr& a, const Scalar& s) { return a.a - s; }
static inline MatExpr operator-(const MatExpr& a) { return -a.a; }
static inline MatExpr operator~(const MatExpr& a) { return ~a.a; }
static inline MatExpr operator>(const MatExpr& a, double s) { return a.a > s; }
static inline MatExpr operator<(const MatExpr& a, double s) { return a.a < s; }
Mat& operator+=(Mat& a, const Mat& b);
Mat& operator+=(Mat& a, const Scalar& s);
Mat& operator-=(Mat& a, const Mat& b);
Mat& operator-=(Mat& a, const Scalar& s);
Mat& operator*=(Mat& a, const Mat& b);
Mat& operator*=(Mat& a, double s);
Mat& operator/=(Mat& a, double s);
Mat& operator&=(Mat& a, const Mat& b);
Mat& operator|=(Mat& a, const Mat& b);
static inline Mat& operator+=(Mat& a, const MatExpr& b) { return a += b.a; }
static inline Mat& operator-=(Mat& a, const MatExpr& b) { return a -= b.a; }
static inline Mat& operator*=(Mat& a, const MatExpr& b) { return a *= b.a; }

// ---------------------------------------------------------------------------------
// Mat_<T>
// ---------------------------------------------------------------------------------
template <typename _Tp> class MatCommaInitializer_;
template <typename _Tp> class Mat_ : public Mat {
public:
    typedef _Tp value_type;
    Mat_() : Mat() { flags = (flags & ~CV_MAT_TYPE_MASK) | DataType<_Tp>::type; }
    Mat_(int _rows, int _cols) : Mat(_rows, _cols, DataType<_Tp>::type) {}
    Mat_(int _rows, int _cols, const _Tp& value) : Mat(_rows, _cols, DataType<_Tp>::type) { *this = value; }
    explicit Mat_(Size _sz) : Mat(_sz.height, _sz.width, DataType<_Tp>::type) {}
    Mat_(Size _sz, const _Tp& value) : Mat(_sz.height, _sz.width, DataType<_Tp>::type) { *this = value; }
    Mat_(int _rows, int _cols, _Tp* _data, size_t _step = AUTO_STEP) : Mat(_rows, _cols, DataType<_Tp>::type, _data, _step) {}
    Mat_(const Mat& m) : Mat() { flags = (flags & ~CV_MAT_TYPE_MASK) | DataType<_Tp>::type; *this = m; }
    Mat_(const Mat_& m) : Mat(m) {}
    Mat_(const Mat_& m, const Range& r, const Range& c = Range::all()) : Mat(m, r, c) {}
    Mat_(const Mat_& m, const Rect& roi) : Mat(m, roi) {}
    Mat_(const MatExpr& e) : Mat() { flags = (flags & ~CV_MAT_TYPE_MASK) | DataType<_Tp>::type; *this = e.a; }
    explicit Mat_(const std::vector<_Tp>& vec, bool copyData = false) : Mat(vec, copyData) {}
    Mat_(std::initializer_list<_Tp> list) : Mat((int)list.size(), 1, DataType<_Tp>::type) {
        std::copy(list.begin(), list.end(), (_Tp*)data);
    }
    Mat_(const MatCommaInitializer_<_Tp>& commaInitializer);

    Mat_& operator=(const Mat& m) {
        if (m.empty()) { release(); flags = (flags & ~CV_MAT_TYPE_MASK) | DataType<_Tp>::type; return *this; }
        if (DataType<_Tp>::type == m.type()) { Mat::operator=(m); return *this; }
        if (DataType<_Tp>::depth == m.depth()) {
            CV_Assert(DataType<_Tp>::channels == m.channels() || m.channels() == 1);
            Mat::operator=(m.reshape(DataType<_Tp>::channels, m.rows));
            return *this;
        }
        CV_Assert(DataType<_Tp>::channels == m.channels() || m.empty());
        m.convertTo(*this, type());
        return *this;
    }
    Mat_& operator=(const Mat_& m) { Mat::operator=(m); return *this; }
    Mat_& operator=(const _Tp& s) {
        for (int y = 0; y < rows; y++) { _Tp* p = (*this)[y]; for (int x = 0; x < cols; x++) p[x] = s; }
        return *this;
    }
    Mat_& operator=(const MatExpr& e) { Mat::operator=(e); return *this; }
    void create(int _rows, int _cols) { Mat::create(_rows, _cols, DataType<_Tp>::type); }
    void create(Size _sz) { Mat::create(_sz, DataType<_Tp>::type); }
    Mat_ clone() const { return Mat_(Mat::clone()); }
    size_t elemSize() const { return sizeof(_Tp); }
    size_t elemSize1() const { return sizeof(_Tp) / DataType<_Tp>::channels; }
    int type() const { return DataType<_Tp>::type; }
    int depth() const { return DataType<_Tp>::depth; }
    int channels() const { return DataType<_Tp>::channels; }
    size_t stepT(int i = 0) const { return step.p[i] / elemSize(); }
    _Tp* operator[](int y) { return (_Tp*)(data + y * step.p[0]); }
    const _Tp* operator[](int y) const { return (const _Tp*)(data + y * step.p[0]); }
    _Tp& operator()(int row, int col) { return ((_Tp*)(data + step.p[0] * row))[col]; }
    const _Tp& operator()(int row, int col) const { return ((const _Tp*)(data + step.p[0] * row))[col]; }
    _Tp& operator()(Point pt) { return ((_Tp*)(data + step.p[0] * pt.y))[pt.x]; }
    const _Tp& operator()(Point pt) const { return ((const _Tp*)(data + step.p[0] * pt.y))[pt.x]; }
    _Tp& operator()(int i0) { return this->at<_Tp>(i0); }
    const _Tp& operator()(int i0) const { return this->at<_Tp>(i0); }
    Mat_ operator()(const Range& r, const Range& c) const { return Mat_(*this, r, c); }
    Mat_ operator()(const Rect& roi) const { return Mat_(*this, roi); }
    Mat_ row(int y) const { return Mat_(*this, Range(y, y + 1), Range::all()); }
    Mat_ col(int x) const { return Mat_(*this, Range::all(), Range(x, x + 1)); }
    static MatExpr zeros(int r, int c) { return Mat::zeros(r, c, DataType<_Tp>::type); }
    static MatExpr zeros(Size s) { return Mat::zeros(s, DataType<_Tp>::type); }
    static MatExpr ones(int r, int c) { return Mat::ones(r, c, DataType<_Tp>::type); }
    static MatExpr ones(Size s) { return Mat::ones(s, DataType<_Tp>::type); }
    static MatExpr eye(int r, int c) { return Mat::eye(r, c, DataType<_Tp>::type); }
    static MatExpr eye(Size s) { return Mat::eye(s, DataType<_Tp>::type); }
};
typedef Mat_<uchar> Mat1b; typedef Mat_<Vec2b> Mat2b; typedef Mat_<Vec3b> Mat3b; typedef Mat_<Vec4b> Mat4b;
typedef Mat_<short> Mat1s; typedef Mat_<ushort> Mat1w;
typedef Mat_<int> Mat1i; typedef Mat_<Vec2i> Mat2i;
typedef Mat_<float> Mat1f; typedef Mat_<Vec2f> Mat2f; typedef Mat_<Vec3f> Mat3f;
typedef Mat_<double> Mat1d; typedef Mat_<Vec2d> Mat2d; typedef Mat_<Vec3d> Mat3d;

template <typename _Tp> MatExpr::operator Mat_<_Tp>() const { Mat_<_Tp> m; m = a; return m; }

template <typename _Tp> class MatCommaInitializer_ {
public:
    explicit MatCommaInitializer_(Mat_<_Tp>* _m) : m(*_m), idx(0) {}
    template <typename T2> MatCommaInitializer_<_Tp>& operator,(T2 v) {
        CV_Assert(idx < (int)m.total());
        m.template at<_Tp>(idx++) = saturate_cast<_Tp>(v);
        return *this;
    }
    operator Mat_<_Tp>() const { return m; }
    Mat_<_Tp> m;
    int idx;
};
template <typename _Tp> Mat_<_Tp>::Mat_(const MatCommaInitializer_<_Tp>& ci) : Mat(ci.m) {}
template <typename _Tp, typename T2> static inline MatCommaInitializer_<_Tp> operator<<(const Mat_<_Tp>& m, T2 val) {
    MatCommaInitializer_<_Tp> commaInitializer((Mat_<_Tp>*)&m);
    return (commaInitializer, val);
}

// ---------------------------------------------------------------------------------
// Core functions
// ---------------------------------------------------------------------------------
void bitwise_and(InputArray src1, InputArray src2, OutputArray dst, InputArray mask = noArray());
void bitwise_or(InputArray src1, InputArray src2, OutputArray dst, InputArray mask = noArray());
void bitwise_xor(InputArray src1, InputArray src2, OutputArray dst, InputArray mask = noArray());
void bitwise_not(InputArray src, OutputArray dst, InputArray mask = noArray());

double invert(InputArray src, OutputArray dst, int flags = DECOMP_LU);
bool solve(InputArray src1, InputArray src2, OutputArray dst, int flags = DECOMP_LU);
double determinant(InputArray mtx);
bool eigen(InputArray src, OutputArray eigenvalues, OutputArray eigenvectors = noArray());
void gemm(InputArray src1, InputArray src2, double alpha, InputArray src3, double beta, OutputArray dst, int flags = 0);
void transpose(InputArray src, OutputArray dst);
void mulTransposed(InputArray src, OutputArray dst, bool aTa, InputArray delta = noArray(), double scale = 1, int dtype = -1);
void SVDecomp(InputArray src, OutputArray w, OutputArray u, OutputArray vt, int flags = 0);
void SVBackSubst(InputArray w, InputArray u, InputArray vt, InputArray rhs, OutputArray dst);
void completeSymm(InputOutputArray m, bool lowerToUpper = false);
void setIdentity(InputOutputArray mtx, const Scalar& s = Scalar(1));

void add(InputArray src1, InputArray src2, OutputArray dst, InputArray mask = noArray(), int dtype = -1);
void subtract(InputArray src1, InputArray src2, OutputArray dst, InputArray mask = noArray(), int dtype = -1);
void multiply(InputArray src1, InputArray src2, OutputArray dst, double scale = 1, int dtype = -1);
void divide(InputArray src1, InputArray src2, OutputArray dst, double scale = 1, int dtype = -1);
void compare(InputArray src1, InputArray src2, OutputArray dst, int cmpop);
void absdiff(InputArray src1, InputArray src2, OutputArray dst);
void minMaxLoc(InputArray src, double* minVal, double* maxVal = 0, Point* minLoc = 0, Point* maxLoc = 0, InputArray mask = noArray());
double norm(InputArray src1, int normType = NORM_L2, InputArray mask = noArray());
double norm(InputArray src1, InputArray src2, int normType = NORM_L2, InputArray mask = noArray());
Scalar sum(InputArray src);
int countNonZero(InputArray src);
void copyMakeBorder(InputArray src, OutputArray dst, int top, int bottom, int left, int right, int borderType, const Scalar& value = Scalar());
void transform(InputArray src, OutputArray dst, InputArray m);
void perspectiveTransform(InputArray src, OutputArray dst, InputArray m);

int getOptimalDFTSize(int vecsize);
void dft(InputArray src, OutputArray dst, int flags = 0, int nonzeroRows = 0);
void idft(InputArray src, OutputArray dst, int flags = 0, int nonzeroRows = 0);
void mulSpectrums(InputArray a, InputArray b, OutputArray c, int flags, bool conjB = false);
void magnitude(InputArray x, InputArray y, OutputArray magnitude);

// Internal helpers shared between modules (exposed for tests).
void scalarToRawData(const Scalar& s, void* _buf, int type, int unroll_to);

class RNG {
public:
    enum { UNIFORM = 0, NORMAL = 1 };
    RNG() : state(0xffffffff) {}
    RNG(uint64 _state) : state(_state ? _state : 0xffffffff) {}
    unsigned next() {
        state = (uint64)(unsigned)state * /*CV_RNG_COEFF*/ 4164903690U + (unsigned)(state >> 32);
        return (unsigned)state;
    }
    operator uchar() { return (uchar)next(); }
    operator schar() { return (schar)next(); }
    operator ushort() { return (ushort)next(); }
    operator short() { return (short)next(); }
    operator unsigned() { return next(); }
    operator int() { return (int)next(); }
    operator float() { return next() * 2.3283064365386962890625e-10f; }
    operator double() {
        unsigned t = next();
        return (((uint64)t << 32) | next()) * 5.4210108624275221700372640043497e-20;
    }
    unsigned operator()() { return next(); }
    unsigned operator()(unsigned N) { return (unsigned)uniform(0, N); }
    int uniform(int a, int b) { return a == b ? a : (int)(next() % (b - a) + a); }
    float uniform(float a, float b) { return ((float)*this) * (b - a) + a; }
    double uniform(double a, double b) { return ((double)*this) * (b - a) + a; }
    uint64 state;
};

}  // namespace CVLITE_NAMESPACE
