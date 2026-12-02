// Internal helpers shared by filter.cpp and morph.cpp (not part of the public API).
#pragma once
#include "cvlite/core.hpp"
#include "cvlite/private.hpp"

#include <thread>
#include <vector>

namespace CVLITE_NAMESPACE {
namespace detail {

// ---------------------------------------------------------------------------------
// SIMD geometry of the OpenCV code that cvlite emulates.
//
// OpenCV picks, at run time, the widest instruction set a CPU-dispatched source file
// was compiled for.  Several filter kernels compute the SIMD part and the scalar tail
// of a row with *different* floating-point formulas, so the result of an element can
// depend on whether it lies in the vector part.  cvlite therefore needs the vector
// width OpenCV would use:
//   filter.simd.hpp    : SSE2 / SSE4_1 / AVX2              (x86), NEON 128-bit (ARM)
//   box_filter.simd.hpp: SSE2 / SSE4_1 / AVX2 / AVX512_SKX (x86)
// ---------------------------------------------------------------------------------
enum SimdModule { SIMD_FILTER = 0, SIMD_BOXFILTER = 1 };
// Register width in bytes (16, 32 or 64).
int simdBytes(SimdModule m);
// Number of worker threads OpenCV would use by default (cv::getNumThreads()).
int defaultNumThreads();

// ---------------------------------------------------------------------------------
// BorderedSource: the "virtual image" a FilterEngine sees.  The ROI is extended by
// pixels of the parent matrix (unless BORDER_ISOLATED) and, outside of the parent,
// by borderInterpolate() on the parent size or by a constant pixel.
// ---------------------------------------------------------------------------------
class BorderedSource {
public:
    // src       : filter input (may be a ROI)
    // ksize/anchor : kernel geometry (anchor already normalised)
    // borderType: border mode without BORDER_ISOLATED
    // isolated  : true -> parent pixels are ignored
    // constPix  : raw pixel (elemSize bytes) used for BORDER_CONSTANT
    // dst       : output matrix; if its memory overlaps src the source is copied first
    BorderedSource(const Mat& src, Size ksize, Point anchor, int borderType, bool isolated, const uchar* constPix,
                   const Mat* dst);

    // Writes (width + ksize.width - 1) pixels of the virtual row that feeds output row
    // (vy - anchor.y), i.e. whole-image row (roi.y - anchor.y + vy), vy in [0, height+kh-1).
    // Columns cover [roi.x - anchor.x + x0, roi.x - anchor.x + x0 + n) with x0 = col0.
    void row(int vy, uchar* out, int col0 = 0, int n = -1) const;
    // Pointer to the virtual row if it is a real (in-image) row and the requested span
    // lies completely inside the parent; nullptr otherwise.
    const uchar* directRow(int vy, int col0, int n) const;

    int width, height;  // ROI size
    int cn, esz, depth;
    Size ksize;
    Point anchor;
    Size whole;  // parent size used for border interpolation
    Point ofs;   // ROI offset inside the parent
    int borderType;

private:
    const uchar* pix(int wy, int wx) const {
        return base + (std::ptrdiff_t)(wy - y0) * (std::ptrdiff_t)step + (std::ptrdiff_t)(wx - x0) * esz;
    }
    Mat holder;          // private copy when src and dst overlap
    const uchar* base;   // address of whole-image pixel (x0, y0)
    size_t step;
    int x0, y0;
    std::vector<int> xtab;  // padded column -> whole-image column (-1 = constant)
    std::vector<uchar> cpix;
};

// Overlap test for in-place operations.
bool memOverlap(const Mat& a, const Mat& b);

// Worker threads cvlite itself uses (env CVLITE_NUM_THREADS, default: all CPUs).  This only
// changes speed: every parallel split used by cvlite is result-invariant.
int workerThreads();

// Runs f(a, b) on disjoint sub-ranges of [begin, end) in parallel (std::thread).
// All argument checking must happen before: exceptions must not escape f.
template <typename F>
void parallelFor(int begin, int end, int minChunk, F&& f) {
    int n = end - begin;
    if (n <= 0) return;
    int nt = std::min(workerThreads(), std::max(1, n / std::max(1, minChunk)));
    if (nt <= 1) {
        f(begin, end);
        return;
    }
    int chunk = (n + nt - 1) / nt;
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) {
        int a = begin + t * chunk, b = std::min(end, a + chunk);
        if (a < b) th.emplace_back([&f, a, b] { f(a, b); });
    }
    f(begin, std::min(end, begin + chunk));
    for (auto& t : th) t.join();
}

}  // namespace detail
}  // namespace CVLITE_NAMESPACE
