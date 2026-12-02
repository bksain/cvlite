// Verification harness: links real OpenCV (namespace cv) next to cvlite (namespace cvl).
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>

#include "cvlite/cvlite.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace vt {

// ---- conversions (deep copies) ----
cvl::Mat toL(const cv::Mat& m);
cv::Mat toC(const cvl::Mat& m);
template <typename T, typename U> std::vector<U> convVec(const std::vector<T>& v) {
    std::vector<U> r(v.size());
    static_assert(sizeof(T) == sizeof(U), "layout");
    if (!v.empty()) std::memcpy((void*)r.data(), (const void*)v.data(), v.size() * sizeof(T));
    return r;
}
inline std::vector<cvl::Point2f> toL(const std::vector<cv::Point2f>& v) { return convVec<cv::Point2f, cvl::Point2f>(v); }
inline std::vector<cv::Point2f> toC(const std::vector<cvl::Point2f>& v) { return convVec<cvl::Point2f, cv::Point2f>(v); }

// ---- comparison ----
struct Diff {
    bool shapeOk = true;       // same size / type
    long long mismatches = 0;  // elements that differ at all
    long long total = 0;
    double maxAbs = 0;         // max |ref - got|
    double maxRel = 0;         // max |ref - got| / max(1, |ref|)
    long long maxUlp = 0;      // for float/double outputs
    std::string what;
    bool exact() const { return shapeOk && mismatches == 0; }
};
Diff compare(const cv::Mat& ref, const cvl::Mat& got);
Diff compare(const cv::Mat& ref, const cv::Mat& got);

// ---- result registry ----
struct Result {
    std::string func, name;
    bool pass = false, exact = false;
    double maxAbs = 0;
    long long maxUlp = 0;
    long long mismatches = 0, total = 0;
    std::string note;
    double msRef = -1, msLite = -1;
};
std::vector<Result>& results();
// Records a comparison. tol < 0 means "must be bit-exact".
Result& record(const std::string& func, const std::string& name, const Diff& d, double tol = -1, const std::string& note = "");
Result& recordBool(const std::string& func, const std::string& name, bool pass, bool exact, const std::string& note = "");

typedef void (*TestFn)();
struct Registrar {
    Registrar(const char* name, TestFn fn);
};
std::vector<std::pair<std::string, TestFn>>& registry();
#define VTEST(name)                                         \
    static void name();                                     \
    static ::vt::Registrar registrar_##name(#name, name);   \
    static void name()

// ---- data ----
std::string dataPath(const std::string& file);
cv::Mat loadGray(const std::string& file);   // CV_8UC1 or empty if missing
cv::Mat loadColor(const std::string& file);  // CV_8UC3 or empty if missing
// A few natural grayscale test images (+ synthetic fallbacks), deterministic.
std::vector<std::pair<std::string, cv::Mat>> grayImages();
cv::Mat randomMat(int rows, int cols, int type, uint64_t seed, double lo = 0, double hi = 256);

// ---- timing: median wall time of `reps` runs in milliseconds ----
double timeMs(const std::function<void()>& f, int reps = 5);
bool benchEnabled();

}  // namespace vt
