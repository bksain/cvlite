// Verification of cv::resize (all interpolation modes, depths, channels, scales).
#include "test_common.hpp"

using namespace vt;

static std::string tn(int t) {
    static const char* d[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    return std::string(d[CV_MAT_DEPTH(t)]) + "C" + std::to_string(CV_MAT_CN(t));
}
static const char* interpName(int i) {
    static const char* n[] = {"NEAREST", "LINEAR", "CUBIC", "AREA", "LANCZOS4", "LINEAR_EXACT", "NEAREST_EXACT"};
    return n[i];
}
// Does OpenCV route this case through Intel IPP (when IPP is enabled)?  See hal/ipp/src/resize_ipp.cpp.
static bool ippRoutes(int depth, int interp) {
    if (interp == cv::INTER_LINEAR_EXACT && (depth == CV_32F || depth == CV_64F)) interp = cv::INTER_LINEAR;
    if (interp == cv::INTER_NEAREST || interp == cv::INTER_AREA || interp >= cv::INTER_LINEAR_EXACT) return false;
    if (depth == CV_8U && interp == cv::INTER_LINEAR) return false;
    if (depth == CV_64F && interp != cv::INTER_LINEAR) return false;
    if (depth == CV_8S || depth == CV_32S) return false;
    return true;
}

static void runCase(const std::string& func, const cv::Mat& src, const cvl::Mat& lsrc, cv::Size dsize, double fx, double fy,
                    int interp, const std::string& name, bool allowIppDiff) {
    cv::Mat dst;
    cvl::Mat ldst;
    try {
        cv::resize(src, dst, dsize, fx, fy, interp);
    } catch (const cv::Exception&) {
        return;  // unsupported combination in OpenCV
    }
    cvl::resize(lsrc, ldst, cvl::Size(dsize.width, dsize.height), fx, fy, interp);
    Diff d = compare(dst, ldst);
    bool viaIpp = allowIppDiff && cv::ipp::useIPP() && ippRoutes(src.depth(), interp);
    double tol = -1;
    if (viaIpp) tol = src.depth() == CV_32F || src.depth() == CV_64F ? 1e-3 : 1.0;
    record(func + (viaIpp ? " [IPP path]" : ""), name, d, tol, viaIpp ? "OpenCV used Intel IPP" : "");
}

VTEST(resize_matrix) {
    // Exhaustive-ish matrix against OpenCV's generic implementation (IPP disabled).
    bool ipp0 = cv::ipp::useIPP();
    cv::ipp::setUseIPP(false);
    int depths[] = {CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F};
    int interps[] = {cv::INTER_NEAREST, cv::INTER_LINEAR, cv::INTER_CUBIC, cv::INTER_AREA, cv::INTER_LANCZOS4,
                     cv::INTER_LINEAR_EXACT, cv::INTER_NEAREST_EXACT};
    struct Sc { int w, h; double fx, fy; } scales[] = {
        {0, 0, 0.5, 0.5}, {0, 0, 2.0, 2.0}, {0, 0, 1.0 / 3, 1.0 / 3}, {0, 0, 0.25, 0.25}, {0, 0, 0.73, 0.61},
        {0, 0, 1.37, 2.21}, {0, 0, 0.5, 2.0}, {0, 0, 3.0, 0.37}, {41, 29, 0, 0}, {120, 13, 0, 0}, {7, 5, 0, 0},
        {1, 1, 0, 0}, {200, 150, 0, 0}};
    for (int d : depths)
        for (int cn : {1, 2, 3, 4})
            for (int interp : interps)
                for (auto sc : scales) {
                    int t = CV_MAKETYPE(d, cn);
                    double lo = 0, hi = 256;
                    if (d == CV_8S) { lo = -128; hi = 128; }
                    if (d == CV_16U) hi = 65536;
                    if (d == CV_16S) { lo = -32768; hi = 32768; }
                    if (d == CV_32S) { lo = -1e6; hi = 1e6; }
                    if (d >= CV_32F) { lo = -1; hi = 2; }
                    cv::Mat src = randomMat(57, 83, t, 1 + d * 100 + cn * 10 + interp, lo, hi);
                    cvl::Mat lsrc = toL(src);
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "%s %s %dx%d->(%d,%d fx=%.3g fy=%.3g)", interpName(interp), tn(t).c_str(), src.cols,
                                  src.rows, sc.w, sc.h, sc.fx, sc.fy);
                    runCase("resize", src, lsrc, cv::Size(sc.w, sc.h), sc.fx, sc.fy, interp, nm, false);
                }
    cv::ipp::setUseIPP(ipp0);
}

VTEST(resize_real_images) {
    int interps[] = {cv::INTER_NEAREST, cv::INTER_LINEAR, cv::INTER_CUBIC, cv::INTER_AREA, cv::INTER_LANCZOS4,
                     cv::INTER_LINEAR_EXACT, cv::INTER_NEAREST_EXACT};
    double scales[] = {0.5, 0.25, 0.3333, 0.8, 1.5, 2.0, 0.6};
    for (int ippMode = 0; ippMode < 2; ippMode++) {
        bool ipp0 = cv::ipp::useIPP();
        cv::ipp::setUseIPP(ippMode == 1);
        for (auto& im : grayImages()) {
            cv::Mat col = im.first.find('.') != std::string::npos ? loadColor(im.first) : cv::Mat();
            for (int which = 0; which < 3; which++) {
                cv::Mat src = which == 0 ? im.second : which == 1 ? col : cv::Mat();
                if (which == 2) im.second.convertTo(src, CV_32F, 1.0 / 255);
                if (src.empty()) continue;
                cvl::Mat lsrc = toL(src);
                for (int interp : interps)
                    for (double s : scales) {
                        char nm[160];
                        std::snprintf(nm, sizeof(nm), "%s %s %s x%.4g %s", im.first.c_str(), tn(src.type()).c_str(), interpName(interp), s,
                                      ippMode ? "(IPP on)" : "(IPP off)");
                        runCase("resize", src, lsrc, cv::Size(), s, s, interp, nm, true);
                    }
                // ROI input
                cv::Rect r(5, 3, src.cols - 17, src.rows - 11);
                cvl::Mat lroi = lsrc(cvl::Rect(r.x, r.y, r.width, r.height));
                runCase("resize", src(r), lroi, cv::Size(), 0.5, 0.5, cv::INTER_LINEAR, im.first + " ROI linear x0.5", true);
                runCase("resize", src(r), lroi, cv::Size(320, 240), 0, 0, cv::INTER_AREA, im.first + " ROI area 320x240", true);
            }
        }
        cv::ipp::setUseIPP(ipp0);
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        struct B { int interp; double s; const char* n; } bs[] = {
            {cv::INTER_LINEAR, 0.5, "bench 1080p 8UC1 LINEAR x0.5"}, {cv::INTER_LINEAR, 0.37, "bench 1080p 8UC1 LINEAR x0.37"},
            {cv::INTER_AREA, 0.25, "bench 1080p 8UC1 AREA x0.25"}, {cv::INTER_CUBIC, 0.6, "bench 1080p 8UC1 CUBIC x0.6"}};
        for (auto b : bs) {
            cv::Mat d;
            cvl::Mat ld;
            Result& r = recordBool(std::string("resize ") + b.n, "timing", true, true);
            r.msRef = timeMs([&] { cv::resize(img, d, cv::Size(), b.s, b.s, b.interp); });
            r.msLite = timeMs([&] { cvl::resize(limg, ld, cvl::Size(), b.s, b.s, b.interp); });
        }
    }
}
