#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>

namespace vt {

static int depthOf(int t) { return CV_MAT_DEPTH(t); }

cvl::Mat toL(const cv::Mat& m) {
    if (m.empty()) return cvl::Mat();
    cvl::Mat r(m.rows, m.cols, m.type());
    for (int y = 0; y < m.rows; y++) std::memcpy(r.ptr(y), m.ptr(y), m.cols * m.elemSize());
    return r;
}
cv::Mat toC(const cvl::Mat& m) {
    if (m.empty()) return cv::Mat();
    cv::Mat r(m.rows, m.cols, m.type());
    for (int y = 0; y < m.rows; y++) std::memcpy(r.ptr(y), m.ptr(y), m.cols * m.elemSize());
    return r;
}

static long long ulpDist(double a, double b, bool isFloat) {
    if (a == b) return 0;
    if (std::isnan(a) || std::isnan(b)) return (std::isnan(a) && std::isnan(b)) ? 0 : LLONG_MAX;
    if (isFloat) {
        float fa = (float)a, fb = (float)b;
        int32_t ia, ib;
        std::memcpy(&ia, &fa, 4);
        std::memcpy(&ib, &fb, 4);
        if (ia < 0) ia = INT32_MIN - ia;
        if (ib < 0) ib = INT32_MIN - ib;
        return std::llabs((long long)ia - (long long)ib);
    }
    int64_t ia, ib;
    std::memcpy(&ia, &a, 8);
    std::memcpy(&ib, &b, 8);
    if (ia < 0) ia = INT64_MIN - ia;
    if (ib < 0) ib = INT64_MIN - ib;
    long double d = (long double)ia - (long double)ib;
    if (d < 0) d = -d;
    return d > 9e18L ? LLONG_MAX : (long long)d;
}

Diff compare(const cv::Mat& ref, const cv::Mat& got) {
    Diff d;
    if (ref.size() != got.size() || ref.type() != got.type()) {
        d.shapeOk = false;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "shape mismatch ref %dx%d t%d vs got %dx%d t%d", ref.cols, ref.rows, ref.type(), got.cols, got.rows, got.type());
        d.what = buf;
        return d;
    }
    cv::Mat a, b;
    ref.reshape(1).convertTo(a, CV_64F);
    got.reshape(1).convertTo(b, CV_64F);
    int depth = depthOf(ref.type());
    for (int y = 0; y < a.rows; y++) {
        const double* pa = a.ptr<double>(y);
        const double* pb = b.ptr<double>(y);
        for (int x = 0; x < a.cols; x++) {
            d.total++;
            double va = pa[x], vb = pb[x];
            bool same = (va == vb) || (std::isnan(va) && std::isnan(vb));
            if (depth == CV_32F || depth == CV_64F) {
                // bitwise check (distinguishes -0/+0 is not required)
                same = same;
            }
            if (!same) {
                d.mismatches++;
                double ad = std::fabs(va - vb);
                if (std::isnan(ad)) ad = INFINITY;
                d.maxAbs = std::max(d.maxAbs, ad);
                d.maxRel = std::max(d.maxRel, ad / std::max(1.0, std::fabs(va)));
                if (depth == CV_32F || depth == CV_64F) d.maxUlp = std::max(d.maxUlp, ulpDist(va, vb, depth == CV_32F));
            }
        }
    }
    return d;
}
Diff compare(const cv::Mat& ref, const cvl::Mat& got) { return compare(ref, toC(got)); }

std::vector<Result>& results() {
    static std::vector<Result> r;
    return r;
}
Result& record(const std::string& func, const std::string& name, const Diff& d, double tol, const std::string& note) {
    Result r;
    r.func = func;
    r.name = name;
    r.exact = d.exact();
    r.pass = d.shapeOk && (d.exact() || (tol >= 0 && d.maxAbs <= tol));
    r.maxAbs = d.maxAbs;
    r.maxUlp = d.maxUlp;
    r.mismatches = d.mismatches;
    r.total = d.total;
    r.note = note.empty() ? d.what : (d.what.empty() ? note : note + "; " + d.what);
    results().push_back(r);
    if (!r.pass)
        std::printf("  [FAIL] %s / %s : mismatches=%lld/%lld maxAbs=%g %s\n", func.c_str(), name.c_str(), d.mismatches, d.total, d.maxAbs, r.note.c_str());
    return results().back();
}
Result& recordBool(const std::string& func, const std::string& name, bool pass, bool exact, const std::string& note) {
    Result r;
    r.func = func;
    r.name = name;
    r.pass = pass;
    r.exact = exact && pass;
    r.note = note;
    r.total = 1;
    r.mismatches = exact ? 0 : 1;
    results().push_back(r);
    if (!pass) std::printf("  [FAIL] %s / %s : %s\n", func.c_str(), name.c_str(), note.c_str());
    return results().back();
}

std::vector<std::pair<std::string, TestFn>>& registry() {
    static std::vector<std::pair<std::string, TestFn>> r;
    return r;
}
Registrar::Registrar(const char* name, TestFn fn) { registry().push_back({name, fn}); }

std::string dataPath(const std::string& file) {
    const char* env = std::getenv("CVLITE_TEST_DATA");
    std::string dir = env ? env : CVLITE_TEST_DATA_DIR;
    if (!dir.empty() && dir.back() != '/') dir += '/';
    return dir + file;
}
cv::Mat loadGray(const std::string& file) { return cv::imread(dataPath(file), cv::IMREAD_GRAYSCALE); }
cv::Mat loadColor(const std::string& file) { return cv::imread(dataPath(file), cv::IMREAD_COLOR); }

cv::Mat randomMat(int rows, int cols, int type, uint64_t seed, double lo, double hi) {
    cv::Mat m(rows, cols, type);
    cv::RNG rng(seed);
    rng.fill(m, cv::RNG::UNIFORM, lo, hi);
    return m;
}

std::vector<std::pair<std::string, cv::Mat>> grayImages() {
    std::vector<std::pair<std::string, cv::Mat>> v;
    const char* names[] = {"lena.jpg", "baboon.jpg", "building.jpg", "graf1.png", "box_in_scene.png", "basketball1.png", "chessboard.png", "fruits.jpg"};
    for (const char* n : names) {
        cv::Mat g = loadGray(n);
        if (!g.empty()) v.push_back({n, g});
    }
    // synthetic: smoothed noise with odd size, and a flat/gradient image
    cv::Mat noise = randomMat(237, 311, CV_8UC1, 12345);
    cv::GaussianBlur(noise, noise, cv::Size(5, 5), 1.5);
    v.push_back({"synthetic_noise_311x237", noise});
    cv::Mat grad(97, 131, CV_8UC1);
    for (int y = 0; y < grad.rows; y++)
        for (int x = 0; x < grad.cols; x++) grad.at<uchar>(y, x) = (uchar)((x * 3 + y * 2) % 256);
    v.push_back({"synthetic_gradient_131x97", grad});
    return v;
}

double timeMs(const std::function<void()>& f, int reps) {
    std::vector<double> t;
    f();  // warm-up
    for (int i = 0; i < reps; i++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        f();
        auto t1 = std::chrono::high_resolution_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
bool benchEnabled() { return std::getenv("CVLITE_BENCH") != nullptr; }

}  // namespace vt

int main(int argc, char** argv) {
    std::string filter = argc > 1 ? argv[1] : "";
    if (const char* th = std::getenv("CVLITE_REF_THREADS")) cv::setNumThreads(std::atoi(th));
    std::printf("OpenCV reference: %s\n", cv::getVersionString().c_str());
    std::printf("cv::useOptimized=%d  IPP=%d  threads=%d\n", (int)cv::useOptimized(), (int)cv::ipp::useIPP(), cv::getNumThreads());
    for (auto& t : vt::registry()) {
        if (!filter.empty() && t.first.find(filter) == std::string::npos) continue;
        std::printf("== %s\n", t.first.c_str());
        std::fflush(stdout);
        try {
            t.second();
        } catch (const std::exception& e) {
            vt::recordBool(t.first, "exception", false, false, e.what());
        }
    }
    // Summary per function
    struct Agg { int n = 0, exact = 0, pass = 0; double maxAbs = 0; long long maxUlp = 0; long long mism = 0, total = 0; double msRef = 0, msLite = 0; int timed = 0; };
    std::map<std::string, Agg> agg;
    std::vector<std::string> order;
    for (auto& r : vt::results()) {
        if (!agg.count(r.func)) order.push_back(r.func);
        Agg& a = agg[r.func];
        a.n++;
        a.exact += r.exact;
        a.pass += r.pass;
        a.maxAbs = std::max(a.maxAbs, r.maxAbs);
        a.maxUlp = std::max(a.maxUlp, r.maxUlp);
        a.mism += r.mismatches;
        a.total += r.total;
        if (r.msRef >= 0) { a.msRef += r.msRef; a.msLite += r.msLite; a.timed++; }
    }
    std::printf("\n%-34s %6s %6s %6s %12s %10s %14s %s\n", "function", "cases", "exact", "pass", "maxAbsDiff", "maxULP", "elem-mismatch", "time ref/lite (ms)");
    int fails = 0;
    for (auto& f : order) {
        Agg& a = agg[f];
        fails += a.n - a.pass;
        char tbuf[64] = "";
        if (a.timed) std::snprintf(tbuf, sizeof(tbuf), "%.3f / %.3f", a.msRef, a.msLite);
        std::printf("%-34s %6d %6d %6d %12.4g %10lld %7lld/%-7lld %s\n", f.c_str(), a.n, a.exact, a.pass, a.maxAbs, a.maxUlp, a.mism, a.total, tbuf);
    }
    std::printf("\nTOTAL cases=%zu failures=%d\n", vt::results().size(), fails);
    return fails ? 1 : 0;
}
