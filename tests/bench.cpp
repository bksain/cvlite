// cvlite_bench: speed of every cvlite function vs the reference OpenCV on identical inputs.
//
//   cvlite_bench [--threads=1] [--filter=substr] [--min-runs=15] [--min-time=0.3]
//
// --threads=1 pins OpenCV to one thread (cv::setNumThreads(1)) and cvlite to one worker
// (CVLITE_NUM_THREADS=1, set before the first cvlite call because cvlite caches it).
// Without it both libraries use their default thread counts.
//
// Output: one TSV line per case on stdout
//   group  case  ocv_ms  ocv_noipp_ms  cvlite_ms  same_output  note
// tests/bench_report.py merges a 1-thread and a default-thread run into markdown.
// Every timing is the median of >= min-runs runs and >= min-time seconds, after one warm-up.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>

#include "cvlite/cvlite.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

int gMinRuns = 15;
double gMinTime = 0.3;
std::string gFilter;
std::string gDataDir;

// ---------------------------------------------------------------- conversions / compare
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
std::vector<cvl::Point2f> toL(const std::vector<cv::Point2f>& v) {
    std::vector<cvl::Point2f> r(v.size());
    for (size_t i = 0; i < v.size(); i++) r[i] = cvl::Point2f(v[i].x, v[i].y);
    return r;
}
// max |a-b| over all elements, -1 if shape/type differ, 0 if bit-identical
double maxDiff(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) return -1;
    if (a.empty()) return 0;
    cv::Mat da, db;
    a.reshape(1).convertTo(da, CV_64F);
    b.reshape(1).convertTo(db, CV_64F);
    double m = 0;
    for (int y = 0; y < da.rows; y++)
        for (int x = 0; x < da.cols; x++) {
            double u = da.at<double>(y, x), v = db.at<double>(y, x);
            if (u == v || (std::isnan(u) && std::isnan(v))) continue;
            double d = std::fabs(u - v);
            m = std::max(m, std::isnan(d) ? INFINITY : d);
        }
    return m;
}
double maxDiff(const cv::Mat& a, const cvl::Mat& b) { return maxDiff(a, toC(b)); }
std::string verdict(double dDefault, double dNoIpp) {
    char buf[96];
    if (dDefault == 0) return "yes";
    if (dNoIpp == 0) return "yes (=OpenCV w/o IPP)";
    if (dDefault < 0) return "NO (shape)";
    std::snprintf(buf, sizeof(buf), "NO max|d|=%.3g", dDefault);
    return buf;
}

// ---------------------------------------------------------------- timing
double medianMs(const std::function<void()>& f) {
    using clk = std::chrono::steady_clock;
    f();  // warm-up
    std::vector<double> t;
    auto start = clk::now();
    for (;;) {
        auto t0 = clk::now();
        f();
        auto t1 = clk::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        double total = std::chrono::duration<double>(t1 - start).count();
        if ((int)t.size() >= gMinRuns && total >= gMinTime) break;
        if (t.size() >= 100000) break;
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

struct Case {
    std::string group, name, note;
    std::function<void()> ocv, lite;
    std::function<std::string()> check;  // optional: run after timing
};

void run(const Case& c) {
    std::string full = c.group + " / " + c.name;
    if (!gFilter.empty() && full.find(gFilter) == std::string::npos) return;
    bool ipp = cv::ipp::useIPP();
    double tOcv = medianMs(c.ocv);
    cv::ipp::setUseIPP(false);
    double tOcvNoIpp = medianMs(c.ocv);
    cv::ipp::setUseIPP(ipp);
    double tLite = medianMs(c.lite);
    std::string same = c.check ? c.check() : "n/a";
    std::printf("%s\t%s\t%.4f\t%.4f\t%.4f\t%s\t%s\n", c.group.c_str(), c.name.c_str(), tOcv, tOcvNoIpp, tLite, same.c_str(),
                c.note.c_str());
    std::fflush(stdout);
}

// Runs the OpenCV function with IPP on and off and compares both to cvlite's output.
template <typename FC, typename FL>
std::function<std::string()> matCheck(FC ocvOnce, FL liteOnce) {
    return [=]() {
        bool ipp = cv::ipp::useIPP();
        cv::Mat a = ocvOnce();
        cv::ipp::setUseIPP(false);
        cv::Mat an = ocvOnce();
        cv::ipp::setUseIPP(ipp);
        cv::Mat b = toC(liteOnce());
        return verdict(maxDiff(a, b), maxDiff(an, b));
    };
}

// ---------------------------------------------------------------- inputs
cv::Mat loadGray(const std::string& f) { return cv::imread(gDataDir + "/" + f, cv::IMREAD_GRAYSCALE); }
cv::Mat loadColor(const std::string& f) { return cv::imread(gDataDir + "/" + f, cv::IMREAD_COLOR); }
cv::Mat sized(const cv::Mat& m, int w, int h) {
    cv::Mat r;
    cv::resize(m, r, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    bool oneThread = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--threads=1") oneThread = true;
        else if (a.rfind("--filter=", 0) == 0) gFilter = a.substr(9);
        else if (a.rfind("--min-runs=", 0) == 0) gMinRuns = std::atoi(a.c_str() + 11);
        else if (a.rfind("--min-time=", 0) == 0) gMinTime = std::atof(a.c_str() + 11);
        else if (a.rfind("--data=", 0) == 0) gDataDir = a.substr(7);
    }
    if (oneThread) {
        setenv("CVLITE_NUM_THREADS", "1", 1);  // before the first cvlite call (value is cached)
        cv::setNumThreads(1);
    }
    if (gDataDir.empty()) {
        const char* e = std::getenv("CVLITE_TEST_DATA");
        gDataDir = e ? e : CVLITE_TEST_DATA_DIR;
    }
    std::fprintf(stderr, "OpenCV %s, threads=%d, IPP=%d, cvlite threads=%s\n", CV_VERSION, cv::getNumThreads(), (int)cv::ipp::useIPP(),
                 oneThread ? "1" : "default");
    std::printf("#mode\t%s\t%d\n", oneThread ? "1T" : "MT", cv::getNumThreads());

    // ---- inputs
    cv::Mat building = loadGray("building.jpg"), lena = loadGray("lena.jpg"), buildingC = loadColor("building.jpg");
    if (building.empty() || lena.empty()) {
        std::fprintf(stderr, "test images not found in %s (use --data=<opencv>/samples/data)\n", gDataDir.c_str());
        return 2;
    }
    cv::Mat g1080 = sized(building, 1920, 1080), g720 = sized(building, 1280, 720), vga = sized(lena, 640, 480);
    cv::Mat c1080 = sized(buildingC, 1920, 1080);
    cv::Mat f1080;
    g1080.convertTo(f1080, CV_32F, 1.0 / 255);
    cvl::Mat Lg1080 = toL(g1080), Lg720 = toL(g720), Lvga = toL(vga), Lc1080 = toL(c1080), Lf1080 = toL(f1080);
    (void)g720;
    (void)Lg720;

    std::vector<Case> cases;

    // ======================================================== resize
    {
        struct R { const char* name; cv::Mat* src; cvl::Mat* lsrc; cv::Size dsize; double fx, fy; int interp; };
        static cv::Mat d;
        static cvl::Mat ld;
        R rs[] = {
            {"1080p 8U LINEAR x0.5", &g1080, &Lg1080, {}, 0.5, 0.5, cv::INTER_LINEAR},
            {"1080p 8U LINEAR dsize 710x400 (x0.37)", &g1080, &Lg1080, {710, 400}, 0, 0, cv::INTER_LINEAR},
            {"1080p 8U AREA x0.25", &g1080, &Lg1080, {}, 0.25, 0.25, cv::INTER_AREA},
            {"1080p 8U CUBIC x0.6", &g1080, &Lg1080, {}, 0.6, 0.6, cv::INTER_CUBIC},
            {"1080p 8U NEAREST x0.5", &g1080, &Lg1080, {}, 0.5, 0.5, cv::INTER_NEAREST},
            {"VGA 8U LINEAR upscale x2 (1280x960)", &vga, &Lvga, {1280, 960}, 0, 0, cv::INTER_LINEAR},
            {"1080p 8UC3 LINEAR x0.5", &c1080, &Lc1080, {}, 0.5, 0.5, cv::INTER_LINEAR},
            {"1080p 32F LINEAR x0.5", &f1080, &Lf1080, {}, 0.5, 0.5, cv::INTER_LINEAR},
        };
        for (const R& r : rs) {
            R rr = r;
            cases.push_back({"resize", r.name, "",
                             [rr] { cv::resize(*rr.src, d, rr.dsize, rr.fx, rr.fy, rr.interp); },
                             [rr] { cvl::resize(*rr.lsrc, ld, cvl::Size(rr.dsize.width, rr.dsize.height), rr.fx, rr.fy, rr.interp); },
                             matCheck([rr] { cv::Mat o; cv::resize(*rr.src, o, rr.dsize, rr.fx, rr.fy, rr.interp); return o; },
                                      [rr] { cvl::Mat o; cvl::resize(*rr.lsrc, o, cvl::Size(rr.dsize.width, rr.dsize.height), rr.fx, rr.fy, rr.interp); return o; })});
        }
    }

    // ======================================================== goodFeaturesToTrack
    {
        struct G { const char* name; cv::Mat* src; cvl::Mat* lsrc; bool harris; };
        G gs[] = {{"VGA max500 q0.01 minD10", &vga, &Lvga, false},
                  {"1080p max500 q0.01 minD10", &g1080, &Lg1080, false},
                  {"1080p Harris max500 q0.01 minD10", &g1080, &Lg1080, true}};
        for (const G& g : gs) {
            G gg = g;
            cases.push_back({"goodFeaturesToTrack", g.name, "",
                             [gg] { std::vector<cv::Point2f> c; cv::goodFeaturesToTrack(*gg.src, c, 500, 0.01, 10, cv::noArray(), 3, gg.harris, 0.04); },
                             [gg] { std::vector<cvl::Point2f> c; cvl::goodFeaturesToTrack(*gg.lsrc, c, 500, 0.01, 10, cvl::noArray(), 3, gg.harris, 0.04); },
                             matCheck([gg] { std::vector<cv::Point2f> c; cv::goodFeaturesToTrack(*gg.src, c, 500, 0.01, 10, cv::noArray(), 3, gg.harris, 0.04); return cv::Mat(c).clone(); },
                                      [gg] { std::vector<cvl::Point2f> c; cvl::goodFeaturesToTrack(*gg.lsrc, c, 500, 0.01, 10, cvl::noArray(), 3, gg.harris, 0.04); return cvl::Mat(c).clone(); })});
        }
    }

    // ======================================================== calcOpticalFlowPyrLK
    {
        struct Pair { const char* name; cv::Mat a, b; };
        static std::vector<Pair> pairs;
        pairs.push_back({"basketball 640x480", loadGray("basketball1.png"), loadGray("basketball2.png")});
        pairs.push_back({"graf1->3 640x480", sized(loadGray("graf1.png"), 640, 480), sized(loadGray("graf3.png"), 640, 480)});
        for (auto& p : pairs) {
            for (int npts : {500, 1000}) {
                std::vector<cv::Point2f> pts;
                cv::goodFeaturesToTrack(p.a, pts, npts, 0.0005, 3);
                struct L { int win, level; };
                for (L l : {L{21, 3}, L{15, 2}}) {
                    if (npts == 1000 && l.win == 15) continue;
                    auto A = std::make_shared<cv::Mat>(p.a), B = std::make_shared<cv::Mat>(p.b);
                    auto LA = std::make_shared<cvl::Mat>(toL(p.a)), LB = std::make_shared<cvl::Mat>(toL(p.b));
                    auto P = std::make_shared<std::vector<cv::Point2f>>(pts);
                    auto LP = std::make_shared<std::vector<cvl::Point2f>>(toL(pts));
                    cv::Size win(l.win, l.win);
                    int lev = l.level;
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "%s %zu pts win%d L%d", p.name, pts.size(), l.win, l.level);
                    char note[64];
                    std::snprintf(note, sizeof(note), "npts=%zu", pts.size());
                    cases.push_back({"calcOpticalFlowPyrLK", nm, note,
                                     [=] { std::vector<cv::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                           cv::calcOpticalFlowPyrLK(*A, *B, *P, n, s, e, win, lev); },
                                     [=] { std::vector<cvl::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                           cvl::calcOpticalFlowPyrLK(*LA, *LB, *LP, n, s, e, cvl::Size(win.width, win.height), lev); },
                                     [=]() -> std::string {
                                         std::vector<cv::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                         cv::calcOpticalFlowPyrLK(*A, *B, *P, n, s, e, win, lev);
                                         std::vector<cvl::Point2f> ln; std::vector<uchar> ls; std::vector<float> le;
                                         cvl::calcOpticalFlowPyrLK(*LA, *LB, *LP, ln, ls, le, cvl::Size(win.width, win.height), lev);
                                         double d1 = maxDiff(cv::Mat(n).reshape(1), toC(cvl::Mat(ln)).reshape(1));
                                         double d2 = maxDiff(cv::Mat(s), toC(cvl::Mat(ls)));
                                         double d3 = maxDiff(cv::Mat(e), toC(cvl::Mat(le)));
                                         double d = (d1 < 0 || d2 < 0 || d3 < 0) ? -1 : std::max(d1, std::max(d2, d3));
                                         return verdict(d, d);
                                     }});
                    if (l.win == 21) {
                        // prebuilt pyramids (pyramid construction excluded from the timing)
                        auto pyrA = std::make_shared<std::vector<cv::Mat>>(), pyrB = std::make_shared<std::vector<cv::Mat>>();
                        cv::buildOpticalFlowPyramid(*A, *pyrA, win, lev);
                        cv::buildOpticalFlowPyramid(*B, *pyrB, win, lev);
                        auto lpyrA = std::make_shared<std::vector<cvl::Mat>>(), lpyrB = std::make_shared<std::vector<cvl::Mat>>();
                        cvl::buildOpticalFlowPyramid(*LA, *lpyrA, cvl::Size(win.width, win.height), lev);
                        cvl::buildOpticalFlowPyramid(*LB, *lpyrB, cvl::Size(win.width, win.height), lev);
                        std::string nm2 = std::string(nm) + " (prebuilt pyramids)";
                        cases.push_back({"calcOpticalFlowPyrLK", nm2, note,
                                         [=] { std::vector<cv::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                               cv::calcOpticalFlowPyrLK(*pyrA, *pyrB, *P, n, s, e, win, lev); },
                                         [=] { std::vector<cvl::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                               cvl::calcOpticalFlowPyrLK(*lpyrA, *lpyrB, *LP, n, s, e, cvl::Size(win.width, win.height), lev); },
                                         [=]() -> std::string {
                                             std::vector<cv::Point2f> n; std::vector<uchar> s; std::vector<float> e;
                                             cv::calcOpticalFlowPyrLK(*pyrA, *pyrB, *P, n, s, e, win, lev);
                                             std::vector<cvl::Point2f> ln; std::vector<uchar> ls; std::vector<float> le;
                                             cvl::calcOpticalFlowPyrLK(*lpyrA, *lpyrB, *LP, ln, ls, le, cvl::Size(win.width, win.height), lev);
                                             double d1 = maxDiff(cv::Mat(n).reshape(1), toC(cvl::Mat(ln)).reshape(1));
                                             double d2 = maxDiff(cv::Mat(s), toC(cvl::Mat(ls)));
                                             return verdict(std::max(d1, d2), std::max(d1, d2));
                                         }});
                        if (npts == 500) {
                            std::string nm3 = std::string(p.name) + " buildOpticalFlowPyramid win21 L3";
                            cases.push_back({"calcOpticalFlowPyrLK", nm3, "pyramid only",
                                             [=] { std::vector<cv::Mat> pyr; cv::buildOpticalFlowPyramid(*A, pyr, win, lev); },
                                             [=] { std::vector<cvl::Mat> pyr; cvl::buildOpticalFlowPyramid(*LA, pyr, cvl::Size(win.width, win.height), lev); },
                                             matCheck([=] { std::vector<cv::Mat> pyr; cv::buildOpticalFlowPyramid(*A, pyr, win, lev); return pyr[2].clone(); },
                                                      [=] { std::vector<cvl::Mat> pyr; cvl::buildOpticalFlowPyramid(*LA, pyr, cvl::Size(win.width, win.height), lev); return pyr[2].clone(); })});
                        }
                    }
                }
            }
        }
    }

    // ======================================================== findHomography
    {
        auto synth = [](int n, double outlierRatio, uint64 seed, std::vector<cv::Point2f>& a, std::vector<cv::Point2f>& b) {
            cv::RNG rng(seed);
            cv::Matx33d H(0.9, 0.12, 30, -0.08, 1.05, -12, 2e-4, -1e-4, 1);
            a.clear(); b.clear();
            for (int i = 0; i < n; i++) {
                cv::Point2f p((float)rng.uniform(0., 640.), (float)rng.uniform(0., 480.));
                cv::Vec3d q = H * cv::Vec3d(p.x, p.y, 1);
                cv::Point2f r((float)(q[0] / q[2] + rng.gaussian(0.5)), (float)(q[1] / q[2] + rng.gaussian(0.5)));
                if (rng.uniform(0., 1.) < outlierRatio) r = cv::Point2f((float)rng.uniform(0., 640.), (float)rng.uniform(0., 480.));
                a.push_back(p);
                b.push_back(r);
            }
        };
        struct HC { std::string name; std::vector<cv::Point2f> a, b; int method; double th; };
        std::vector<HC> hs;
        for (int n : {100, 500, 2000}) {
            HC h;
            synth(n, 0.3, 1000 + n, h.a, h.b);
            h.name = "RANSAC th=2.0 N=" + std::to_string(n) + " 30% outliers";
            h.method = cv::RANSAC; h.th = 2.0;
            hs.push_back(h);
        }
        {
            cv::Mat g1 = sized(loadGray("graf1.png"), 640, 480), g3 = sized(loadGray("graf3.png"), 640, 480);
            std::vector<cv::Point2f> p0, p1, q0, q1;
            std::vector<uchar> st;
            std::vector<float> er;
            cv::goodFeaturesToTrack(g1, p0, 1000, 0.001, 5);
            cv::calcOpticalFlowPyrLK(g1, g3, p0, p1, st, er);
            for (size_t i = 0; i < p0.size(); i++) if (st[i]) { q0.push_back(p0[i]); q1.push_back(p1[i]); }
            HC h{"RANSAC th=2.0 real GFTT+LK graf1->graf3 N=" + std::to_string(q0.size()), q0, q1, cv::RANSAC, 2.0};
            hs.push_back(h);
        }
        {
            HC h;
            synth(500, 0.3, 77, h.a, h.b);
            h.name = "LMEDS N=500 30% outliers"; h.method = cv::LMEDS; h.th = 0;
            hs.push_back(h);
            HC h0;
            synth(500, 0.0, 78, h0.a, h0.b);
            h0.name = "method 0 (least squares) N=500 inliers"; h0.method = 0; h0.th = 0;
            hs.push_back(h0);
        }
        for (auto& h : hs) {
            auto A = std::make_shared<std::vector<cv::Point2f>>(h.a), B = std::make_shared<std::vector<cv::Point2f>>(h.b);
            auto LA = std::make_shared<std::vector<cvl::Point2f>>(toL(h.a)), LB = std::make_shared<std::vector<cvl::Point2f>>(toL(h.b));
            int m = h.method;
            double th = h.th;
            cases.push_back({"findHomography", h.name, "",
                             [=] { cv::Mat mask; cv::Mat H = cv::findHomography(*A, *B, m, th, mask); },
                             [=] { cvl::Mat mask; cvl::Mat H = cvl::findHomography(*LA, *LB, m, th, mask); },
                             [=]() -> std::string {
                                 cv::Mat mask; cv::Mat H = cv::findHomography(*A, *B, m, th, mask);
                                 cvl::Mat lmask; cvl::Mat LH = cvl::findHomography(*LA, *LB, m, th, lmask);
                                 double d = std::max(maxDiff(H, LH), maxDiff(mask, lmask));
                                 return verdict(d, d);
                             }});
        }
    }

    // ======================================================== convertTo
    {
        static cv::Mat d;
        static cvl::Mat ld;
        cv::Mat s16;
        g1080.convertTo(s16, CV_16S, 100, -12000);
        cv::Mat f255;
        f1080.convertTo(f255, CV_32F, 255.0);
        struct C { const char* name; cv::Mat src; int type; double a, b; };
        C cs[] = {{"1080p 8U->32F x1/255", g1080, CV_32F, 1.0 / 255, 0},
                  {"1080p 32F->8U (values 0..255)", f255, CV_8U, 1, 0},
                  {"1080p 8U->8U alpha=1.5 beta=10", g1080, CV_8U, 1.5, 10},
                  {"1080p 16S->32F", s16, CV_32F, 1, 0},
                  {"1080p 8UC3->32FC3", c1080, CV_32F, 1, 0}};
        for (const C& c : cs) {
            auto S = std::make_shared<cv::Mat>(c.src);
            auto LS = std::make_shared<cvl::Mat>(toL(c.src));
            int t = c.type;
            double a = c.a, b = c.b;
            cases.push_back({"Mat::convertTo", c.name, "",
                             [=] { S->convertTo(d, t, a, b); },
                             [=] { LS->convertTo(ld, t, a, b); },
                             matCheck([=] { cv::Mat o; S->convertTo(o, t, a, b); return o; },
                                      [=] { cvl::Mat o; LS->convertTo(o, t, a, b); return o; })});
        }
    }

    // ======================================================== Mat::inv
    {
        const int BATCH = 10000;
        struct I { const char* name; int n, type, method; };
        I is[] = {{"3x3 64F LU (x10000)", 3, CV_64F, cv::DECOMP_LU},
                  {"3x3 32F LU (x10000)", 3, CV_32F, cv::DECOMP_LU},
                  {"6x6 64F LU (x10000)", 6, CV_64F, cv::DECOMP_LU},
                  {"3x3 64F SVD (x10000)", 3, CV_64F, cv::DECOMP_SVD}};
        for (const I& in : is) {
            auto mats = std::make_shared<std::vector<cv::Mat>>();
            auto lmats = std::make_shared<std::vector<cvl::Mat>>();
            cv::RNG rng(5);
            for (int k = 0; k < 64; k++) {
                cv::Mat A(in.n, in.n, CV_64F);
                rng.fill(A, cv::RNG::UNIFORM, -1, 1);
                A += cv::Mat::eye(in.n, in.n, CV_64F) * 2.0;
                A.convertTo(A, in.type);
                mats->push_back(A);
                lmats->push_back(toL(A));
            }
            int method = in.method;
            cases.push_back({"Mat::inv", in.name, "ms per 10000 calls",
                             [=] { for (int i = 0; i < BATCH; i++) { cv::Mat r = (*mats)[i & 63].inv(method); } },
                             [=] { for (int i = 0; i < BATCH; i++) { cvl::Mat r = (*lmats)[i & 63].inv(method); } },
                             [=]() -> std::string {
                                 double d = 0;
                                 for (int i = 0; i < 64; i++) {
                                     cv::Mat r = (*mats)[i].inv(method);
                                     cvl::Mat lr = (*lmats)[i].inv(method);
                                     d = std::max(d, maxDiff(r, lr));
                                 }
                                 return verdict(d, d);
                             }});
        }
    }

    // ======================================================== Mat ops
    {
        static cv::Mat d;
        static cvl::Mat ld;
        auto mask = std::make_shared<cv::Mat>(1080, 1920, CV_8U);
        cv::randu(*mask, 0, 2);
        auto lmask = std::make_shared<cvl::Mat>(toL(*mask));
        auto G = std::make_shared<cv::Mat>(g1080);
        auto LG = std::make_shared<cvl::Mat>(Lg1080);
        auto C3 = std::make_shared<cv::Mat>(c1080.clone());
        auto LC3 = std::make_shared<cvl::Mat>(toL(c1080));
        cases.push_back({"Mat ops", "construct 1920x1080 8UC1 (alloc)", "",
                         [] { cv::Mat m(1080, 1920, CV_8UC1); },
                         [] { cvl::Mat m(1080, 1920, CV_8UC1); }, nullptr});
        cases.push_back({"Mat ops", "clone 1080p 8UC1", "",
                         [=] { cv::Mat m = G->clone(); }, [=] { cvl::Mat m = LG->clone(); },
                         matCheck([=] { return G->clone(); }, [=] { return LG->clone(); })});
        cases.push_back({"Mat ops", "copyTo with mask 1080p 8UC1", "",
                         [=] { G->copyTo(d, *mask); }, [=] { LG->copyTo(ld, *lmask); },
                         matCheck([=] { cv::Mat o; G->copyTo(o, *mask); return o; }, [=] { cvl::Mat o; LG->copyTo(o, *lmask); return o; })});
        cases.push_back({"Mat ops", "ROI 1000x600 clone (non-continuous)", "",
                         [=] { cv::Mat m = (*G)(cv::Rect(300, 200, 1000, 600)).clone(); },
                         [=] { cvl::Mat m = (*LG)(cvl::Rect(300, 200, 1000, 600)).clone(); },
                         matCheck([=] { return (*G)(cv::Rect(300, 200, 1000, 600)).clone(); }, [=] { return (*LG)(cvl::Rect(300, 200, 1000, 600)).clone(); })});
        cases.push_back({"Mat ops", "setTo Scalar 1080p 8UC3", "",
                         [=] { C3->setTo(cv::Scalar(1, 2, 3)); }, [=] { LC3->setTo(cvl::Scalar(1, 2, 3)); },
                         matCheck([=] { cv::Mat o = c1080.clone(); o.setTo(cv::Scalar(1, 2, 3)); return o; },
                                  [=] { cvl::Mat o = toL(c1080); o.setTo(cvl::Scalar(1, 2, 3)); return o; })});
        cases.push_back({"Mat ops", "setTo with mask 1080p 8UC1", "",
                         [=] { d = G->clone(); d.setTo(cv::Scalar(7), *mask); },
                         [=] { ld = LG->clone(); ld.setTo(cvl::Scalar(7), *lmask); },
                         matCheck([=] { cv::Mat o = G->clone(); o.setTo(cv::Scalar(7), *mask); return o; },
                                  [=] { cvl::Mat o = LG->clone(); o.setTo(cvl::Scalar(7), *lmask); return o; })});
        // A*B 3x3 double (homography composition), batch
        auto A = std::make_shared<std::vector<cv::Mat>>();
        auto LA = std::make_shared<std::vector<cvl::Mat>>();
        cv::RNG rng(9);
        for (int k = 0; k < 64; k++) {
            cv::Mat m(3, 3, CV_64F);
            rng.fill(m, cv::RNG::UNIFORM, -2, 2);
            A->push_back(m);
            LA->push_back(toL(m));
        }
        cases.push_back({"Mat ops", "A*B 3x3 64F (x10000)", "ms per 10000 products",
                         [=] { for (int i = 0; i < 10000; i++) { cv::Mat r = (*A)[i & 63] * (*A)[(i + 1) & 63]; } },
                         [=] { for (int i = 0; i < 10000; i++) { cvl::Mat r = (*LA)[i & 63] * (*LA)[(i + 1) & 63]; } },
                         [=]() -> std::string {
                             double dd = 0;
                             for (int i = 0; i < 64; i++) {
                                 cv::Mat r = (*A)[i] * (*A)[(i + 1) & 63];
                                 cvl::Mat lr = (*LA)[i] * (*LA)[(i + 1) & 63];
                                 dd = std::max(dd, maxDiff(r, lr));
                             }
                             return verdict(dd, dd);
                         }});
    }

    // ======================================================== GaussianBlur
    {
        static cv::Mat d;
        static cvl::Mat ld;
        struct B { const char* name; cv::Mat* src; cvl::Mat* lsrc; int k; double s; };
        B bs[] = {{"1080p 8U 3x3 sigma0", &g1080, &Lg1080, 3, 0},
                  {"1080p 8U 5x5 sigma1.1", &g1080, &Lg1080, 5, 1.1},
                  {"1080p 8U 7x7 sigma2", &g1080, &Lg1080, 7, 2},
                  {"1080p 8U 11x11 sigma0", &g1080, &Lg1080, 11, 0},
                  {"1080p 8U ksize0 sigma3 (19x19)", &g1080, &Lg1080, 0, 3},
                  {"1080p 32F 5x5 sigma1.1", &f1080, &Lf1080, 5, 1.1},
                  {"1080p 8UC3 5x5 sigma1.1", &c1080, &Lc1080, 5, 1.1}};
        for (const B& b : bs) {
            B bb = b;
            cases.push_back({"GaussianBlur", b.name, "",
                             [bb] { cv::GaussianBlur(*bb.src, d, cv::Size(bb.k, bb.k), bb.s); },
                             [bb] { cvl::GaussianBlur(*bb.lsrc, ld, cvl::Size(bb.k, bb.k), bb.s); },
                             matCheck([bb] { cv::Mat o; cv::GaussianBlur(*bb.src, o, cv::Size(bb.k, bb.k), bb.s); return o; },
                                      [bb] { cvl::Mat o; cvl::GaussianBlur(*bb.lsrc, o, cvl::Size(bb.k, bb.k), bb.s); return o; })});
        }
    }

    // ======================================================== phaseCorrelate
    {
        // Inputs must be copied per call: phaseCorrelate multiplies the window into its inputs in place
        // when no padding is needed (OpenCV behaviour, reproduced by cvlite). The copy is in both timings.
        struct P { const char* name; int w, h, type; };
        P ps[] = {{"32F 256x256 + Hanning", 256, 256, CV_32F}, {"32F 512x512 + Hanning", 512, 512, CV_32F},
                  {"32F 640x480 (VGA) + Hanning", 640, 480, CV_32F}, {"64F 256x256 + Hanning", 256, 256, CV_64F}};
        for (const P& p : ps) {
            cv::Mat base = f1080(cv::Rect(400, 200, p.w, p.h)).clone();
            cv::Mat sh;
            cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 3.3, 0, 1, -2.7);
            cv::warpAffine(base, sh, M, base.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
            auto a = std::make_shared<cv::Mat>(), b = std::make_shared<cv::Mat>(), win = std::make_shared<cv::Mat>();
            base.convertTo(*a, p.type);
            sh.convertTo(*b, p.type);
            cv::createHanningWindow(*win, a->size(), p.type);
            auto la = std::make_shared<cvl::Mat>(toL(*a)), lb = std::make_shared<cvl::Mat>(toL(*b)), lwin = std::make_shared<cvl::Mat>(toL(*win));
            cases.push_back({"phaseCorrelate", p.name, "incl. input copies",
                             [=] { cv::Mat x = a->clone(), y = b->clone(); double r; cv::phaseCorrelate(x, y, *win, &r); },
                             [=] { cvl::Mat x = la->clone(), y = lb->clone(); double r; cvl::phaseCorrelate(x, y, *lwin, &r); },
                             matCheck([=] { cv::Mat x = a->clone(), y = b->clone(); double r; cv::Point2d s = cv::phaseCorrelate(x, y, *win, &r);
                                            return cv::Mat((cv::Mat_<double>(1, 3) << s.x, s.y, r)); },
                                      [=] { cvl::Mat x = la->clone(), y = lb->clone(); double r; cvl::Point2d s = cvl::phaseCorrelate(x, y, *lwin, &r);
                                            return cvl::Mat((cvl::Mat_<double>(1, 3) << s.x, s.y, r)); })});
        }
    }

    // ======================================================== floodFill
    {
        // The image (and mask) is reset before every call with plain memcpy/memset for both
        // libraries, so the timing is floodFill itself plus an identical ~0.2 ms reset.
        struct F { const char* name; cv::Point seed; int lo, flags; bool useMask; };
        F fs[] = {{"1080p 4-conn floating lo=up=3", {960, 540}, 3, 4, false},
                  {"1080p 8-conn floating lo=up=10 (large region)", {960, 540}, 10, 8, false},
                  {"1080p 8-conn FIXED_RANGE lo=up=20", {960, 540}, 20, 8 | cv::FLOODFILL_FIXED_RANGE, false},
                  {"1080p 8-conn mask MASK_ONLY lo=up=8", {960, 540}, 8, 8 | cv::FLOODFILL_MASK_ONLY | (255 << 8), true},
                  {"1080p 4-conn lo=up=0 (small region)", {100, 100}, 0, 4, false}};
        auto G = std::make_shared<cv::Mat>(g1080);
        auto LG = std::make_shared<cvl::Mat>(Lg1080);
        auto work = std::make_shared<cv::Mat>(g1080.clone());
        auto lwork = std::make_shared<cvl::Mat>(Lg1080.clone());
        auto mask = std::make_shared<cv::Mat>(1082, 1922, CV_8U);
        auto lmask = std::make_shared<cvl::Mat>(1082, 1922, CV_8U);
        for (const F& f : fs) {
            F ff = f;
            cases.push_back({"floodFill", f.name, "incl. image/mask reset",
                             [=] {
                                 // identical raw resets for both libraries (memcpy/memset)
                                 std::memcpy(work->data, G->data, G->total());
                                 if (ff.useMask) { std::memset(mask->data, 0, mask->total()); cv::floodFill(*work, *mask, ff.seed, cv::Scalar(255), nullptr, cv::Scalar(ff.lo), cv::Scalar(ff.lo), ff.flags); }
                                 else cv::floodFill(*work, ff.seed, cv::Scalar(255), nullptr, cv::Scalar(ff.lo), cv::Scalar(ff.lo), ff.flags);
                             },
                             [=] {
                                 std::memcpy(lwork->data, LG->data, LG->total());
                                 if (ff.useMask) { std::memset(lmask->data, 0, lmask->total()); cvl::floodFill(*lwork, *lmask, cvl::Point(ff.seed.x, ff.seed.y), cvl::Scalar(255), nullptr, cvl::Scalar(ff.lo), cvl::Scalar(ff.lo), ff.flags); }
                                 else cvl::floodFill(*lwork, cvl::Point(ff.seed.x, ff.seed.y), cvl::Scalar(255), nullptr, cvl::Scalar(ff.lo), cvl::Scalar(ff.lo), ff.flags);
                             },
                             [=]() -> std::string {
                                 cv::Mat w = G->clone(), m = cv::Mat::zeros(1082, 1922, CV_8U);
                                 cvl::Mat lw = LG->clone(), lm = cvl::Mat::zeros(1082, 1922, CV_8U);
                                 cv::Rect r; cvl::Rect lr;
                                 int a = cv::floodFill(w, m, ff.seed, cv::Scalar(255), &r, cv::Scalar(ff.lo), cv::Scalar(ff.lo), ff.flags);
                                 int la = cvl::floodFill(lw, lm, cvl::Point(ff.seed.x, ff.seed.y), cvl::Scalar(255), &lr, cvl::Scalar(ff.lo), cvl::Scalar(ff.lo), ff.flags);
                                 double d = std::max(maxDiff(w, lw), maxDiff(m, lm));
                                 if (a != la || r.x != lr.x || r.y != lr.y || r.width != lr.width || r.height != lr.height) d = std::max(d, 1.0);
                                 std::string v = verdict(d, d);
                                 return v + " (area " + std::to_string(a) + ")";
                             }});
        }
    }

    // ======================================================== bitwise
    {
        static cv::Mat d;
        static cvl::Mat ld;
        cv::Mat g2 = sized(lena, 1920, 1080), c2 = sized(loadColor("lena.jpg"), 1920, 1080);
        auto A = std::make_shared<cv::Mat>(g1080), B = std::make_shared<cv::Mat>(g2);
        auto A3 = std::make_shared<cv::Mat>(c1080), B3 = std::make_shared<cv::Mat>(c2);
        auto LA = std::make_shared<cvl::Mat>(Lg1080), LB = std::make_shared<cvl::Mat>(toL(g2));
        auto LA3 = std::make_shared<cvl::Mat>(Lc1080), LB3 = std::make_shared<cvl::Mat>(toL(c2));
        auto M = std::make_shared<cv::Mat>(1080, 1920, CV_8U);
        cv::randu(*M, 0, 2);
        auto LM = std::make_shared<cvl::Mat>(toL(*M));
        // masked ops write into an existing destination
        auto D0 = std::make_shared<cv::Mat>(g1080.clone()), D3 = std::make_shared<cv::Mat>(c1080.clone());
        auto LD0 = std::make_shared<cvl::Mat>(Lg1080.clone()), LD3 = std::make_shared<cvl::Mat>(Lc1080.clone());
        cases.push_back({"bitwise", "bitwise_not 1080p 8UC1", "", [=] { cv::bitwise_not(*A, d); }, [=] { cvl::bitwise_not(*LA, ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_not(*A, o); return o; }, [=] { cvl::Mat o; cvl::bitwise_not(*LA, o); return o; })});
        cases.push_back({"bitwise", "bitwise_not 1080p 8UC3 with mask", "", [=] { cv::bitwise_not(*A3, *D3, *M); }, [=] { cvl::bitwise_not(*LA3, *LD3, *LM); },
                         matCheck([=] { cv::Mat o = c1080.clone(); cv::bitwise_not(*A3, o, *M); return o; },
                                  [=] { cvl::Mat o = toL(c1080); cvl::bitwise_not(*LA3, o, *LM); return o; })});
        cases.push_back({"bitwise", "bitwise_and 1080p 8UC1", "", [=] { cv::bitwise_and(*A, *B, d); }, [=] { cvl::bitwise_and(*LA, *LB, ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_and(*A, *B, o); return o; }, [=] { cvl::Mat o; cvl::bitwise_and(*LA, *LB, o); return o; })});
        cases.push_back({"bitwise", "bitwise_and 1080p 8UC3", "", [=] { cv::bitwise_and(*A3, *B3, d); }, [=] { cvl::bitwise_and(*LA3, *LB3, ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_and(*A3, *B3, o); return o; }, [=] { cvl::Mat o; cvl::bitwise_and(*LA3, *LB3, o); return o; })});
        cases.push_back({"bitwise", "bitwise_and 1080p 8UC1 with mask", "", [=] { cv::bitwise_and(*A, *B, *D0, *M); }, [=] { cvl::bitwise_and(*LA, *LB, *LD0, *LM); },
                         matCheck([=] { cv::Mat o = g1080.clone(); cv::bitwise_and(*A, *B, o, *M); return o; },
                                  [=] { cvl::Mat o = Lg1080.clone(); cvl::bitwise_and(*LA, *LB, o, *LM); return o; })});
        cases.push_back({"bitwise", "bitwise_and 1080p 8UC1 & Scalar(0x0F)", "", [=] { cv::bitwise_and(*A, cv::Scalar(0x0F), d); },
                         [=] { cvl::bitwise_and(*LA, cvl::Scalar(0x0F), ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_and(*A, cv::Scalar(0x0F), o); return o; },
                                  [=] { cvl::Mat o; cvl::bitwise_and(*LA, cvl::Scalar(0x0F), o); return o; })});
        cases.push_back({"bitwise", "bitwise_or 1080p 8UC1", "", [=] { cv::bitwise_or(*A, *B, d); }, [=] { cvl::bitwise_or(*LA, *LB, ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_or(*A, *B, o); return o; }, [=] { cvl::Mat o; cvl::bitwise_or(*LA, *LB, o); return o; })});
        cases.push_back({"bitwise", "bitwise_or 1080p 8UC3", "", [=] { cv::bitwise_or(*A3, *B3, d); }, [=] { cvl::bitwise_or(*LA3, *LB3, ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_or(*A3, *B3, o); return o; }, [=] { cvl::Mat o; cvl::bitwise_or(*LA3, *LB3, o); return o; })});
        cases.push_back({"bitwise", "bitwise_or 1080p 8UC1 | Scalar(0x81)", "", [=] { cv::bitwise_or(*A, cv::Scalar(0x81), d); },
                         [=] { cvl::bitwise_or(*LA, cvl::Scalar(0x81), ld); },
                         matCheck([=] { cv::Mat o; cv::bitwise_or(*A, cv::Scalar(0x81), o); return o; },
                                  [=] { cvl::Mat o; cvl::bitwise_or(*LA, cvl::Scalar(0x81), o); return o; })});
    }

    // ======================================================== dilate
    {
        static cv::Mat d;
        static cvl::Mat ld;
        struct D { const char* name; cv::Mat* src; cvl::Mat* lsrc; int shape, k, it; bool emptyKernel; };
        D ds[] = {{"1080p 8U 3x3 rect (default kernel)", &g1080, &Lg1080, cv::MORPH_RECT, 3, 1, true},
                  {"1080p 8U 5x5 ellipse", &g1080, &Lg1080, cv::MORPH_ELLIPSE, 5, 1, false},
                  {"1080p 8U 7x7 rect iterations=2", &g1080, &Lg1080, cv::MORPH_RECT, 7, 2, false},
                  {"1080p 8U 5x5 cross", &g1080, &Lg1080, cv::MORPH_CROSS, 5, 1, false},
                  {"1080p 32F 3x3 rect", &f1080, &Lf1080, cv::MORPH_RECT, 3, 1, true},
                  {"1080p 32F 5x5 ellipse", &f1080, &Lf1080, cv::MORPH_ELLIPSE, 5, 1, false}};
        for (const D& dd : ds) {
            D x = dd;
            auto K = std::make_shared<cv::Mat>(x.emptyKernel ? cv::Mat() : cv::getStructuringElement(x.shape, cv::Size(x.k, x.k)));
            auto LK = std::make_shared<cvl::Mat>(x.emptyKernel ? cvl::Mat() : cvl::getStructuringElement(x.shape, cvl::Size(x.k, x.k)));
            cases.push_back({"dilate", x.name, "",
                             [=] { cv::dilate(*x.src, d, *K, cv::Point(-1, -1), x.it); },
                             [=] { cvl::dilate(*x.lsrc, ld, *LK, cvl::Point(-1, -1), x.it); },
                             matCheck([=] { cv::Mat o; cv::dilate(*x.src, o, *K, cv::Point(-1, -1), x.it); return o; },
                                      [=] { cvl::Mat o; cvl::dilate(*x.lsrc, o, *LK, cvl::Point(-1, -1), x.it); return o; })});
        }
    }

    // ======================================================== clone / zeros / ones
    {
        auto F3 = std::make_shared<cv::Mat>();
        c1080.convertTo(*F3, CV_32F);
        auto LF3 = std::make_shared<cvl::Mat>(toL(*F3));
        auto G = std::make_shared<cv::Mat>(g1080);
        auto LG = std::make_shared<cvl::Mat>(Lg1080);
        cases.push_back({"clone/zeros/ones", "Mat::clone 1080p 8UC1", "", [=] { cv::Mat m = G->clone(); }, [=] { cvl::Mat m = LG->clone(); },
                         matCheck([=] { return G->clone(); }, [=] { return LG->clone(); })});
        cases.push_back({"clone/zeros/ones", "Mat::clone 1080p 32FC3", "", [=] { cv::Mat m = F3->clone(); }, [=] { cvl::Mat m = LF3->clone(); },
                         matCheck([=] { return F3->clone(); }, [=] { return LF3->clone(); })});
        cases.push_back({"clone/zeros/ones", "Mat::zeros 1080p 8UC1", "", [] { cv::Mat m = cv::Mat::zeros(1080, 1920, CV_8UC1); },
                         [] { cvl::Mat m = cvl::Mat::zeros(1080, 1920, CV_8UC1); },
                         matCheck([] { return cv::Mat(cv::Mat::zeros(1080, 1920, CV_8UC1)); }, [] { return cvl::Mat(cvl::Mat::zeros(1080, 1920, CV_8UC1)); })});
        cases.push_back({"clone/zeros/ones", "Mat::zeros 1080p 32FC3", "", [] { cv::Mat m = cv::Mat::zeros(1080, 1920, CV_32FC3); },
                         [] { cvl::Mat m = cvl::Mat::zeros(1080, 1920, CV_32FC3); },
                         matCheck([] { return cv::Mat(cv::Mat::zeros(1080, 1920, CV_32FC3)); }, [] { return cvl::Mat(cvl::Mat::zeros(1080, 1920, CV_32FC3)); })});
        cases.push_back({"clone/zeros/ones", "Mat::ones 1080p 8UC1", "", [] { cv::Mat m = cv::Mat::ones(1080, 1920, CV_8UC1); },
                         [] { cvl::Mat m = cvl::Mat::ones(1080, 1920, CV_8UC1); },
                         matCheck([] { return cv::Mat(cv::Mat::ones(1080, 1920, CV_8UC1)); }, [] { return cvl::Mat(cvl::Mat::ones(1080, 1920, CV_8UC1)); })});
        cases.push_back({"clone/zeros/ones", "Mat::ones 1080p 32FC3", "", [] { cv::Mat m = cv::Mat::ones(1080, 1920, CV_32FC3); },
                         [] { cvl::Mat m = cvl::Mat::ones(1080, 1920, CV_32FC3); },
                         matCheck([] { return cv::Mat(cv::Mat::ones(1080, 1920, CV_32FC3)); }, [] { return cvl::Mat(cvl::Mat::ones(1080, 1920, CV_32FC3)); })});
    }

    for (const Case& c : cases) run(c);
    return 0;
}
