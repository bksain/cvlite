// Verification of findHomography (method 0 / RANSAC / LMEDS) against OpenCV.
#include "test_common.hpp"

using namespace vt;

static size_t g_hPrinted = 0;
static void dumpInexactH() {
    auto& rs = results();
    for (; g_hPrinted < rs.size(); g_hPrinted++) {
        const Result& r = rs[g_hPrinted];
        if (!r.exact && r.pass)
            std::printf("  [inexact] %s / %s : mismatches=%lld/%lld maxAbs=%g maxULP=%lld\n", r.func.c_str(), r.name.c_str(), r.mismatches,
                        r.total, r.maxAbs, r.maxUlp);
    }
}

struct Corr {
    std::string name;
    std::vector<cv::Point2f> a, b;
};

// Real correspondences: GFTT on img1 + pyramidal LK into img2 (all done by OpenCV).
static Corr trackPair(const std::string& name, const cv::Mat& g1, const cv::Mat& g2, int maxCorners) {
    Corr c;
    c.name = name;
    std::vector<cv::Point2f> p0, p1;
    cv::goodFeaturesToTrack(g1, p0, maxCorners, 0.01, 7);
    std::vector<uchar> st;
    std::vector<float> err;
    if (p0.empty()) return c;
    cv::calcOpticalFlowPyrLK(g1, g2, p0, p1, st, err, cv::Size(21, 21), 3);
    for (size_t i = 0; i < p0.size(); i++)
        if (st[i]) {
            c.a.push_back(p0[i]);
            c.b.push_back(p1[i]);
        }
    return c;
}

static std::vector<Corr> realCorrespondences() {
    std::vector<Corr> v;
    // 1) known homography warp (+ noise) of natural images -> mostly inliers
    const char* imgs[] = {"graf1.png", "building.jpg", "lena.jpg", "box_in_scene.png"};
    cv::RNG rng(77);
    int idx = 0;
    for (const char* f : imgs) {
        cv::Mat g = loadGray(f);
        if (g.empty()) continue;
        if (g.cols > 800) cv::resize(g, g, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        double s = 1.0 + 0.03 * (idx + 1), ang = 0.05 * (idx + 1);
        cv::Mat H = (cv::Mat_<double>(3, 3) << s * std::cos(ang), -s * std::sin(ang), 12.5 + idx * 3, s * std::sin(ang), s * std::cos(ang), -7.25,
                     1.5e-4 * (idx + 1), -1e-4, 1);
        cv::Mat w;
        cv::warpPerspective(g, w, H, g.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
        cv::Mat noise(w.size(), CV_8S);
        rng.fill(noise, cv::RNG::NORMAL, 0, 2);
        cv::add(w, noise, w, cv::noArray(), CV_8U);
        v.push_back(trackPair(std::string(f) + "+warp", g, w, 600));
        idx++;
    }
    // 2) genuine image pairs (real motion / viewpoint change, many outliers)
    cv::Mat b1 = loadGray("basketball1.png"), b2 = loadGray("basketball2.png");
    if (!b1.empty() && !b2.empty()) v.push_back(trackPair("basketball1->2", b1, b2, 500));
    cv::Mat g1 = loadGray("graf1.png"), g3 = loadGray("graf3.png");
    if (!g1.empty() && !g3.empty()) {
        cv::resize(g1, g1, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        cv::resize(g3, g3, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        v.push_back(trackPair("graf1->graf3", g1, g3, 500));
    }
    cv::Mat l1 = loadGray("aloeL.jpg"), l2 = loadGray("aloeR.jpg");
    if (!l1.empty() && !l2.empty()) v.push_back(trackPair("aloeL->aloeR", l1, l2, 400));
    return v;
}

static Corr syntheticCorr(int n, double outlierFrac, double sigma, uint64_t seed) {
    Corr c;
    char nm[96];
    std::snprintf(nm, sizeof(nm), "synthetic N=%d out=%.0f%% sigma=%.1f", n, outlierFrac * 100, sigma);
    c.name = nm;
    cv::RNG rng(seed);
    cv::Mat H = (cv::Mat_<double>(3, 3) << 0.95, 0.08, 20, -0.05, 1.03, -15, 2e-4, -1e-4, 1);
    for (int i = 0; i < n; i++) {
        cv::Point2f p(rng.uniform(0.f, 640.f), rng.uniform(0.f, 480.f));
        double w = H.at<double>(2, 0) * p.x + H.at<double>(2, 1) * p.y + H.at<double>(2, 2);
        cv::Point2f q((float)((H.at<double>(0, 0) * p.x + H.at<double>(0, 1) * p.y + H.at<double>(0, 2)) / w),
                      (float)((H.at<double>(1, 0) * p.x + H.at<double>(1, 1) * p.y + H.at<double>(1, 2)) / w));
        if (rng.uniform(0.0, 1.0) < outlierFrac)
            q = cv::Point2f(rng.uniform(0.f, 640.f), rng.uniform(0.f, 480.f));
        else
            q += cv::Point2f((float)rng.gaussian(sigma), (float)rng.gaussian(sigma));
        c.a.push_back(p);
        c.b.push_back(q);
    }
    return c;
}

static void compareOne(const std::string& func, const std::string& name, const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b,
                       int method, double th, int maxIters = 2000, double conf = 0.995) {
    cv::Mat mask, H;
    std::string errRef, errLite;
    try {
        H = cv::findHomography(a, b, method, th, mask, maxIters, conf);
    } catch (const std::exception& e) {
        errRef = e.what();
    }
    std::vector<cvl::Point2f> la = toL(a), lb = toL(b);
    cvl::Mat lmask, LH;
    try {
        LH = cvl::findHomography(la, lb, method, th, lmask, maxIters, conf);
    } catch (const std::exception& e) {
        errLite = e.what();
    }
    if (!errRef.empty() || !errLite.empty()) {
        recordBool(func + " (H)", name + " [throws]", !errRef.empty() && !errLite.empty(), true, errRef + " | " + errLite);
        return;
    }
    if (H.empty() || LH.empty()) {
        recordBool(func + " (H)", name + " [empty]", H.empty() && LH.empty(), true, "empty result");
    } else {
        record(func + " (H)", name, compare(H, LH), 1e-6);
    }
    record(func + " (inlier mask)", name, compare(mask, lmask));
}

VTEST(homography_ransac_real) {
    auto corrs = realCorrespondences();
    for (auto& c : corrs) {
        if (c.a.size() < 4) continue;
        std::string nm = c.name + " N=" + std::to_string(c.a.size());
        compareOne("findHomography RANSAC th=2", nm, c.a, c.b, cv::RANSAC, 2.0);
        for (double th : {1.0, 3.0, 5.0}) compareOne("findHomography RANSAC other th", nm + " th=" + std::to_string(th), c.a, c.b, cv::RANSAC, th);
        compareOne("findHomography LMEDS", nm, c.a, c.b, cv::LMEDS, 0);
        compareOne("findHomography method0", nm, c.a, c.b, 0, 0);
    }
    dumpInexactH();
}

VTEST(homography_ransac_synthetic) {
    int Ns[] = {5, 8, 12, 30, 100, 400, 1500};
    double outs[] = {0.0, 0.1, 0.3, 0.45, 0.6};
    uint64_t seed = 1;
    for (int n : Ns)
        for (double o : outs)
            for (double sigma : {0.3, 1.0}) {
                Corr c = syntheticCorr(n, o, sigma, seed++);
                compareOne("findHomography RANSAC th=2", c.name, c.a, c.b, cv::RANSAC, 2.0);
                if (n <= 400) compareOne("findHomography LMEDS", c.name, c.a, c.b, cv::LMEDS, 0);
                if (o == 0.0) compareOne("findHomography method0", c.name, c.a, c.b, 0, 0);
            }
    // maxIters / confidence variations
    Corr c = syntheticCorr(300, 0.4, 0.8, 999);
    for (int it : {1, 10, 50, 500})
        for (double conf : {0.9, 0.99, 0.999})
            compareOne("findHomography RANSAC th=2", c.name + " iters=" + std::to_string(it) + " conf=" + std::to_string(conf), c.a, c.b, cv::RANSAC,
                       2.0, it, conf);
    // exactly 4 points, degenerate (collinear) input
    Corr c4 = syntheticCorr(4, 0, 0.0, 5);
    compareOne("findHomography RANSAC th=2", "exactly 4 points", c4.a, c4.b, cv::RANSAC, 2.0);
    std::vector<cv::Point2f> col1, col2;
    for (int i = 0; i < 10; i++) {
        col1.push_back(cv::Point2f((float)i * 10, (float)i * 5));
        col2.push_back(cv::Point2f((float)i * 11, (float)i * 4));
    }
    compareOne("findHomography RANSAC th=2", "collinear (degenerate)", col1, col2, cv::RANSAC, 2.0);
    dumpInexactH();
}

VTEST(homography_input_formats) {
    Corr c = syntheticCorr(120, 0.25, 0.7, 4242);
    cv::Mat ref = cv::findHomography(c.a, c.b, cv::RANSAC, 2.0);
    // vector<Point2d>
    {
        std::vector<cv::Point2d> a, b;
        std::vector<cvl::Point2d> la, lb;
        for (size_t i = 0; i < c.a.size(); i++) {
            a.push_back(cv::Point2d(c.a[i].x + 0.123, c.a[i].y));
            b.push_back(cv::Point2d(c.b[i].x, c.b[i].y - 0.456));
            la.push_back(cvl::Point2d(a.back().x, a.back().y));
            lb.push_back(cvl::Point2d(b.back().x, b.back().y));
        }
        cv::Mat m;
        cvl::Mat lm;
        cv::Mat H = cv::findHomography(a, b, m, cv::RANSAC, 2.0);
        cvl::Mat LH = cvl::findHomography(la, lb, lm, cvl::RANSAC, 2.0);
        record("findHomography (H)", "vector<Point2d> + mask-first overload", compare(H, LH));
        record("findHomography (inlier mask)", "vector<Point2d>", compare(m, lm));
    }
    // Nx2 CV_32F, Nx2 CV_64F, Nx1 CV_32FC2, 1xN CV_32FC2
    {
        cv::Mat A2 = cv::Mat(c.a).reshape(1), B2 = cv::Mat(c.b).reshape(1);
        cv::Mat A64, B64;
        A2.convertTo(A64, CV_64F);
        B2.convertTo(B64, CV_64F);
        struct F { const char* n; cv::Mat a, b; } fs[] = {
            {"Nx2 CV_32F", A2, B2}, {"Nx2 CV_64F", A64, B64}, {"Nx1 CV_32FC2", cv::Mat(c.a), cv::Mat(c.b)},
            {"1xN CV_32FC2", cv::Mat(c.a).reshape(2, 1), cv::Mat(c.b).reshape(2, 1)}};
        for (auto& f : fs) {
            cv::Mat m;
            cvl::Mat lm;
            cv::Mat H = cv::findHomography(f.a, f.b, cv::RANSAC, 2.0, m);
            cvl::Mat LH = cvl::findHomography(toL(f.a), toL(f.b), cvl::RANSAC, 2.0, lm);
            record("findHomography (H)", f.n, compare(H, LH));
            record("findHomography (inlier mask)", f.n, compare(m, lm));
        }
    }
    // homogeneous 3D input (Nx1 CV_32FC3)
    {
        std::vector<cv::Point3f> a, b;
        for (size_t i = 0; i < c.a.size(); i++) {
            a.push_back(cv::Point3f(c.a[i].x * 2, c.a[i].y * 2, 2));
            b.push_back(cv::Point3f(c.b[i].x, c.b[i].y, 1));
        }
        cv::Mat H = cv::findHomography(a, b, cv::RANSAC, 2.0);
        cvl::Mat LH = cvl::findHomography(toL(cv::Mat(a)), toL(cv::Mat(b)), cvl::RANSAC, 2.0);
        record("findHomography (H)", "homogeneous Point3f", compare(H, LH));
    }
    // no mask requested
    {
        std::vector<cvl::Point2f> la = toL(c.a), lb = toL(c.b);
        cvl::Mat LH = cvl::findHomography(la, lb, cvl::RANSAC, 2.0);
        record("findHomography (H)", "no mask", compare(ref, LH));
    }
    if (benchEnabled()) {
        Corr cb = syntheticCorr(500, 0.3, 0.8, 31337);
        std::vector<cvl::Point2f> la = toL(cb.a), lb = toL(cb.b);
        Result& r = record("findHomography (H)", "bench N=500 30% outliers RANSAC th=2", compare(cv::Mat(), cvl::Mat()));
        r.msRef = timeMs([&] { cv::findHomography(cb.a, cb.b, cv::RANSAC, 2.0); });
        r.msLite = timeMs([&] { cvl::findHomography(la, lb, cvl::RANSAC, 2.0); });
    }
    dumpInexactH();
}
