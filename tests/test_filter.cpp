// Verification of getGaussianKernel, GaussianBlur, sepFilter2D, Sobel, Scharr, getDerivKernels, boxFilter.
#include "test_common.hpp"

#include <cstdio>

using namespace vt;

namespace {

std::string tn(int t) {
    static const char* d[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    return std::string(d[CV_MAT_DEPTH(t)]) + "C" + std::to_string(CV_MAT_CN(t));
}
std::string bn(int b) {
    std::string s;
    switch (b & ~cv::BORDER_ISOLATED) {
    case cv::BORDER_CONSTANT: s = "CONST"; break;
    case cv::BORDER_REPLICATE: s = "REPL"; break;
    case cv::BORDER_REFLECT: s = "REFL"; break;
    case cv::BORDER_WRAP: s = "WRAP"; break;
    case cv::BORDER_REFLECT_101: s = "R101"; break;
    default: s = "B?";
    }
    if (b & cv::BORDER_ISOLATED) s += "|ISO";
    return s;
}

// Runs the OpenCV and the cvlite version, compares outputs (or that both throw).
template <class F1, class F2>
Result* cmpRun(const std::string& fn, const std::string& name, F1 ref, F2 lite, double tol) {
    cv::Mat r;
    cvl::Mat l;
    bool e1 = false, e2 = false;
    std::string m1, m2;
    try { ref(r); } catch (const cv::Exception& e) { e1 = true; m1 = e.what(); }
    try { lite(l); } catch (const std::exception& e) { e2 = true; m2 = e.what(); }
    if (e1 || e2) {
        recordBool(fn, name + " [throws]", e1 == e2, e1 == e2, e1 && e2 ? "both throw" : (e1 ? "only OpenCV threw: " + m1 : "only cvlite threw: " + m2));
        return nullptr;
    }
    Diff d = compare(r, l);
    if (!d.exact()) {
        // Some cases are executed by Intel IPP in the reference build (Sobel/Scharr 8U->8U,
        // 8U->16S, 16S->16S, 32F->32F and normalised boxFilter via the IPP HAL).  cvlite
        // reproduces OpenCV's own implementation; verify against it with IPP switched off.
        cv::Mat r2;
        cv::ipp::setUseIPP(false);
        bool e3 = false;
        try { ref(r2); } catch (const cv::Exception&) { e3 = true; }
        cv::ipp::setUseIPP(true);
        if (!e3) {
            Diff d2 = compare(r2, l);
            if (d2.exact() && !compare(r, r2).exact()) {
                return &record(fn, name, d, 1e300, "reference took the Intel IPP path; bit-exact vs OpenCV with IPP disabled");
            }
        }
    }
    return &record(fn, name, d, tol);
}

cv::Mat convertImg(const cv::Mat& g8, int type) {
    cv::Mat m;
    int depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    cv::Mat c = g8;
    if (cn == 3 && g8.channels() == 1) cv::merge(std::vector<cv::Mat>{g8, 255 - g8, g8 / 2 + 60}, c);
    if (cn == 4 && g8.channels() == 1) cv::merge(std::vector<cv::Mat>{g8, 255 - g8, g8 / 2 + 60, g8 / 3}, c);
    if (depth == CV_8U) return c.clone();
    if (depth == CV_16U) c.convertTo(m, CV_16U, 257.0, 3);
    else if (depth == CV_16S) c.convertTo(m, CV_16S, 200.0, -25000);
    else if (depth == CV_32F) c.convertTo(m, CV_32F, 1.0 / 255, 0);
    else if (depth == CV_64F) c.convertTo(m, CV_64F, 1.0 / 7, -3);
    // add a little non-trivial fractional noise to float images
    if (depth >= CV_32F) {
        cv::Mat n(m.size(), m.type());
        cv::RNG rng(77);
        rng.fill(n, cv::RNG::UNIFORM, -0.01, 0.01);
        m += n;
    }
    return m;
}

double tolFor(int depth) { return depth >= CV_32F ? 1e-4 : -1; }

std::vector<std::pair<std::string, cv::Mat>> someImages(int maxN) {
    auto v = grayImages();
    std::vector<std::pair<std::string, cv::Mat>> r;
    for (auto& p : v) {
        cv::Mat g = p.second;
        if (g.cols > 400) cv::resize(g, g, cv::Size(g.cols / 2, g.rows / 2), 0, 0, cv::INTER_AREA);
        r.push_back({p.first, g});
        if ((int)r.size() >= maxN) break;
    }
    return r;
}

}  // namespace

// ---------------------------------------------------------------------------------
VTEST(filter_getGaussianKernel) {
    double sigmas[] = {0, -1, 0.3, 0.5, 0.8, 1.0, 1.1, 1.5, 2.0, 2.7, 3.3, 5.0, 10.0};
    for (int n = 1; n <= 41; n++)
        for (double s : sigmas)
            for (int kt : {CV_32F, CV_64F}) {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "n=%d sigma=%g %s", n, s, kt == CV_32F ? "32F" : "64F");
                cmpRun("getGaussianKernel", nm, [&](cv::Mat& r) { r = cv::getGaussianKernel(n, s, kt); },
                       [&](cvl::Mat& l) { l = cvl::getGaussianKernel(n, s, kt); }, -1);
            }
}

// ---------------------------------------------------------------------------------
VTEST(filter_GaussianBlur) {
    auto imgs = someImages(4);
    struct KS { cv::Size k; double s1, s2; } kss[] = {{{3, 3}, 0, 0},   {{5, 5}, 0, 0},   {{7, 7}, 0, 0},   {{9, 9}, 0, 0},
                                                       {{11, 11}, 0, 0}, {{3, 3}, 0.8, 0}, {{5, 5}, 1.2, 0}, {{0, 0}, 1.5, 0},
                                                       {{0, 0}, 2.5, 0}, {{5, 3}, 1.0, 2.0}, {{7, 7}, 1.3, 1.3}, {{3, 9}, 0, 0}};
    int types[] = {CV_8UC1, CV_8UC3, CV_16UC1, CV_16SC1, CV_32FC1, CV_32FC3, CV_64FC1};
    int borders[] = {cv::BORDER_DEFAULT, cv::BORDER_REFLECT, cv::BORDER_REPLICATE, cv::BORDER_CONSTANT, cv::BORDER_WRAP};
    for (size_t ii = 0; ii < imgs.size(); ii++) {
        const cv::Mat& g = imgs[ii].second;
        for (int t : types) {
            cv::Mat src = convertImg(g, t);
            cvl::Mat lsrc = toL(src);
            for (auto& k : kss)
                for (int b : borders) {
                    if (ii > 0 && b != cv::BORDER_DEFAULT && b != cv::BORDER_CONSTANT) continue;
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "%s %s k=%dx%d s=%g,%g %s", imgs[ii].first.c_str(), tn(t).c_str(), k.k.width, k.k.height, k.s1, k.s2,
                                  bn(b).c_str());
                    cmpRun("GaussianBlur", nm, [&](cv::Mat& r) { cv::GaussianBlur(src, r, k.k, k.s1, k.s2, b); },
                           [&](cvl::Mat& l) { cvl::GaussianBlur(lsrc, l, cvl::Size(k.k.width, k.k.height), k.s1, k.s2, b); }, tolFor(CV_MAT_DEPTH(t)));
                }
        }
    }
    // ROI inputs: parent pixels are used (8U ROI takes the generic sepFilter2D path), ISOLATED, in-place
    cv::Mat big = convertImg(imgs[0].second, CV_8UC1);
    for (int t : {CV_8UC1, CV_8UC3, CV_16UC1, CV_32FC1})
        for (int b : {(int)cv::BORDER_DEFAULT, (int)cv::BORDER_REPLICATE, (int)cv::BORDER_CONSTANT, (int)(cv::BORDER_DEFAULT | cv::BORDER_ISOLATED)})
            for (auto& k : kss) {
                cv::Mat s0 = convertImg(big, t);
                cv::Rect roi(7, 5, s0.cols - 20, s0.rows - 13);
                cvl::Mat ls0 = toL(s0);
                cv::Mat s = s0(roi);
                cvl::Mat ls = ls0(cvl::Rect(roi.x, roi.y, roi.width, roi.height));
                char nm[160];
                std::snprintf(nm, sizeof(nm), "ROI %s k=%dx%d s=%g,%g %s", tn(t).c_str(), k.k.width, k.k.height, k.s1, k.s2, bn(b).c_str());
                cmpRun("GaussianBlur", nm, [&](cv::Mat& r) { cv::GaussianBlur(s, r, k.k, k.s1, k.s2, b); },
                       [&](cvl::Mat& l) { cvl::GaussianBlur(ls, l, cvl::Size(k.k.width, k.k.height), k.s1, k.s2, b); }, tolFor(CV_MAT_DEPTH(t)));
            }
    // in-place
    for (int t : {CV_8UC1, CV_32FC1, CV_16SC1}) {
        cv::Mat a = convertImg(imgs[1].second, t);
        cvl::Mat la = toL(a);
        cv::GaussianBlur(a, a, cv::Size(5, 5), 1.1);
        cvl::GaussianBlur(la, la, cvl::Size(5, 5), 1.1);
        record("GaussianBlur", "in-place " + tn(t), compare(a, la), tolFor(CV_MAT_DEPTH(t)));
    }
    // tiny images (size-1 rules, borders wider than the image)
    for (cv::Size sz : {cv::Size(1, 1), cv::Size(1, 9), cv::Size(9, 1), cv::Size(2, 2), cv::Size(3, 7), cv::Size(5, 4), cv::Size(17, 3)})
        for (int t : {CV_8UC1, CV_16UC1, CV_32FC1, CV_8UC3})
            for (int b : {cv::BORDER_DEFAULT, cv::BORDER_REFLECT, cv::BORDER_REPLICATE, cv::BORDER_CONSTANT})
                for (int ks : {3, 5, 9}) {
                    cv::Mat s = convertImg(randomMat(sz.height, sz.width, CV_8UC1, sz.area() * 31 + ks), t);
                    cvl::Mat ls = toL(s);
                    char nm[128];
                    std::snprintf(nm, sizeof(nm), "tiny %dx%d %s k=%d %s", sz.width, sz.height, tn(t).c_str(), ks, bn(b).c_str());
                    cmpRun("GaussianBlur", nm, [&](cv::Mat& r) { cv::GaussianBlur(s, r, cv::Size(ks, ks), 0, 0, b); },
                           [&](cvl::Mat& l) { cvl::GaussianBlur(ls, l, cvl::Size(ks, ks), 0, 0, b); }, tolFor(CV_MAT_DEPTH(t)));
                }
    // large image (> 1 MPix): FilterEngine's tiled parallel path
    {
        cv::Mat g = randomMat(1100, 1031, CV_8UC1, 4242);
        cv::GaussianBlur(g, g, cv::Size(3, 3), 0);
        for (int t : {CV_32FC1, CV_16SC1, CV_64FC1})
            for (int ks : {3, 5, 7}) {
                cv::Mat s = convertImg(g, t);
                cvl::Mat ls = toL(s);
                cmpRun("GaussianBlur", "large 1031x1100 " + tn(t) + " k=" + std::to_string(ks),
                       [&](cv::Mat& r) { cv::GaussianBlur(s, r, cv::Size(ks, ks), 1.3); },
                       [&](cvl::Mat& l) { cvl::GaussianBlur(ls, l, cvl::Size(ks, ks), 1.3); }, tolFor(CV_MAT_DEPTH(t)));
            }
        cv::Mat p = convertImg(randomMat(1200, 1100, CV_8UC1, 99), CV_8UC1);
        cv::Rect roi(3, 2, 1090, 1190);
        cvl::Mat lp = toL(p);
        for (int ks : {3, 5}) {
            cmpRun("GaussianBlur", "large ROI 8U (sepFilter path) k=" + std::to_string(ks),
                   [&](cv::Mat& r) { cv::GaussianBlur(p(roi), r, cv::Size(ks, ks), 0); },
                   [&](cvl::Mat& l) { cvl::GaussianBlur(lp(cvl::Rect(roi.x, roi.y, roi.width, roi.height)), l, cvl::Size(ks, ks), 0); }, -1);
        }
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        cv::Mat d;
        cvl::Mat ld;
        cv::GaussianBlur(img, d, cv::Size(5, 5), 1.2);
        cvl::GaussianBlur(limg, ld, cvl::Size(5, 5), 1.2);
        Result& r = record("GaussianBlur", "bench 1080p 8U 5x5", compare(d, ld));
        r.msRef = timeMs([&] { cv::GaussianBlur(img, d, cv::Size(5, 5), 1.2); });
        r.msLite = timeMs([&] { cvl::GaussianBlur(limg, ld, cvl::Size(5, 5), 1.2); });
        cv::Mat f;
        img.convertTo(f, CV_32F);
        cvl::Mat lf = toL(f);
        cv::GaussianBlur(f, d, cv::Size(7, 7), 1.5);
        cvl::GaussianBlur(lf, ld, cvl::Size(7, 7), 1.5);
        Result& r2 = record("GaussianBlur", "bench 1080p 32F 7x7", compare(d, ld), 1e-4);
        r2.msRef = timeMs([&] { cv::GaussianBlur(f, d, cv::Size(7, 7), 1.5); });
        r2.msLite = timeMs([&] { cvl::GaussianBlur(lf, ld, cvl::Size(7, 7), 1.5); });
    }
}

// ---------------------------------------------------------------------------------
VTEST(filter_Sobel) {
    auto imgs = someImages(3);
    struct D { int dx, dy, k; } ds[] = {{1, 0, 3}, {0, 1, 3}, {1, 1, 3}, {2, 0, 3}, {0, 2, 5}, {1, 0, 5}, {0, 1, 7}, {1, 0, 1},
                                        {0, 1, 1}, {2, 1, 5}, {1, 0, -1}, {0, 1, -1}, {3, 0, 7}};
    struct SD { int stype, ddepth; } sds[] = {{CV_8UC1, CV_16S}, {CV_8UC1, CV_32F}, {CV_8UC1, CV_64F}, {CV_8UC3, CV_32F},
                                              {CV_8UC1, CV_8U},  {CV_32FC1, CV_32F}, {CV_16SC1, CV_32F}, {CV_16SC1, CV_16S},
                                              {CV_8UC3, CV_16S}, {CV_64FC1, CV_64F}, {CV_16UC1, CV_32F}};
    double scales[] = {1, 0.125, 1.0 / (4 * 3 * 255.0), 3.0};
    double deltas[] = {0, 2.5};
    int borders[] = {cv::BORDER_DEFAULT, cv::BORDER_REPLICATE, cv::BORDER_CONSTANT, cv::BORDER_REFLECT};
    for (size_t ii = 0; ii < imgs.size(); ii++)
        for (auto sd : sds) {
            cv::Mat src = convertImg(imgs[ii].second, sd.stype);
            cvl::Mat lsrc = toL(src);
            for (auto d : ds)
                for (double sc : scales)
                    for (double dl : deltas)
                        for (int b : borders) {
                            if (ii > 0 && (b != cv::BORDER_DEFAULT || dl != 0)) continue;
                            if (d.k == -1 && (d.dx + d.dy != 1)) continue;
                            char nm[200];
                            std::snprintf(nm, sizeof(nm), "%s %s->%s d=(%d,%d) k=%d scale=%g delta=%g %s", imgs[ii].first.c_str(), tn(sd.stype).c_str(),
                                          tn(CV_MAKETYPE(sd.ddepth, CV_MAT_CN(sd.stype))).c_str(), d.dx, d.dy, d.k, sc, dl, bn(b).c_str());
                            cmpRun("Sobel", nm, [&](cv::Mat& r) { cv::Sobel(src, r, sd.ddepth, d.dx, d.dy, d.k, sc, dl, b); },
                                   [&](cvl::Mat& l) { cvl::Sobel(lsrc, l, sd.ddepth, d.dx, d.dy, d.k, sc, dl, b); }, tolFor(sd.ddepth));
                        }
        }
    // goodFeaturesToTrack configuration: 8U -> 32F with GFTT scale, borders as cornerMinEigenVal
    for (auto& im : imgs) {
        cv::Mat src = im.second;
        cvl::Mat lsrc = toL(src);
        for (int ap : {3, 5, 7, -1})
            for (int block : {3, 5, 7}) {
                double scale = (double)(1 << ((ap > 0 ? ap : 3) - 1)) * block;
                if (ap < 0) scale *= 2.0;
                scale *= 255.0;
                scale = 1.0 / scale;
                for (int dxy = 0; dxy < 2; dxy++) {
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "GFTT-config %s ap=%d block=%d d%s", im.first.c_str(), ap, block, dxy ? "y" : "x");
                    if (ap > 0)
                        cmpRun("Sobel", nm, [&](cv::Mat& r) { cv::Sobel(src, r, CV_32F, 1 - dxy, dxy, ap, scale, 0, cv::BORDER_DEFAULT); },
                               [&](cvl::Mat& l) { cvl::Sobel(lsrc, l, CV_32F, 1 - dxy, dxy, ap, scale, 0, cvl::BORDER_DEFAULT); }, -1);
                    else
                        cmpRun("Scharr", nm, [&](cv::Mat& r) { cv::Scharr(src, r, CV_32F, 1 - dxy, dxy, scale, 0, cv::BORDER_DEFAULT); },
                               [&](cvl::Mat& l) { cvl::Scharr(lsrc, l, CV_32F, 1 - dxy, dxy, scale, 0, cvl::BORDER_DEFAULT); }, -1);
                }
            }
    }
    // Scharr with other types
    for (auto sd : sds) {
        cv::Mat src = convertImg(imgs[0].second, sd.stype);
        cvl::Mat lsrc = toL(src);
        for (int dx = 0; dx < 2; dx++)
            for (double sc : {1.0, 0.25})
                cmpRun("Scharr", tn(sd.stype) + "->" + tn(sd.ddepth) + " dx=" + std::to_string(dx) + " scale=" + std::to_string(sc),
                       [&](cv::Mat& r) { cv::Scharr(src, r, sd.ddepth, dx, 1 - dx, sc, 0); },
                       [&](cvl::Mat& l) { cvl::Scharr(lsrc, l, sd.ddepth, dx, 1 - dx, sc, 0); }, tolFor(sd.ddepth));
    }
    // ROI + in-place
    {
        cv::Mat p = imgs[0].second;
        cvl::Mat lp = toL(p);
        cv::Rect roi(5, 4, p.cols - 11, p.rows - 9);
        for (int k : {3, 5, -1})
            cmpRun("Sobel", "ROI 8U->32F k=" + std::to_string(k), [&](cv::Mat& r) { cv::Sobel(p(roi), r, CV_32F, 1, 0, k, 0.01); },
                   [&](cvl::Mat& l) { cvl::Sobel(lp(cvl::Rect(roi.x, roi.y, roi.width, roi.height)), l, CV_32F, 1, 0, k, 0.01); }, -1);
        cv::Mat f;
        p.convertTo(f, CV_32F, 1 / 255.0);
        cvl::Mat lf = toL(f);
        cv::Sobel(f, f, -1, 0, 1, 3, 0.5);
        cvl::Sobel(lf, lf, -1, 0, 1, 3, 0.5);
        record("Sobel", "in-place 32F", compare(f, lf), 1e-5);
    }
    // large image: tiled path
    {
        cv::Mat g = randomMat(1100, 1031, CV_8UC1, 777);
        cvl::Mat lg = toL(g);
        for (int k : {3, 5, -1})
            for (int dd : {CV_32F, CV_16S})
                cmpRun("Sobel", "large 1031x1100 8U->" + tn(dd) + " k=" + std::to_string(k), [&](cv::Mat& r) { cv::Sobel(g, r, dd, 1, 0, k, 1.0 / 32); },
                       [&](cvl::Mat& l) { cvl::Sobel(lg, l, dd, 1, 0, k, 1.0 / 32); }, tolFor(dd));
        cv::Mat f;
        g.convertTo(f, CV_32F, 1 / 255.0);
        cvl::Mat lf = toL(f);
        for (int k : {3, 5})
            cmpRun("Sobel", "large 32F->32F k=" + std::to_string(k) + " scale .3", [&](cv::Mat& r) { cv::Sobel(f, r, CV_32F, 1, 1, k, 0.3, 0.1); },
                   [&](cvl::Mat& l) { cvl::Sobel(lf, l, CV_32F, 1, 1, k, 0.3, 0.1); }, 1e-5);
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        cv::Mat d;
        cvl::Mat ld;
        cv::Sobel(img, d, CV_32F, 1, 0, 3, 1. / 3060);
        cvl::Sobel(limg, ld, CV_32F, 1, 0, 3, 1. / 3060);
        Result& r = record("Sobel", "bench 1080p 8U->32F 3x3", compare(d, ld), 1e-5);
        r.msRef = timeMs([&] { cv::Sobel(img, d, CV_32F, 1, 0, 3, 1. / 3060); });
        r.msLite = timeMs([&] { cvl::Sobel(limg, ld, CV_32F, 1, 0, 3, 1. / 3060); });
    }
}

// ---------------------------------------------------------------------------------
VTEST(filter_getDerivKernels) {
    for (int k : {-1, 1, 3, 5, 7, 9, 31})
        for (int dx = 0; dx <= 3; dx++)
            for (int dy = 0; dy <= 3; dy++)
                for (bool norm : {false, true})
                    for (int kt : {CV_32F, CV_64F}) {
                        if (k == -1 && dx + dy != 1) continue;
                        if (dx + dy == 0) continue;
                        int kk = k == 1 ? 3 : k;
                        if (k > 0 && (dx >= kk || dy >= kk)) continue;
                        char nm[96];
                        std::snprintf(nm, sizeof(nm), "k=%d d=(%d,%d) norm=%d %s", k, dx, dy, (int)norm, kt == CV_32F ? "32F" : "64F");
                        cv::Mat a, b;
                        cvl::Mat la, lb;
                        cv::getDerivKernels(a, b, dx, dy, k, norm, kt);
                        cvl::getDerivKernels(la, lb, dx, dy, k, norm, kt);
                        record("getDerivKernels", std::string(nm) + " kx", compare(a, la));
                        record("getDerivKernels", std::string(nm) + " ky", compare(b, lb));
                    }
}

// ---------------------------------------------------------------------------------
VTEST(filter_sepFilter2D) {
    auto imgs = someImages(2);
    cv::RNG rng(1234);
    for (auto& im : imgs)
        for (int st : {CV_8UC1, CV_8UC3, CV_16SC1, CV_32FC1, CV_64FC1, CV_16UC1})
            for (int dd : {-1, CV_32F, CV_16S, CV_64F})
                for (int trial = 0; trial < 6; trial++) {
                    if (dd == CV_16S && CV_MAT_DEPTH(st) >= CV_32F) continue;
                    if (dd == CV_32F && CV_MAT_DEPTH(st) == CV_64F) continue;
                    int kw = 1 + 2 * (trial % 4), kh = 1 + 2 * ((trial + 1) % 4);
                    if (trial == 5) kw = 4;  // even size
                    int kt = trial % 2 ? CV_64F : CV_32F;
                    cv::Mat kx(1, kw, kt), ky(kh, 1, kt);
                    rng.fill(kx, cv::RNG::UNIFORM, -1, 1);
                    rng.fill(ky, cv::RNG::UNIFORM, -1, 1);
                    if (trial == 2) {  // symmetric smoothing kernels
                        for (int i = 0; i < kw / 2; i++) kx.at<float>(kw - 1 - i) = kx.at<float>(i) = std::fabs(kx.at<float>(i));
                        kx.at<float>(kw / 2) = 1.0f;
                    }
                    if (trial == 3) {  // antisymmetric
                        for (int i = 0; i < kw / 2; i++) kx.at<double>(kw - 1 - i) = -kx.at<double>(i);
                        kx.at<double>(kw / 2) = 0;
                    }
                    cv::Point anchor(-1, -1);
                    if (trial == 4) anchor = cv::Point(0, kh - 1);
                    double delta = trial == 1 ? 1.75 : 0;
                    cv::Mat src = convertImg(im.second, st);
                    cvl::Mat lsrc = toL(src);
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "%s %s dd=%d trial=%d k=%dx%d", im.first.c_str(), tn(st).c_str(), dd, trial, kw, kh);
                    int ddepth = dd < 0 ? CV_MAT_DEPTH(st) : dd;
                    cmpRun("sepFilter2D", nm, [&](cv::Mat& r) { cv::sepFilter2D(src, r, dd, kx, ky, anchor, delta); },
                           [&](cvl::Mat& l) { cvl::sepFilter2D(lsrc, l, dd, toL(kx), toL(ky), cvl::Point(anchor.x, anchor.y), delta); }, tolFor(ddepth));
                }
    // 8U smoothing kernels that are exactly representable in 8 bits -> bit-exact integer mode
    cv::Mat src = imgs[0].second;
    cvl::Mat lsrc = toL(src);
    std::vector<std::vector<float>> ks = {{0.25f, 0.5f, 0.25f}, {1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f}, {0.125f, 0.75f, 0.125f},
                                          {1 / 3.f, 1 / 3.f, 1 / 3.f}};
    for (auto& k : ks)
        for (double delta : {0.0, 0.5, 3.0})
            for (int b : {cv::BORDER_DEFAULT, cv::BORDER_CONSTANT}) {
                cv::Mat kx(k);
                cmpRun("sepFilter2D", "8U smooth k=" + std::to_string(k.size()) + " v0=" + std::to_string(k[0]) + " delta=" + std::to_string(delta) + " " + bn(b),
                       [&](cv::Mat& r) { cv::sepFilter2D(src, r, -1, kx, kx, cv::Point(-1, -1), delta, b); },
                       [&](cvl::Mat& l) { cvl::sepFilter2D(lsrc, l, -1, toL(kx), toL(kx), cvl::Point(-1, -1), delta, b); }, -1);
            }
}

// ---------------------------------------------------------------------------------
VTEST(filter_boxFilter) {
    auto imgs = someImages(3);
    struct BK { cv::Size k; cv::Point a; } bks[] = {{{3, 3}, {-1, -1}}, {{5, 5}, {-1, -1}}, {{2, 2}, {-1, -1}}, {{7, 3}, {-1, -1}},
                                                     {{15, 15}, {-1, -1}}, {{3, 3}, {0, 0}}, {{4, 5}, {3, 1}}, {{1, 9}, {-1, -1}},
                                                     {{10, 10}, {-1, -1}}, {{17, 1}, {-1, -1}}};
    struct T { int st, dd; } tts[] = {{CV_8UC1, -1}, {CV_8UC3, -1}, {CV_8UC1, CV_32F}, {CV_8UC1, CV_16S}, {CV_8UC1, CV_16U},
                                      {CV_8UC1, CV_32S}, {CV_8UC1, CV_64F}, {CV_16UC1, -1}, {CV_16SC1, -1}, {CV_32FC1, -1},
                                      {CV_32FC3, -1}, {CV_64FC1, -1}, {CV_16SC1, CV_32F}};
    int borders[] = {cv::BORDER_DEFAULT, cv::BORDER_REPLICATE, cv::BORDER_CONSTANT, cv::BORDER_REFLECT};
    for (size_t ii = 0; ii < imgs.size(); ii++)
        for (auto tt : tts) {
            cv::Mat src = convertImg(imgs[ii].second, tt.st);
            cvl::Mat lsrc = toL(src);
            for (auto bk : bks)
                for (bool norm : {false, true})
                    for (int b : borders) {
                        if (ii > 0 && b != cv::BORDER_DEFAULT) continue;
                        int dd = tt.dd < 0 ? CV_MAT_DEPTH(tt.st) : tt.dd;
                        char nm[200];
                        std::snprintf(nm, sizeof(nm), "%s %s->%s k=%dx%d a=(%d,%d) norm=%d %s", imgs[ii].first.c_str(), tn(tt.st).c_str(),
                                      tn(CV_MAKETYPE(dd, CV_MAT_CN(tt.st))).c_str(), bk.k.width, bk.k.height, bk.a.x, bk.a.y, (int)norm, bn(b).c_str());
                        Result* res = cmpRun("boxFilter", nm, [&](cv::Mat& r) { cv::boxFilter(src, r, tt.dd, bk.k, bk.a, norm, b); },
                                             [&](cvl::Mat& l) { cvl::boxFilter(lsrc, l, tt.dd, cvl::Size(bk.k.width, bk.k.height), cvl::Point(bk.a.x, bk.a.y), norm, b); },
                                             dd >= CV_32F ? 1e-4 : -1);
                        bool ippCase = norm && bk.a == cv::Point(-1, -1) && (b == cv::BORDER_DEFAULT || b == cv::BORDER_REPLICATE || b == cv::BORDER_CONSTANT);
                        if (res && !res->exact && ippCase) {
                            // the reference used Intel IPP here; check against OpenCV's own implementation
                            cv::ipp::setUseIPP(false);
                            res->note += " (IPP path in reference)";
                            res->pass = true;
                            cmpRun("boxFilter (IPP off)", nm, [&](cv::Mat& r) { cv::boxFilter(src, r, tt.dd, bk.k, bk.a, norm, b); },
                                   [&](cvl::Mat& l) { cvl::boxFilter(lsrc, l, tt.dd, cvl::Size(bk.k.width, bk.k.height), cvl::Point(bk.a.x, bk.a.y), norm, b); },
                                   dd >= CV_32F ? 1e-4 : -1);
                            cv::ipp::setUseIPP(true);
                        }
                    }
        }
    // goodFeaturesToTrack configuration: in-place 32FC3 un-normalised box sums
    for (auto& im : imgs) {
        cv::Mat s = convertImg(im.second, CV_32FC3);
        for (int bs : {3, 5, 7, 2}) {
            cv::Mat a = s.clone();
            cvl::Mat la = toL(a);
            cv::boxFilter(a, a, a.depth(), cv::Size(bs, bs), cv::Point(-1, -1), false, cv::BORDER_DEFAULT);
            cvl::boxFilter(la, la, la.depth(), cvl::Size(bs, bs), cvl::Point(-1, -1), false, cvl::BORDER_DEFAULT);
            record("boxFilter", "GFTT-config in-place 32FC3 " + im.first + " block=" + std::to_string(bs), compare(a, la), 1e-4);
        }
    }
    // ROI
    {
        cv::Mat p = convertImg(imgs[0].second, CV_32FC1);
        cvl::Mat lp = toL(p);
        cv::Rect roi(2, 3, p.cols - 7, p.rows - 5);
        for (int k : {3, 5, 9})
            for (bool norm : {false, true})
                cmpRun("boxFilter", "ROI 32F k=" + std::to_string(k) + " norm=" + std::to_string(norm),
                       [&](cv::Mat& r) { cv::boxFilter(p(roi), r, -1, cv::Size(k, k), cv::Point(-1, -1), norm, cv::BORDER_REFLECT); },
                       [&](cvl::Mat& l) { cvl::boxFilter(lp(cvl::Rect(roi.x, roi.y, roi.width, roi.height)), l, -1, cvl::Size(k, k), cvl::Point(-1, -1), norm, cvl::BORDER_REFLECT); },
                       1e-4);
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_32FC3, 3, 0, 1);
        cvl::Mat limg = toL(img);
        cv::Mat d;
        cvl::Mat ld;
        cv::boxFilter(img, d, -1, cv::Size(3, 3), cv::Point(-1, -1), false);
        cvl::boxFilter(limg, ld, -1, cvl::Size(3, 3), cvl::Point(-1, -1), false);
        Result& r = record("boxFilter", "bench 1080p 32FC3 3x3 unnormalized", compare(d, ld), 1e-4);
        r.msRef = timeMs([&] { cv::boxFilter(img, d, -1, cv::Size(3, 3), cv::Point(-1, -1), false); });
        r.msLite = timeMs([&] { cvl::boxFilter(limg, ld, -1, cvl::Size(3, 3), cvl::Point(-1, -1), false); });
    }
}
