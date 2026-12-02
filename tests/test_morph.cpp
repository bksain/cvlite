// Verification of getStructuringElement, dilate, erode.
#include "test_common.hpp"

#include <cstdio>

using namespace vt;

namespace {
std::string tnm(int t) {
    static const char* d[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    return std::string(d[CV_MAT_DEPTH(t)]) + "C" + std::to_string(CV_MAT_CN(t));
}
cv::Mat makeImg(const cv::Mat& g8, int type) {
    int depth = CV_MAT_DEPTH(type), cn = CV_MAT_CN(type);
    cv::Mat c = g8, m;
    if (cn == 3) cv::merge(std::vector<cv::Mat>{g8, 255 - g8, g8 / 2 + 60}, c);
    if (cn == 4) cv::merge(std::vector<cv::Mat>{g8, 255 - g8, g8 / 2 + 60, g8 / 3}, c);
    if (depth == CV_8U) return c.clone();
    if (depth == CV_16U) c.convertTo(m, CV_16U, 257.0);
    else if (depth == CV_16S) c.convertTo(m, CV_16S, 200.0, -25000);
    else if (depth == CV_32F) c.convertTo(m, CV_32F, 1.0 / 255, -0.3);
    else c.convertTo(m, CV_64F, 1.0 / 7, -3);
    return m;
}
template <class F1, class F2> void cmpRun(const std::string& fn, const std::string& name, F1 ref, F2 lite) {
    cv::Mat r;
    cvl::Mat l;
    bool e1 = false, e2 = false;
    try { ref(r); } catch (const cv::Exception&) { e1 = true; }
    try { lite(l); } catch (const std::exception&) { e2 = true; }
    if (e1 || e2) {
        recordBool(fn, name + " [throws]", e1 == e2, e1 == e2, e1 && e2 ? "both throw" : (e1 ? "only OpenCV threw" : "only cvlite threw"));
        return;
    }
    record(fn, name, compare(r, l));
}
}  // namespace

VTEST(morph_getStructuringElement) {
    for (int shape : {cv::MORPH_RECT, cv::MORPH_CROSS, cv::MORPH_ELLIPSE, cv::MORPH_DIAMOND})
        for (int w = 1; w <= 15; w++)
            for (int h = 1; h <= 15; h += (h < 5 ? 1 : 3))
                for (int a = 0; a < 2; a++) {
                    cv::Point anc = a ? cv::Point(w - 1, 0) : cv::Point(-1, -1);
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "shape=%d %dx%d anchor=(%d,%d)", shape, w, h, anc.x, anc.y);
                    record("getStructuringElement", nm,
                           compare(cv::getStructuringElement(shape, cv::Size(w, h), anc),
                                   cvl::getStructuringElement(shape, cvl::Size(w, h), cvl::Point(anc.x, anc.y))));
                }
}

VTEST(morph_dilate_erode) {
    auto all = grayImages();
    std::vector<std::pair<std::string, cv::Mat>> imgs;
    for (size_t i = 0; i < all.size() && imgs.size() < 3; i++) {
        cv::Mat g = all[i].second;
        if (g.cols > 400) cv::resize(g, g, cv::Size(g.cols / 2, g.rows / 2), 0, 0, cv::INTER_AREA);
        imgs.push_back({all[i].first, g});
    }
    // binary-ish mask image as well (typical dilate use)
    cv::Mat mask;
    cv::threshold(imgs[0].second, mask, 128, 255, cv::THRESH_BINARY);
    imgs.push_back({"mask", mask});

    std::vector<std::pair<std::string, cv::Mat>> kernels = {
        {"empty", cv::Mat()},
        {"rect3", cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3))},
        {"rect5x3", cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 3))},
        {"cross5", cv::getStructuringElement(cv::MORPH_CROSS, cv::Size(5, 5))},
        {"ellipse7", cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7))},
        {"ellipse5x9", cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 9))},
        {"diamond5", cv::getStructuringElement(cv::MORPH_DIAMOND, cv::Size(5, 5))},
        {"random4x6", randomMat(6, 4, CV_8U, 5, 0, 2)},
    };
    int types[] = {CV_8UC1, CV_8UC3, CV_16UC1, CV_16SC1, CV_32FC1, CV_32FC4, CV_64FC1};
    struct BB { int b; cv::Scalar v; const char* n; } borders[] = {
        {cv::BORDER_CONSTANT, cv::morphologyDefaultBorderValue(), "CONST(default)"},
        {cv::BORDER_CONSTANT, cv::Scalar(100, 20, 3, 7), "CONST(100)"},
        {cv::BORDER_REPLICATE, cv::Scalar(), "REPL"},
        {cv::BORDER_REFLECT, cv::Scalar(), "REFL"},
        {cv::BORDER_REFLECT_101, cv::Scalar(), "R101"},
        {cv::BORDER_WRAP, cv::Scalar(), "WRAP"},
    };
    for (size_t ii = 0; ii < imgs.size(); ii++)
        for (int t : types) {
            if (imgs[ii].first == "mask" && t != CV_8UC1) continue;
            cv::Mat src = makeImg(imgs[ii].second, t);
            cvl::Mat lsrc = toL(src);
            for (auto& k : kernels)
                for (int it : {1, 2, 3})
                    for (auto& bb : borders)
                        for (int op = 0; op < 2; op++) {
                            if (ii > 0 && bb.b != cv::BORDER_CONSTANT) continue;
                            if (it == 3 && bb.b != cv::BORDER_CONSTANT) continue;
                            cv::Point anchor(-1, -1);
                            if (k.first == "random4x6") anchor = cv::Point(1, 4);
                            char nm[200];
                            std::snprintf(nm, sizeof(nm), "%s %s k=%s it=%d %s", imgs[ii].first.c_str(), tnm(t).c_str(), k.first.c_str(), it, bb.n);
                            cvl::Mat lk = toL(k.second);
                            if (op == 0)
                                cmpRun("dilate", nm, [&](cv::Mat& r) { cv::dilate(src, r, k.second, anchor, it, bb.b, bb.v); },
                                       [&](cvl::Mat& l) { cvl::dilate(lsrc, l, lk, cvl::Point(anchor.x, anchor.y), it, bb.b, cvl::Scalar(bb.v[0], bb.v[1], bb.v[2], bb.v[3])); });
                            else
                                cmpRun("erode", nm, [&](cv::Mat& r) { cv::erode(src, r, k.second, anchor, it, bb.b, bb.v); },
                                       [&](cvl::Mat& l) { cvl::erode(lsrc, l, lk, cvl::Point(anchor.x, anchor.y), it, bb.b, cvl::Scalar(bb.v[0], bb.v[1], bb.v[2], bb.v[3])); });
                        }
        }
    // goodFeaturesToTrack configuration: dilate(eig 32F, tmp, Mat()) and a mask-style 8U dilate
    {
        cv::Mat eig;
        cv::cornerMinEigenVal(imgs[0].second, eig, 3, 3);
        cvl::Mat leig = toL(eig);
        cv::Mat r;
        cvl::Mat l;
        cv::dilate(eig, r, cv::Mat());
        cvl::dilate(leig, l, cvl::Mat());
        record("dilate", "GFTT-config 32F 3x3 default", compare(r, l));
    }
    // ROI (parent pixels used as border), ISOLATED, in-place, iterations on ROI dst
    {
        cv::Mat p = makeImg(imgs[1].second, CV_8UC1);
        cvl::Mat lp = toL(p);
        cv::Rect roi(4, 6, p.cols - 13, p.rows - 10);
        cvl::Rect lroi(roi.x, roi.y, roi.width, roi.height);
        cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cvl::Mat lk = toL(k);
        for (int b : {(int)cv::BORDER_CONSTANT, (int)cv::BORDER_REPLICATE, (int)(cv::BORDER_CONSTANT | cv::BORDER_ISOLATED), (int)(cv::BORDER_REFLECT_101 | cv::BORDER_ISOLATED)})
            for (int it : {1, 2}) {
                cmpRun("dilate", "ROI border=" + std::to_string(b) + " it=" + std::to_string(it),
                       [&](cv::Mat& r) { cv::dilate(p(roi), r, k, cv::Point(-1, -1), it, b); },
                       [&](cvl::Mat& l) { cvl::dilate(lp(lroi), l, lk, cvl::Point(-1, -1), it, b); });
                cmpRun("erode", "ROI border=" + std::to_string(b) + " it=" + std::to_string(it),
                       [&](cv::Mat& r) { cv::erode(p(roi), r, k, cv::Point(-1, -1), it, b); },
                       [&](cvl::Mat& l) { cvl::erode(lp(lroi), l, lk, cvl::Point(-1, -1), it, b); });
            }
        // in-place on a ROI of the same parent, 2 iterations (second iteration reads dst's parent)
        cv::Mat q = p.clone();
        cvl::Mat lq = toL(q);
        cv::Mat qr = q(roi);
        cvl::Mat lqr = lq(lroi);
        cv::dilate(qr, qr, k, cv::Point(-1, -1), 2);
        cvl::dilate(lqr, lqr, lk, cvl::Point(-1, -1), 2);
        record("dilate", "in-place ROI it=2 (whole parent compared)", compare(q, lq));
        cv::Mat w = p.clone();
        cvl::Mat lw = toL(w);
        cv::erode(w, w, cv::Mat(), cv::Point(-1, -1), 3);
        cvl::erode(lw, lw, cvl::Mat(), cvl::Point(-1, -1), 3);
        record("erode", "in-place it=3", compare(w, lw));
    }
    // tiny images
    for (cv::Size sz : {cv::Size(1, 1), cv::Size(1, 5), cv::Size(6, 1), cv::Size(2, 3)})
        for (int t : {CV_8UC1, CV_32FC1}) {
            cv::Mat s = makeImg(randomMat(sz.height, sz.width, CV_8UC1, sz.area()), t);
            cvl::Mat ls = toL(s);
            cmpRun("dilate", "tiny " + std::to_string(sz.width) + "x" + std::to_string(sz.height) + " " + tnm(t),
                   [&](cv::Mat& r) { cv::dilate(s, r, cv::Mat(), cv::Point(-1, -1), 2, cv::BORDER_REFLECT_101); },
                   [&](cvl::Mat& l) { cvl::dilate(ls, l, cvl::Mat(), cvl::Point(-1, -1), 2, cvl::BORDER_REFLECT_101); });
        }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        cv::Mat d;
        cvl::Mat ld;
        cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cvl::Mat lk = toL(k);
        cv::dilate(img, d, k);
        cvl::dilate(limg, ld, lk);
        Result& r = record("dilate", "bench 1080p 8U ellipse5", compare(d, ld));
        r.msRef = timeMs([&] { cv::dilate(img, d, k); });
        r.msLite = timeMs([&] { cvl::dilate(limg, ld, lk); });
        cv::dilate(img, d, cv::Mat());
        cvl::dilate(limg, ld, cvl::Mat());
        Result& r2 = record("dilate", "bench 1080p 8U 3x3", compare(d, ld));
        r2.msRef = timeMs([&] { cv::dilate(img, d, cv::Mat()); });
        r2.msLite = timeMs([&] { cvl::dilate(limg, ld, cvl::Mat()); });
    }
}
