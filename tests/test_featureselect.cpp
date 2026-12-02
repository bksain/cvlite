// Verification of goodFeaturesToTrack / cornerMinEigenVal / cornerHarris.
#include "test_common.hpp"

using namespace vt;

static std::string ptsDiff(const std::vector<cv::Point2f>& a, const std::vector<cvl::Point2f>& b) {
    if (a.size() != b.size()) return "count " + std::to_string(a.size()) + " vs " + std::to_string(b.size());
    for (size_t i = 0; i < a.size(); i++)
        if (a[i].x != b[i].x || a[i].y != b[i].y)
            return "first diff at #" + std::to_string(i);
    return "";
}

VTEST(gftt_corner_response) {
    auto imgs = grayImages();
    for (auto& ni : imgs) {
        for (int srcDepth : {CV_8U, CV_32F}) {
            cv::Mat src;
            if (srcDepth == CV_8U) src = ni.second;
            else ni.second.convertTo(src, CV_32F, 1.0 / 255);
            cvl::Mat lsrc = toL(src);
            for (int block : {3, 5, 7})
                for (int ks : {3, 5, -1}) {
                    std::string nm = ni.first + (srcDepth == CV_8U ? " 8U" : " 32F") + " block=" + std::to_string(block) + " ksize=" + std::to_string(ks);
                    cv::Mat e;
                    cvl::Mat le;
                    cv::cornerMinEigenVal(src, e, block, ks);
                    cvl::cornerMinEigenVal(lsrc, le, block, ks);
                    record("cornerMinEigenVal", nm, compare(e, le), 1e-6);
                    if (ks != -1 && block != 7) {
                        cv::cornerHarris(src, e, block, ks, 0.04);
                        cvl::cornerHarris(lsrc, le, block, ks, 0.04);
                        record("cornerHarris", nm, compare(e, le), 1e-6);
                    }
                }
        }
    }
}

VTEST(gftt_goodFeaturesToTrack) {
    auto imgs = grayImages();
    struct P { int maxC; double q; double minD; int block; int grad; bool harris; bool mask; } params[] = {
        {500, 0.01, 10, 3, 3, false, false},  // typical tracking setup
        {1000, 0.001, 5, 3, 3, false, false},
        {200, 0.05, 20, 5, 3, false, false},
        {0, 0.01, 0, 3, 3, false, false},     // unlimited, no min distance
        {300, 0.01, 7.5, 7, 5, false, false},
        {100, 0.02, 1, 3, 3, false, true},    // with mask
        {400, 0.01, 10, 3, 3, true, false},   // Harris
        {150, 0.005, 4, 5, 5, true, true},
    };
    for (auto& ni : imgs)
        for (auto& p : params) {
            const cv::Mat& img = ni.second;
            cv::Mat mask;
            if (p.mask) {
                mask = cv::Mat::zeros(img.size(), CV_8U);
                mask(cv::Rect(img.cols / 6, img.rows / 5, img.cols / 2, img.rows / 2)).setTo(255);
            }
            cvl::Mat lmask = toL(mask);
            std::vector<cv::Point2f> c;
            std::vector<cvl::Point2f> lc;
            cv::Mat q;
            cvl::Mat lq;
            cv::goodFeaturesToTrack(img, c, p.maxC, p.q, p.minD, mask, q, p.block, p.grad, p.harris, 0.04);
            cvl::goodFeaturesToTrack(toL(img), lc, p.maxC, p.q, p.minD, lmask, lq, p.block, p.grad, p.harris, 0.04);
            char nm[200];
            std::snprintf(nm, sizeof(nm), "%s max=%d q=%g minD=%g block=%d grad=%d %s%s", ni.first.c_str(), p.maxC, p.q, p.minD, p.block, p.grad,
                          p.harris ? "harris" : "minEig", p.mask ? " mask" : "");
            std::string d = ptsDiff(c, lc);
            recordBool("goodFeaturesToTrack", std::string(nm) + " n=" + std::to_string(c.size()), d.empty(), d.empty(), d);
            record("goodFeaturesToTrack (quality out)", nm, compare(q, lq));
        }
    // Mat output + ROI input + legacy overload
    {
        cv::Mat img = loadGray("lena.jpg");
        if (img.empty()) img = imgs[0].second;
        cv::Mat roi = img(cv::Rect(31, 17, img.cols - 60, img.rows - 40));
        cvl::Mat limg = toL(img);
        cvl::Mat lroi = limg(cvl::Rect(31, 17, img.cols - 60, img.rows - 40));
        cv::Mat c;
        cvl::Mat lc;
        cv::goodFeaturesToTrack(roi, c, 300, 0.01, 8);
        cvl::goodFeaturesToTrack(lroi, lc, 300, 0.01, 8);
        record("goodFeaturesToTrack", "ROI input, Mat output", compare(c, lc));
    }
    if (benchEnabled()) {
        cv::Mat img = loadGray("lena.jpg"), big;
        cv::resize(img, big, cv::Size(1920, 1080));
        cvl::Mat lbig = toL(big);
        std::vector<cv::Point2f> c;
        std::vector<cvl::Point2f> lc;
        Result& r = recordBool("goodFeaturesToTrack", "bench 1080p max=500 q=0.01 minD=10", true, true);
        r.msRef = timeMs([&] { cv::goodFeaturesToTrack(big, c, 500, 0.01, 10); });
        r.msLite = timeMs([&] { cvl::goodFeaturesToTrack(lbig, lc, 500, 0.01, 10); });
        std::string d = ptsDiff(c, lc);
        r.pass = r.exact = d.empty();
        r.note = d;
    }
}
