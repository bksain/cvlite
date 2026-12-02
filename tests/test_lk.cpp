// Verification of calcOpticalFlowPyrLK and buildOpticalFlowPyramid.
#include "test_common.hpp"

using namespace vt;

namespace {

struct LKOut {
    std::vector<cv::Point2f> next;
    std::vector<uchar> status;
    std::vector<float> err;
};

void compareLK(const std::string& name, const LKOut& r, const std::vector<cvl::Point2f>& lnext, const std::vector<uchar>& lstatus,
               const std::vector<float>& lerr, bool withErr) {
    std::vector<cv::Point2f> liteVec = toC(lnext);
    cv::Mat refPts(r.next), litePts(liteVec);
    record("calcOpticalFlowPyrLK nextPts", name, compare(refPts.reshape(1), litePts.reshape(1)), 1e-3);
    record("calcOpticalFlowPyrLK status", name, compare(cv::Mat(r.status), cv::Mat(lstatus)));
    if (withErr) {
        // err is only defined for tracked points (status == 1)
        std::vector<float> e0, e1;
        for (size_t i = 0; i < r.err.size() && i < lerr.size(); i++)
            if (r.status[i]) {
                e0.push_back(r.err[i]);
                e1.push_back(lerr[i]);
            }
        record("calcOpticalFlowPyrLK err", name, compare(cv::Mat(e0), cv::Mat(e1)), 1e-3);
    }
}

void runPair(const std::string& name, const cv::Mat& a, const cv::Mat& b, const std::vector<cv::Point2f>& pts, cv::Size win, int maxLevel,
             cv::TermCriteria crit, int flags, double minEig, const std::vector<cv::Point2f>* init = nullptr) {
    LKOut r;
    if (init) r.next = *init;
    cv::calcOpticalFlowPyrLK(a, b, pts, r.next, r.status, r.err, win, maxLevel, crit, flags, minEig);
    cvl::Mat la = toL(a), lb = toL(b);
    std::vector<cvl::Point2f> lpts = toL(pts), lnext;
    if (init) lnext = toL(*init);
    std::vector<uchar> lstatus;
    std::vector<float> lerr;
    cvl::calcOpticalFlowPyrLK(la, lb, lpts, lnext, lstatus, lerr, cvl::Size(win.width, win.height), maxLevel,
                              cvl::TermCriteria(crit.type, crit.maxCount, crit.epsilon), flags, minEig);
    compareLK(name, r, lnext, lstatus, lerr, true);
}

std::vector<cv::Point2f> features(const cv::Mat& gray, int n) {
    std::vector<cv::Point2f> pts;
    cv::goodFeaturesToTrack(gray, pts, n, 0.01, 7);
    // a few points near / outside the border to exercise the out-of-image paths
    pts.push_back(cv::Point2f(0.f, 0.f));
    pts.push_back(cv::Point2f((float)gray.cols - 1.3f, (float)gray.rows - 0.7f));
    pts.push_back(cv::Point2f(-3.5f, 10.25f));
    pts.push_back(cv::Point2f(gray.cols * 0.5f + 0.37f, -1.0f));
    return pts;
}

}  // namespace

VTEST(lk_real_pairs) {
    const char* pairs[][2] = {{"basketball1.png", "basketball2.png"}, {"graf1.png", "graf3.png"}, {"box.png", "box_in_scene.png"},
                              {"aloeL.jpg", "aloeR.jpg"}, {"leuvenA.jpg", "leuvenB.jpg"}};
    for (auto& p : pairs) {
        cv::Mat a = loadGray(p[0]), b = loadGray(p[1]);
        if (a.empty() || b.empty()) continue;
        if (a.size() != b.size()) cv::resize(b, b, a.size(), 0, 0, cv::INTER_LINEAR);
        std::vector<cv::Point2f> pts = features(a, 400);
        std::string base = std::string(p[0]) + "->" + p[1];
        runPair(base + " default", a, b, pts, cv::Size(21, 21), 3, cv::TermCriteria(3, 30, 0.01), 0, 1e-4);
        runPair(base + " win15 L2", a, b, pts, cv::Size(15, 15), 2, cv::TermCriteria(3, 20, 0.03), 0, 1e-4);
        runPair(base + " win31x17 L4", a, b, pts, cv::Size(31, 17), 4, cv::TermCriteria(3, 40, 0.001), 0, 1e-3);
        runPair(base + " win9 L0 COUNT", a, b, pts, cv::Size(9, 9), 0, cv::TermCriteria(cv::TermCriteria::COUNT, 10, 0), 0, 1e-4);
        runPair(base + " MINEIG flag", a, b, pts, cv::Size(21, 21), 3, cv::TermCriteria(3, 30, 0.01), cv::OPTFLOW_LK_GET_MIN_EIGENVALS, 1e-4);
        std::vector<cv::Point2f> init = pts;
        for (auto& q : init) q += cv::Point2f(1.5f, -2.25f);
        runPair(base + " USE_INITIAL_FLOW", a, b, pts, cv::Size(21, 21), 3, cv::TermCriteria(3, 30, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW, 1e-4,
                &init);
        // color input
        cv::Mat ca = loadColor(p[0]), cb = loadColor(p[1]);
        if (!ca.empty() && !cb.empty()) {
            if (ca.size() != cb.size()) cv::resize(cb, cb, ca.size());
            runPair(base + " 8UC3", ca, cb, pts, cv::Size(21, 21), 3, cv::TermCriteria(3, 30, 0.01), 0, 1e-4);
        }
    }
}

VTEST(lk_synthetic_warps) {
    cv::Mat base = loadGray("lena.jpg");
    if (base.empty()) base = randomMat(240, 320, CV_8UC1, 1);
    struct W { double ang, sc, tx, ty; } warps[] = {{0, 1, 3.3, -2.1}, {2, 1.01, 7.7, 4.4}, {-5, 0.97, -12.2, 9.1}, {0, 1, 0.25, 0.125},
                                                    {10, 1.05, 20, -15}};
    std::vector<cv::Point2f> pts = features(base, 300);
    int k = 0;
    for (auto w : warps) {
        cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(base.cols * 0.5f, base.rows * 0.5f), w.ang, w.sc);
        M.at<double>(0, 2) += w.tx;
        M.at<double>(1, 2) += w.ty;
        cv::Mat moved;
        cv::warpAffine(base, moved, M, base.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        std::string nm = "lena warp" + std::to_string(k++);
        runPair(nm, base, moved, pts, cv::Size(21, 21), 3, cv::TermCriteria(3, 30, 0.01), 0, 1e-4);
        runPair(nm + " win7 L5", base, moved, pts, cv::Size(7, 7), 5, cv::TermCriteria(3, 30, 0.01), 0, 1e-4);
    }
    // ROI images: level 0 reuses the parent pixels when the ROI has enough margin
    {
        cv::Mat moved;
        cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, 2.5, 0, 1, -1.75);
        cv::warpAffine(base, moved, M, base.size());
        cv::Rect r(40, 30, base.cols - 80, base.rows - 60);
        std::vector<cv::Point2f> p2 = features(base(r).clone(), 200);
        LKOut out;
        cv::calcOpticalFlowPyrLK(base(r), moved(r), p2, out.next, out.status, out.err);
        cvl::Mat lb = toL(base), lm = toL(moved);
        std::vector<cvl::Point2f> lnext;
        std::vector<uchar> ls;
        std::vector<float> le;
        cvl::calcOpticalFlowPyrLK(lb(cvl::Rect(r.x, r.y, r.width, r.height)), lm(cvl::Rect(r.x, r.y, r.width, r.height)), toL(p2), lnext, ls, le);
        compareLK("ROI input (parent reuse)", out, lnext, ls, le, true);
        // small margin ROI -> copyMakeBorder path that reads parent pixels
        cv::Rect r2(5, 4, base.cols - 9, base.rows - 7);
        std::vector<cv::Point2f> p3 = features(base(r2).clone(), 200);
        LKOut out2;
        cv::calcOpticalFlowPyrLK(base(r2), moved(r2), p3, out2.next, out2.status, out2.err);
        lnext.clear();
        cvl::calcOpticalFlowPyrLK(lb(cvl::Rect(r2.x, r2.y, r2.width, r2.height)), lm(cvl::Rect(r2.x, r2.y, r2.width, r2.height)), toL(p3), lnext, ls,
                                  le);
        compareLK("ROI input (border from parent)", out2, lnext, ls, le, true);
    }
    // prebuilt pyramids (with and without derivatives), Mat point inputs
    {
        cv::Mat moved;
        cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0.01, 4.5, -0.01, 1, 3.25);
        cv::warpAffine(base, moved, M, base.size());
        for (int withDeriv = 0; withDeriv < 2; withDeriv++) {
            std::vector<cv::Mat> pa, pb;
            int la0 = cv::buildOpticalFlowPyramid(base, pa, cv::Size(21, 21), 3, withDeriv != 0);
            int lb0 = cv::buildOpticalFlowPyramid(moved, pb, cv::Size(21, 21), 3, withDeriv != 0);
            std::vector<cvl::Mat> lpa, lpb;
            int la1 = cvl::buildOpticalFlowPyramid(toL(base), lpa, cvl::Size(21, 21), 3, withDeriv != 0);
            int lb1 = cvl::buildOpticalFlowPyramid(toL(moved), lpb, cvl::Size(21, 21), 3, withDeriv != 0);
            bool same = la0 == la1 && lb0 == lb1 && pa.size() == lpa.size();
            recordBool("buildOpticalFlowPyramid", withDeriv ? "levels+deriv" : "levels", same, same);
            for (size_t i = 0; same && i < pa.size(); i++) {
                // compare including the border (adjustROI to the full buffer)
                cv::Mat fa = pa[i];
                cvl::Mat fl = lpa[i];
                cv::Size ws;
                cv::Point o;
                fa.locateROI(ws, o);
                cv::Mat fullA = fa;
                fullA.adjustROI(o.y, ws.height - fa.rows - o.y, o.x, ws.width - fa.cols - o.x);
                cvl::Mat fullL = fl;
                fullL.adjustROI(o.y, ws.height - fa.rows - o.y, o.x, ws.width - fa.cols - o.x);
                record("buildOpticalFlowPyramid", "level item " + std::to_string(i) + (withDeriv ? " (deriv pyr)" : ""), compare(fullA, fullL));
            }
            std::vector<cv::Point2f> pts2 = features(base, 250);
            cv::Mat ptsMat = cv::Mat(pts2).clone();
            LKOut out;
            cv::Mat nextMat, stMat, errMat;
            cv::calcOpticalFlowPyrLK(pa, pb, ptsMat, nextMat, stMat, errMat);
            cvl::Mat lnextMat, lstMat, lerrMat;
            cvl::calcOpticalFlowPyrLK(lpa, lpb, toL(ptsMat), lnextMat, lstMat, lerrMat);
            std::string nm = withDeriv ? "pyramid input with derivs" : "pyramid input";
            record("calcOpticalFlowPyrLK nextPts", nm, compare(nextMat, lnextMat), 1e-3);
            record("calcOpticalFlowPyrLK status", nm, compare(stMat, lstMat));
            cv::Mat lerrC = toC(lerrMat);
            errMat.setTo(0, stMat == 0);
            lerrC.setTo(0, stMat == 0);
            record("calcOpticalFlowPyrLK err", nm, compare(errMat, lerrC), 1e-3);
        }
    }
    if (benchEnabled()) {
        cv::Mat a = loadGray("basketball1.png"), b = loadGray("basketball2.png");
        if (!a.empty()) {
            std::vector<cv::Point2f> pts;
            cv::goodFeaturesToTrack(a, pts, 500, 0.01, 5);
            cvl::Mat la = toL(a), lb = toL(b);
            std::vector<cvl::Point2f> lpts = toL(pts);
            Result& r = recordBool("calcOpticalFlowPyrLK nextPts", "bench basketball 500pts 21x21 L3", true, true);
            r.msRef = timeMs([&] {
                std::vector<cv::Point2f> n;
                std::vector<uchar> s;
                std::vector<float> e;
                cv::calcOpticalFlowPyrLK(a, b, pts, n, s, e);
            });
            r.msLite = timeMs([&] {
                std::vector<cvl::Point2f> n;
                std::vector<uchar> s;
                std::vector<float> e;
                cvl::calcOpticalFlowPyrLK(la, lb, lpts, n, s, e);
            });
        }
    }
}

