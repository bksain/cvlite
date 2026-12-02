// End-to-end check: the same processing chain run entirely in OpenCV and entirely in cvlite.
// Each library only ever sees its own intermediate results, so any deviation propagates.
#include "test_common.hpp"

using namespace vt;

namespace {

struct ChainOut {
    cv::Mat small, blurred, corners, next, status, err, H, inliers, Hinv, f1, f2, filled, ffmask, dil, notm, andm, orm;
    cv::Point2d shift, shiftNoIpp;
    double response = 0, responseNoIpp = 0;
    int area = 0;
    cv::Rect ffrect;
};

ChainOut runCv(const cv::Mat& a, const cv::Mat& b, int interp) {
    ChainOut o;
    cv::Mat sb, bb;
    cv::resize(a, o.small, cv::Size(), 0.75, 0.75, interp);
    cv::resize(b, sb, cv::Size(), 0.75, 0.75, interp);
    cv::GaussianBlur(o.small, o.blurred, cv::Size(5, 5), 1.1);
    cv::GaussianBlur(sb, bb, cv::Size(5, 5), 1.1);
    std::vector<cv::Point2f> c, n;
    std::vector<uchar> st;
    std::vector<float> er;
    cv::goodFeaturesToTrack(o.blurred, c, 400, 0.01, 8);
    cv::calcOpticalFlowPyrLK(o.blurred, bb, c, n, st, er, cv::Size(21, 21), 3);
    std::vector<cv::Point2f> p0, p1;
    for (size_t i = 0; i < c.size(); i++)
        if (st[i]) { p0.push_back(c[i]); p1.push_back(n[i]); }
    o.corners = cv::Mat(c).clone();
    o.next = cv::Mat(n).clone();
    o.status = cv::Mat(st).clone();
    o.err = cv::Mat(er).clone();
    if (p0.size() >= 4) {
        o.H = cv::findHomography(p0, p1, cv::RANSAC, 2.0, o.inliers);
        if (!o.H.empty()) o.Hinv = o.H.inv();
    }
    o.blurred.convertTo(o.f1, CV_32F, 1.0 / 255);
    bb.convertTo(o.f2, CV_32F, 1.0 / 255);
    cv::Mat win;
    cv::createHanningWindow(win, o.f1.size(), CV_32F);
    // phaseCorrelate multiplies the window into its inputs in place when no padding is needed,
    // so it gets copies; once with OpenCV's IPP DFT (default) and once with OpenCV's own DFT.
    {
        cv::Mat a1 = o.f1.clone(), a2 = o.f2.clone();
        o.shift = cv::phaseCorrelate(a1, a2, win, &o.response);
        bool ipp = cv::ipp::useIPP();
        cv::ipp::setUseIPP(false);
        cv::Mat b1 = o.f1.clone(), b2 = o.f2.clone();
        o.shiftNoIpp = cv::phaseCorrelate(b1, b2, win, &o.responseNoIpp);
        cv::ipp::setUseIPP(ipp);
    }
    o.filled = o.blurred.clone();
    o.ffmask = cv::Mat::zeros(o.filled.rows + 2, o.filled.cols + 2, CV_8U);
    o.area = cv::floodFill(o.filled, o.ffmask, cv::Point(o.filled.cols / 2, o.filled.rows / 2), cv::Scalar(255), &o.ffrect,
                           cv::Scalar(4), cv::Scalar(4), 8 | (255 << 8));
    cv::dilate(o.ffmask, o.dil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)), cv::Point(-1, -1), 2);
    cv::bitwise_not(o.dil, o.notm);
    cv::bitwise_and(o.blurred, o.notm(cv::Rect(1, 1, o.blurred.cols, o.blurred.rows)), o.andm);
    cv::bitwise_or(o.andm, cv::Mat::ones(o.andm.size(), CV_8U) * 3, o.orm);
    return o;
}

ChainOut runLite(const cv::Mat& a_, const cv::Mat& b_, int interp) {
    cvl::Mat a = toL(a_), b = toL(b_);
    cvl::Mat small, blurred, sb, bb;
    cvl::resize(a, small, cvl::Size(), 0.75, 0.75, interp);
    cvl::resize(b, sb, cvl::Size(), 0.75, 0.75, interp);
    cvl::GaussianBlur(small, blurred, cvl::Size(5, 5), 1.1);
    cvl::GaussianBlur(sb, bb, cvl::Size(5, 5), 1.1);
    std::vector<cvl::Point2f> c, n;
    std::vector<uchar> st;
    std::vector<float> er;
    cvl::goodFeaturesToTrack(blurred, c, 400, 0.01, 8);
    cvl::calcOpticalFlowPyrLK(blurred, bb, c, n, st, er, cvl::Size(21, 21), 3);
    std::vector<cvl::Point2f> p0, p1;
    for (size_t i = 0; i < c.size(); i++)
        if (st[i]) { p0.push_back(c[i]); p1.push_back(n[i]); }
    ChainOut o;
    o.small = toC(small);
    o.blurred = toC(blurred);
    o.corners = toC(cvl::Mat(c));
    o.next = toC(cvl::Mat(n));
    o.status = toC(cvl::Mat(st));
    o.err = toC(cvl::Mat(er));
    if (p0.size() >= 4) {
        cvl::Mat inl;
        cvl::Mat H = cvl::findHomography(p0, p1, cvl::RANSAC, 2.0, inl);
        o.H = toC(H);
        o.inliers = toC(inl);
        if (!H.empty()) o.Hinv = toC(cvl::Mat(H.inv()));
    }
    cvl::Mat f1, f2, win;
    blurred.convertTo(f1, CV_32F, 1.0 / 255);
    bb.convertTo(f2, CV_32F, 1.0 / 255);
    o.f1 = toC(f1);
    o.f2 = toC(f2);
    cvl::createHanningWindow(win, f1.sizeOf(), CV_32F);
    double resp = 0;
    cvl::Mat a1 = f1.clone(), a2 = f2.clone();
    cvl::Point2d sh = cvl::phaseCorrelate(a1, a2, win, &resp);
    o.shift = o.shiftNoIpp = cv::Point2d(sh.x, sh.y);
    o.response = o.responseNoIpp = resp;
    cvl::Mat filled = blurred.clone();
    cvl::Mat ffmask = cvl::Mat::zeros(filled.rows + 2, filled.cols + 2, CV_8U);
    cvl::Rect rr;
    o.area = cvl::floodFill(filled, ffmask, cvl::Point(filled.cols / 2, filled.rows / 2), cvl::Scalar(255), &rr, cvl::Scalar(4),
                            cvl::Scalar(4), 8 | (255 << 8));
    o.ffrect = cv::Rect(rr.x, rr.y, rr.width, rr.height);
    cvl::Mat dil, notm, andm, orm;
    cvl::dilate(ffmask, dil, cvl::getStructuringElement(cvl::MORPH_ELLIPSE, cvl::Size(7, 7)), cvl::Point(-1, -1), 2);
    cvl::bitwise_not(dil, notm);
    cvl::bitwise_and(blurred, notm(cvl::Rect(1, 1, blurred.cols, blurred.rows)), andm);
    cvl::bitwise_or(andm, cvl::Mat::ones(andm.sizeOf(), CV_8U) * 3, orm);
    o.filled = toC(filled);
    o.ffmask = toC(ffmask);
    o.dil = toC(dil);
    o.notm = toC(notm);
    o.andm = toC(andm);
    o.orm = toC(orm);
    return o;
}

}  // namespace

VTEST(pipeline_end_to_end) {
    struct Pair { const char* a; const char* b; } pairs[] = {
        {"basketball1.png", "basketball2.png"}, {"graf1.png", "graf3.png"}, {"aloeL.jpg", "aloeR.jpg"}, {"left01.jpg", "left02.jpg"}};
    for (auto& pr : pairs) {
        cv::Mat a = loadGray(pr.a), b = loadGray(pr.b);
        if (a.empty() || b.empty()) continue;
        if (a.size() != b.size()) cv::resize(b, b, a.size());
        for (int interp : {cv::INTER_LINEAR, cv::INTER_AREA}) {
            ChainOut r = runCv(a, b, interp), l = runLite(a, b, interp);
            std::string nm = std::string(pr.a) + (interp == cv::INTER_LINEAR ? " linear" : " area");
            record("pipeline: resize", nm, compare(r.small, l.small));
            record("pipeline: GaussianBlur", nm, compare(r.blurred, l.blurred));
            record("pipeline: goodFeaturesToTrack", nm, compare(r.corners, l.corners));
            record("pipeline: LK nextPts", nm, compare(r.next, l.next), 1e-3);
            record("pipeline: LK status", nm, compare(r.status, l.status));
            record("pipeline: LK err", nm, compare(r.err, l.err), 1e-3);
            record("pipeline: findHomography H", nm, compare(r.H, l.H), 1e-6);
            record("pipeline: findHomography mask", nm, compare(r.inliers, l.inliers));
            record("pipeline: H.inv()", nm, compare(r.Hinv, l.Hinv), 1e-6);
            record("pipeline: convertTo", nm, compare(r.f1, l.f1));
            cv::Mat s0 = (cv::Mat_<double>(1, 3) << r.shiftNoIpp.x, r.shiftNoIpp.y, r.responseNoIpp);
            cv::Mat s1 = (cv::Mat_<double>(1, 3) << r.shift.x, r.shift.y, r.response);
            cv::Mat s2 = (cv::Mat_<double>(1, 3) << l.shift.x, l.shift.y, l.response);
            record("pipeline: phaseCorrelate (IPP off)", nm, compare(s0, s2));
            record("pipeline: phaseCorrelate (IPP on)", nm, compare(s1, s2), 2e-3, "OpenCV uses Intel IPP DFT (x86 only)");
            record("pipeline: floodFill image", nm, compare(r.filled, l.filled));
            record("pipeline: floodFill mask", nm, compare(r.ffmask, l.ffmask));
            recordBool("pipeline: floodFill area/rect", nm, r.area == l.area && r.ffrect == l.ffrect, true,
                       std::to_string(r.area) + " vs " + std::to_string(l.area));
            record("pipeline: dilate", nm, compare(r.dil, l.dil));
            record("pipeline: bitwise_not", nm, compare(r.notm, l.notm));
            record("pipeline: bitwise_and", nm, compare(r.andm, l.andm));
            record("pipeline: bitwise_or", nm, compare(r.orm, l.orm));
        }
    }
}
