// Verification of core: Mat semantics, clone/zeros/ones, convertTo, bitwise ops, MatExpr.
#include "test_common.hpp"

using namespace vt;

static std::string tname(int t) {
    static const char* d[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    return std::string(d[CV_MAT_DEPTH(t)]) + "C" + std::to_string(CV_MAT_CN(t));
}

VTEST(core_mat_basics) {
    // zeros / ones / eye / clone / ROI / copyTo / setTo
    int types[] = {CV_8UC1, CV_8UC3, CV_16SC2, CV_32SC1, CV_32FC1, CV_32FC4, CV_64FC1, CV_64FC3};
    for (int t : types) {
        cv::Mat z = cv::Mat::zeros(7, 9, t), o = cv::Mat::ones(7, 9, t), e = cv::Mat::eye(7, 9, t);
        cvl::Mat lz = cvl::Mat::zeros(7, 9, t), lo = cvl::Mat::ones(7, 9, t), le = cvl::Mat::eye(7, 9, t);
        record("Mat::zeros", tname(t), compare(z, lz));
        record("Mat::ones", tname(t), compare(o, lo));
        record("Mat::eye", tname(t), compare(e, le));
        cv::Mat r = randomMat(13, 17, t, 7 + t, -300, 300);
        cvl::Mat lr = toL(r);
        record("Mat::clone", tname(t), compare(r.clone(), lr.clone()));
        // ROI views share memory; writes through ROI are visible in parent
        cv::Mat roi = r(cv::Rect(3, 2, 6, 5));
        cvl::Mat lroi = lr(cvl::Rect(3, 2, 6, 5));
        roi.setTo(cv::Scalar(5, 6, 7, 8));
        lroi.setTo(cvl::Scalar(5, 6, 7, 8));
        record("Mat::setTo", tname(t) + "_roi", compare(r, lr));
        bool flagsOk = roi.isContinuous() == lroi.isContinuous() && roi.isSubmatrix() == lroi.isSubmatrix() &&
                       roi.step[0] == lroi.step[0] && roi.total() == lroi.total() && roi.elemSize() == lroi.elemSize();
        cv::Size ws; cv::Point ofs; roi.locateROI(ws, ofs);
        cvl::Size lws; cvl::Point lofs; lroi.locateROI(lws, lofs);
        flagsOk = flagsOk && ws.width == lws.width && ws.height == lws.height && ofs.x == lofs.x && ofs.y == lofs.y;
        recordBool("Mat (ROI/header)", tname(t), flagsOk, flagsOk, "continuity/submatrix/step/locateROI");
        // clone of ROI is continuous deep copy
        cv::Mat rc = roi.clone();
        cvl::Mat lrc = lroi.clone();
        record("Mat::clone", tname(t) + "_roi", compare(rc, lrc));
        recordBool("Mat (ROI/header)", tname(t) + "_clone_continuous", rc.isContinuous() == lrc.isContinuous(), true);
        // masked copyTo / setTo
        cv::Mat mask = randomMat(13, 17, CV_8UC1, 99, 0, 2);
        cvl::Mat lmask = toL(mask);
        cv::Mat dst = randomMat(13, 17, t, 5, 0, 50);
        cvl::Mat ldst = toL(dst);
        r.copyTo(dst, mask);
        lr.copyTo(ldst, lmask);
        record("Mat::copyTo", tname(t) + "_mask", compare(dst, ldst));
        cv::Mat dnew;
        cvl::Mat ldnew;
        r.copyTo(dnew, mask);
        lr.copyTo(ldnew, lmask);
        record("Mat::copyTo", tname(t) + "_mask_newdst", compare(dnew, ldnew));
        dst.setTo(cv::Scalar(-1, 2, -3, 4), mask);
        ldst.setTo(cvl::Scalar(-1, 2, -3, 4), lmask);
        record("Mat::setTo", tname(t) + "_mask", compare(dst, ldst));
    }
    // MatExpr assignment writes into existing buffer (shared views see it)
    {
        cv::Mat big = cv::Mat::zeros(10, 10, CV_8U);
        cv::Mat sub = big(cv::Rect(2, 2, 4, 4));
        sub = cv::Mat::ones(4, 4, CV_8U) * 7;
        cvl::Mat lbig = cvl::Mat::zeros(10, 10, CV_8U);
        cvl::Mat lsub = lbig(cvl::Rect(2, 2, 4, 4));
        lsub = cvl::Mat::ones(4, 4, CV_8U) * 7;
        record("Mat (MatExpr assign)", "roi_inplace", compare(big, lbig));
        cv::Mat a = cv::Mat::zeros(3, 3, CV_32F), b = a;
        b = cv::Mat::ones(3, 3, CV_32F);
        cvl::Mat la = cvl::Mat::zeros(3, 3, CV_32F), lb = la;
        lb = cvl::Mat::ones(3, 3, CV_32F);
        record("Mat (MatExpr assign)", "shared_header", compare(a, la));
    }
    // reshape / row / col / Mat_ comma initializer / vector constructor
    {
        cv::Mat_<double> H = (cv::Mat_<double>(3, 3) << 1.5, 2, 3, 4, 5.25, 6, 7, 8, 9.125);
        cvl::Mat_<double> lH = (cvl::Mat_<double>(3, 3) << 1.5, 2, 3, 4, 5.25, 6, 7, 8, 9.125);
        record("Mat_ (comma init)", "3x3d", compare(H, lH));
        record("Mat::reshape", "3x3->1x9", compare(H.reshape(1, 1), lH.reshape(1, 1)));
        record("Mat::row/col", "row1", compare(H.row(1).clone(), lH.row(1).clone()));
        record("Mat::row/col", "col2", compare(H.col(2).clone(), lH.col(2).clone()));
        std::vector<cv::Point2f> pts = {{1, 2}, {3, 4}, {5.5f, 6.5f}};
        std::vector<cvl::Point2f> lpts = toL(pts);
        record("Mat (vector ctor)", "Point2f", compare(cv::Mat(pts), cvl::Mat(lpts)));
        cv::Mat M = cv::Mat(pts).reshape(1);
        cvl::Mat LM = cvl::Mat(lpts).reshape(1);
        recordBool("Mat::checkVector", "Point2f", cv::Mat(pts).checkVector(2) == cvl::Mat(lpts).checkVector(2) &&
                   M.checkVector(2) == LM.checkVector(2) && M.checkVector(3) == LM.checkVector(3), true);
    }
    // MatExpr arithmetic on float/double matrices (homography-style math)
    {
        cv::Mat A = randomMat(3, 3, CV_64F, 1, -2, 2), B = randomMat(3, 3, CV_64F, 2, -2, 2), p = randomMat(3, 1, CV_64F, 3, -100, 100);
        cvl::Mat lA = toL(A), lB = toL(B), lp = toL(p);
        record("Mat (operator*)", "3x3*3x3 64F", compare(A * B, lA * lB), 1e-15);
        record("Mat (operator*)", "3x3*3x1 64F", compare(A * p, lA * lp), 1e-12);
        record("Mat (operator+-)", "A+B-A*0.5", compare(A + B - A * 0.5, lA + lB - lA * 0.5));
        record("Mat (operator/)", "A/3", compare(A / 3.0, lA / 3.0));
        record("Mat::t", "3x3", compare(A.t(), lA.t()));
        cv::Mat F = randomMat(5, 7, CV_32F, 4, -2, 2), G = randomMat(7, 6, CV_32F, 5, -2, 2);
        record("Mat (operator*)", "5x7*7x6 32F", compare(F * G, toL(F) * toL(G)), 1e-5);
        cv::Mat im = randomMat(20, 30, CV_8U, 6);
        cvl::Mat lim = toL(im);
        record("Mat (compare ops)", "img>128", compare(im > 128, lim > 128));
        record("Mat (compare ops)", "img<=50", compare(im <= 50, lim <= 50));
        record("Mat (operator*)", "8U*1.7", compare(im * 1.7, lim * 1.7));
        record("Mat (operator+-)", "8U+Scalar", compare(im + cv::Scalar(100), lim + cvl::Scalar(100)));
    }
}

VTEST(core_convertTo) {
    int depths[] = {CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F};
    struct AB { double a, b; } abs_[] = {{1, 0}, {1.0 / 255, 0}, {255, 0}, {0.5, 0.5}, {1.7, -3.2}, {-0.333, 10.25}, {2, 0}, {1, 128}};
    int nTotal = 0;
    for (int sd : depths)
        for (int dd : depths)
            for (auto ab : abs_)
                for (int cn : {1, 3})
                    for (int layout = 0; layout < 3; layout++) {
                        int st = CV_MAKETYPE(sd, cn);
                        double lo = sd == CV_8U ? 0 : sd == CV_16U ? 0 : -1000, hi = sd == CV_8U ? 256 : 70000;
                        if (sd == CV_8S) { lo = -128; hi = 128; }
                        if (sd == CV_16S) { lo = -32768; hi = 32768; }
                        cv::Mat src = randomMat(layout == 2 ? 3 : 31, layout == 2 ? 5 : 47, st, 1000 + sd * 10 + dd, lo, hi);
                        if (sd >= CV_32F) {
                            // make sure we hit exact .5 rounding cases
                            cv::Mat s1 = src.reshape(1);
                            for (int i = 0; i < 40 && i < (int)s1.total(); i++) {
                                double v = (i - 20) + 0.5;
                                if (sd == CV_32F) s1.at<float>(i) = (float)v; else s1.at<double>(i) = v;
                            }
                        }
                        cv::Mat s = layout == 1 ? src(cv::Rect(3, 2, 33, 21)) : src;  // non-continuous ROI
                        cvl::Mat ls0 = toL(src);
                        cvl::Mat ls = layout == 1 ? ls0(cvl::Rect(3, 2, 33, 21)) : ls0;
                        cv::Mat d;
                        cvl::Mat ld;
                        s.convertTo(d, dd, ab.a, ab.b);
                        ls.convertTo(ld, dd, ab.a, ab.b);
                        char nm[128];
                        std::snprintf(nm, sizeof(nm), "%s->%s a=%g b=%g %s", tname(st).c_str(), tname(CV_MAKETYPE(dd, cn)).c_str(), ab.a, ab.b,
                                      layout == 0 ? "cont" : layout == 1 ? "roi" : "tiny");
                        record("Mat::convertTo", nm, compare(d, ld));
                        nTotal++;
                    }
    // in-place conversion
    for (auto ab : abs_) {
        cv::Mat a = randomMat(17, 23, CV_32F, 77, -500, 500);
        cvl::Mat la = toL(a);
        a.convertTo(a, CV_32F, ab.a, ab.b);
        la.convertTo(la, CV_32F, ab.a, ab.b);
        record("Mat::convertTo", "inplace 32F a=" + std::to_string(ab.a), compare(a, la));
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        cv::Mat d; cvl::Mat ld;
        Result& r = record("Mat::convertTo", "bench 1080p 8U->32F a=1/255", compare(cv::Mat(), cvl::Mat()));
        r.msRef = timeMs([&] { img.convertTo(d, CV_32F, 1.0 / 255); });
        r.msLite = timeMs([&] { limg.convertTo(ld, CV_32F, 1.0 / 255); });
    }
}

VTEST(core_bitwise) {
    int types[] = {CV_8UC1, CV_8UC3, CV_16UC1, CV_32SC1, CV_32FC1};
    for (int t : types)
        for (int useMask = 0; useMask < 3; useMask++)
            for (int roi = 0; roi < 2; roi++) {
                cv::Mat a0 = randomMat(41, 53, t, 11 + t, 0, 255), b0 = randomMat(41, 53, t, 12 + t, 0, 255);
                cv::Mat a = roi ? a0(cv::Rect(1, 2, 40, 33)) : a0, b = roi ? b0(cv::Rect(5, 3, 40, 33)) : b0;
                cvl::Mat la0 = toL(a0), lb0 = toL(b0);
                cvl::Mat la = roi ? la0(cvl::Rect(1, 2, 40, 33)) : la0, lb = roi ? lb0(cvl::Rect(5, 3, 40, 33)) : lb0;
                cv::Mat mask = useMask ? randomMat(a.rows, a.cols, CV_8U, 5, 0, 2) : cv::Mat();
                cvl::Mat lmask = toL(mask);
                std::string nm = tname(t) + (useMask == 1 ? " mask(existing dst)" : useMask == 2 ? " mask(new dst)" : "") + (roi ? " roi" : "");
                auto init = [&](cv::Mat& d, cvl::Mat& ld) {
                    if (useMask == 1) { d = randomMat(a.rows, a.cols, t, 9, 0, 255); ld = toL(d); }
                };
                {
                    cv::Mat d; cvl::Mat ld; init(d, ld);
                    cv::bitwise_and(a, b, d, mask); cvl::bitwise_and(la, lb, ld, lmask);
                    record("bitwise_and", nm, compare(d, ld));
                }
                {
                    cv::Mat d; cvl::Mat ld; init(d, ld);
                    cv::bitwise_or(a, b, d, mask); cvl::bitwise_or(la, lb, ld, lmask);
                    record("bitwise_or", nm, compare(d, ld));
                }
                {
                    cv::Mat d; cvl::Mat ld; init(d, ld);
                    cv::bitwise_not(a, d, mask); cvl::bitwise_not(la, ld, lmask);
                    record("bitwise_not", nm, compare(d, ld));
                }
                {
                    cv::Mat d; cvl::Mat ld; init(d, ld);
                    cv::bitwise_and(a, cv::Scalar(0x0F, 0xF0, 0x3C), d, mask); cvl::bitwise_and(la, cvl::Scalar(0x0F, 0xF0, 0x3C), ld, lmask);
                    record("bitwise_and", nm + " scalar", compare(d, ld));
                }
                {
                    cv::Mat d; cvl::Mat ld; init(d, ld);
                    cv::bitwise_or(a, cv::Scalar(0x81), d, mask); cvl::bitwise_or(la, cvl::Scalar(0x81), ld, lmask);
                    record("bitwise_or", nm + " scalar", compare(d, ld));
                }
            }
    // in-place
    cv::Mat a = randomMat(30, 30, CV_8U, 1), b = randomMat(30, 30, CV_8U, 2);
    cvl::Mat la = toL(a), lb = toL(b);
    cv::bitwise_not(a, a); cvl::bitwise_not(la, la);
    cv::bitwise_and(a, b, a); cvl::bitwise_and(la, lb, la);
    cv::bitwise_or(b, a, b); cvl::bitwise_or(lb, la, lb);
    record("bitwise_not", "inplace chain", compare(a, la));
    record("bitwise_or", "inplace chain", compare(b, lb));
}
