// Verification of dft/idft/mulSpectrums/getOptimalDFTSize/createHanningWindow/phaseCorrelate.
//
// OpenCV routes many DFT sizes to Intel IPP (ippsDFT/ippiDFT) when it is available; cvlite
// implements OpenCV's own FFT.  Every case is therefore compared twice:
//   "(IPP off)" : cv::ipp::setUseIPP(false)  -> expected bit-exact
//   "(IPP on)"  : default OpenCV build       -> expected equal up to FFT rounding (tolerance)
#include "test_common.hpp"

using namespace vt;

static size_t g_pcPrinted = 0;
static void dumpInexactPC() {
    auto& rs = results();
    for (; g_pcPrinted < rs.size(); g_pcPrinted++) {
        const Result& r = rs[g_pcPrinted];
        if (!r.exact && r.pass)
            std::printf("  [inexact] %s / %s : mismatches=%lld/%lld maxAbs=%g maxULP=%lld\n", r.func.c_str(), r.name.c_str(), r.mismatches,
                        r.total, r.maxAbs, r.maxUlp);
    }
}

struct IppScope {
    bool prev;
    explicit IppScope(bool use) : prev(cv::ipp::useIPP()) { cv::ipp::setUseIPP(use); }
    ~IppScope() { cv::ipp::setUseIPP(prev); }
};

static double relTol(const cv::Mat& ref, double rel) {
    double mx = cv::norm(ref, cv::NORM_INF);
    return std::max(1e-12, rel * std::max(1.0, mx));
}

VTEST(dft_transforms) {
    int sizes[][2] = {{1, 8}, {1, 7}, {8, 1}, {15, 1}, {4, 4}, {8, 8}, {16, 12}, {30, 30}, {31, 17}, {64, 48}, {45, 50}, {7, 11},
                      {13, 26}, {128, 96}, {100, 77}, {243, 125}, {49, 98}, {121, 33}};
    int depths[] = {CV_32F, CV_64F};
    for (int ipp = 0; ipp < 2; ipp++) {
        IppScope scope(ipp == 1);
        std::string tag = ipp ? " (IPP on)" : " (IPP off)";
        for (int d : depths)
            for (auto& sz : sizes) {
                int rows = sz[0], cols = sz[1];
                char base[64];
                std::snprintf(base, sizeof(base), "%s %dx%d", d == CV_32F ? "32F" : "64F", rows, cols);
                double rel = d == CV_32F ? 2e-5 : 1e-12;
                cv::Mat r = randomMat(rows, cols, d, 100 + rows * 7 + cols, -1, 1);
                cvl::Mat lr = toL(r);
                // forward real -> CCS
                cv::Mat F;
                cv::dft(r, F);
                cvl::Mat LF;
                cvl::dft(lr, LF);
                record("dft real->CCS" + tag, base, compare(F, LF), ipp ? relTol(F, rel) : -1);
                // forward real -> complex
                cv::Mat Fc;
                cv::dft(r, Fc, cv::DFT_COMPLEX_OUTPUT);
                cvl::Mat LFc;
                cvl::dft(lr, LFc, cvl::DFT_COMPLEX_OUTPUT);
                record("dft real->complex" + tag, base, compare(Fc, LFc), ipp ? relTol(Fc, rel) : -1);
                // inverse CCS -> real, scaled
                cv::Mat Ri;
                cv::idft(F, Ri, cv::DFT_SCALE);
                cvl::Mat LRi;
                cvl::idft(toL(F), LRi, cvl::DFT_SCALE);
                record("idft CCS->real" + tag, base, compare(Ri, LRi), ipp ? relTol(Ri, rel) : -1);
                // complex <-> complex
                cv::Mat z = randomMat(rows, cols, CV_MAKETYPE(d, 2), 200 + rows + cols, -1, 1);
                cv::Mat Z;
                cv::dft(z, Z);
                cvl::Mat LZ;
                cvl::dft(toL(z), LZ);
                record("dft complex" + tag, base, compare(Z, LZ), ipp ? relTol(Z, rel) : -1);
                cv::Mat Zi;
                cv::idft(Z, Zi, cv::DFT_SCALE);
                cvl::Mat LZi;
                cvl::idft(toL(Z), LZi, cvl::DFT_SCALE);
                record("idft complex" + tag, base, compare(Zi, LZi), ipp ? relTol(Zi, rel) : -1);
                // inverse complex -> real output
                cv::Mat Rr;
                cv::idft(Fc, Rr, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
                cvl::Mat LRr;
                cvl::idft(toL(Fc), LRr, cvl::DFT_SCALE | cvl::DFT_REAL_OUTPUT);
                record("idft complex->real" + tag, base, compare(Rr, LRr), ipp ? relTol(Rr, rel) : -1);
                // row-wise
                if (rows > 1 && cols > 1) {
                    cv::Mat Fr;
                    cv::dft(r, Fr, cv::DFT_ROWS);
                    cvl::Mat LFr;
                    cvl::dft(lr, LFr, cvl::DFT_ROWS);
                    record("dft rows" + tag, base, compare(Fr, LFr), ipp ? relTol(Fr, rel) : -1);
                }
                // in-place
                {
                    cv::Mat a = r.clone();
                    cv::dft(a, a);
                    cvl::Mat la = toL(r);
                    cvl::dft(la, la);
                    record("dft real->CCS" + tag, std::string(base) + " inplace", compare(a, la), ipp ? relTol(a, rel) : -1);
                }
            }
    }
    dumpInexactPC();
}

VTEST(dft_helpers) {
    bool ok = true;
    int bad = -1;
    for (int n = -3; n < 5000 && ok; n++)
        if (cv::getOptimalDFTSize(n) != cvl::getOptimalDFTSize(n)) ok = false, bad = n;
    for (int n : {65535, 65537, 100003, 1000001, 2125763999, 2125764000})
        if (cv::getOptimalDFTSize(n) != cvl::getOptimalDFTSize(n)) ok = false, bad = n;
    recordBool("getOptimalDFTSize", "n=-3..5000 + large", ok, true, ok ? "" : "first mismatch at " + std::to_string(bad));

    for (int d : {CV_32F, CV_64F})
        for (auto sz : {std::make_pair(8, 8), std::make_pair(9, 13), std::make_pair(1, 16), std::make_pair(17, 1), std::make_pair(32, 20)})
            for (int cn : {1, 2})
                for (int conj = 0; conj < 2; conj++) {
                    cv::Mat a = randomMat(sz.first, sz.second, CV_MAKETYPE(d, cn), 7, -1, 1), b = randomMat(sz.first, sz.second, CV_MAKETYPE(d, cn), 8, -1, 1);
                    cv::Mat c;
                    cv::mulSpectrums(a, b, c, 0, conj != 0);
                    cvl::Mat lc;
                    cvl::mulSpectrums(toL(a), toL(b), lc, 0, conj != 0);
                    char nm[64];
                    std::snprintf(nm, sizeof(nm), "%s %dx%d cn=%d conj=%d", d == CV_32F ? "32F" : "64F", sz.first, sz.second, cn, conj);
                    record("mulSpectrums", nm, compare(c, lc));
                    cv::Mat c2;
                    cv::mulSpectrums(a, b, c2, cv::DFT_ROWS, conj != 0);
                    cvl::Mat lc2;
                    cvl::mulSpectrums(toL(a), toL(b), lc2, cvl::DFT_ROWS, conj != 0);
                    record("mulSpectrums", std::string(nm) + " ROWS", compare(c2, lc2));
                }
    for (int ipp = 0; ipp < 2; ipp++) {
        IppScope scope(ipp == 1);  // OpenCV uses ippsMagnitude_32f/64f when IPP is enabled
        for (int d : {CV_32F, CV_64F}) {
            cv::Mat x = randomMat(23, 37, d, 3, -5, 5), y = randomMat(23, 37, d, 4, -5, 5), m;
            cv::magnitude(x, y, m);
            cvl::Mat lm;
            cvl::magnitude(toL(x), toL(y), lm);
            record(std::string("magnitude") + (ipp ? " (IPP on)" : " (IPP off)"), d == CV_32F ? "32F" : "64F", compare(m, lm), ipp ? 1e-5 : -1);
        }
    }
    for (int d : {CV_32F, CV_64F})
        for (auto sz : {cv::Size(2, 2), cv::Size(3, 5), cv::Size(64, 64), cv::Size(101, 77), cv::Size(640, 480)}) {
            cv::Mat w;
            cv::createHanningWindow(w, sz, d);
            cvl::Mat lw;
            cvl::createHanningWindow(lw, cvl::Size(sz.width, sz.height), d);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "%s %dx%d", d == CV_32F ? "32F" : "64F", sz.width, sz.height);
            record("createHanningWindow", nm, compare(w, lw));
        }
    dumpInexactPC();
}

static cv::Mat shiftImage(const cv::Mat& img, double dx, double dy) {
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, dy);
    cv::Mat out;
    cv::warpAffine(img, out, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return out;
}

static void comparePC(const std::string& func, const std::string& name, const cv::Mat& a, const cv::Mat& b, const cv::Mat& win, bool exact) {
    cv::Mat a1 = a.clone(), b1 = b.clone();  // phaseCorrelate may modify inputs in place (window)
    double resp = 0;
    cv::Point2d s = cv::phaseCorrelate(a1, b1, win, &resp);
    cvl::Mat la = toL(a), lb = toL(b), lw = toL(win);
    double lresp = 0;
    cvl::Point2d ls = cvl::phaseCorrelate(la, lb, lw, &lresp);
    cv::Mat r = (cv::Mat_<double>(1, 3) << s.x, s.y, resp);
    cv::Mat l = (cv::Mat_<double>(1, 3) << ls.x, ls.y, lresp);
    record(func, name, compare(r, l), exact ? -1 : 1e-5);  // IPP-on: float FFT rounding only
    // side effect parity: inputs multiplied by the window when no padding was needed
    record(func + " (input side-effect)", name, compare(a1, la), exact ? -1 : 1e-6);
}

VTEST(phase_correlate) {
    const char* files[] = {"lena.jpg", "building.jpg", "graf1.png", "baboon.jpg", "basketball1.png"};
    double shifts[][2] = {{3.25, -1.5}, {-7.75, 4.125}, {0.4, 0.3}, {12.0, -9.0}};
    for (int ipp = 0; ipp < 2; ipp++) {
        IppScope scope(ipp == 1);
        std::string func = std::string("phaseCorrelate") + (ipp ? " (IPP on)" : " (IPP off)");
        for (const char* f : files) {
            cv::Mat g = loadGray(f);
            if (g.empty()) continue;
            // crop to sizes that do / do not need padding
            cv::Mat crops[] = {g(cv::Rect(10, 10, 256, 192)), g(cv::Rect(5, 7, 250, 187)), g(cv::Rect(0, 0, 160, 120))};
            for (auto& crop : crops)
                for (auto& sh : shifts)
                    for (int d : {CV_32F, CV_64F})
                        for (int useWin = 0; useWin < 2; useWin++) {
                            cv::Mat a, b;
                            crop.convertTo(a, d);
                            shiftImage(crop, sh[0], sh[1]).convertTo(b, d);
                            cv::Mat win;
                            if (useWin) cv::createHanningWindow(win, a.size(), d);
                            char nm[128];
                            std::snprintf(nm, sizeof(nm), "%s %dx%d %s shift=(%.3g,%.3g)%s", f, crop.cols, crop.rows, d == CV_32F ? "32F" : "64F", sh[0],
                                          sh[1], useWin ? " hann" : "");
                            comparePC(func, nm, a, b, win, ipp == 0);
                        }
        }
    }
    if (benchEnabled()) {
        cv::Mat g = loadGray("lena.jpg");
        if (!g.empty())
            for (int ipp = 0; ipp < 2; ipp++)
                for (int d : {CV_32F, CV_64F}) {
                    IppScope scope(ipp == 1);
                    cv::Mat a, b, w;
                    g(cv::Rect(0, 0, 320, 240)).convertTo(a, d);
                    shiftImage(g(cv::Rect(0, 0, 320, 240)), 2.5, 1.5).convertTo(b, d);
                    cv::createHanningWindow(w, a.size(), d);
                    cvl::Mat la = toL(a), lb = toL(b), lw = toL(w);
                    std::string func = std::string("phaseCorrelate") + (ipp ? " (IPP on)" : " (IPP off)");
                    Result& r = record(func, std::string("bench 320x240 hann ") + (d == CV_32F ? "32F" : "64F"), compare(cv::Mat(), cvl::Mat()));
                    r.msRef = timeMs([&] { cv::Mat a1 = a.clone(), b1 = b.clone(); cv::phaseCorrelate(a1, b1, w); });
                    r.msLite = timeMs([&] { cvl::Mat a1 = la.clone(), b1 = lb.clone(); cvl::phaseCorrelate(a1, b1, lw); });
                }
    }
    dumpInexactPC();
}
