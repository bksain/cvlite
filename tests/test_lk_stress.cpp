// Randomised stress test for calcOpticalFlowPyrLK (the most important function for the user).
// Covers window sizes 3..41 (incl. widths where KleidiCV / OpenCV take scalar or masked-tail
// paths), 1/3/4 channels, 0..5 pyramid levels, all criteria/flag combinations, points that leave
// the image, extra real image pairs and synthetic warps with noise.
#include "test_common.hpp"

#include <random>

using namespace vt;

namespace {

struct Pair {
    std::string name;
    cv::Mat a, b;
};

std::vector<Pair> lkPairs() {
    std::vector<Pair> v;
    const char* pairs[][2] = {{"basketball1.png", "basketball2.png"}, {"graf1.png", "graf3.png"},     {"aloeL.jpg", "aloeR.jpg"},
                              {"left01.jpg", "left02.jpg"},           {"box.png", "box_in_scene.png"}, {"Blender_Suzanne1.jpg", "Blender_Suzanne2.jpg"},
                              {"leuvenA.jpg", "leuvenB.jpg"},         {"aero1.jpg", "aero3.jpg"}};
    for (auto& p : pairs) {
        cv::Mat a = loadColor(p[0]), b = loadColor(p[1]);
        if (a.empty() || b.empty()) continue;
        // keep emulated (QEMU) runs reasonable: at most ~640 px wide
        if (a.cols > 640) cv::resize(a, a, cv::Size(640, a.rows * 640 / a.cols), 0, 0, cv::INTER_AREA);
        if (b.size() != a.size()) cv::resize(b, b, a.size(), 0, 0, cv::INTER_AREA);
        v.push_back({p[0], a, b});
    }
    // synthetic: random affine warp + noise of a natural image
    cv::Mat base = loadColor("lena.jpg");
    if (!base.empty()) {
        cv::RNG rng(4242);
        for (int i = 0; i < 3; i++) {
            double ang = rng.uniform(-0.05, 0.05), sc = rng.uniform(0.95, 1.05);
            cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(base.cols / 2.f, base.rows / 2.f), ang * 57.3, sc);
            M.at<double>(0, 2) += rng.uniform(-12.0, 12.0);
            M.at<double>(1, 2) += rng.uniform(-12.0, 12.0);
            cv::Mat w, noise(base.size(), CV_16SC3);
            cv::warpAffine(base, w, M, base.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
            rng.fill(noise, cv::RNG::NORMAL, 0, 3);
            cv::Mat ws;
            w.convertTo(ws, CV_16SC3);
            ws += noise;
            ws.convertTo(w, CV_8UC3);
            v.push_back({"lena_warp" + std::to_string(i), base, w});
        }
    }
    return v;
}

}  // namespace

VTEST(lk_stress_random) {
    auto pairs = lkPairs();
    std::mt19937 gen(20261202);
    const int wins[] = {3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 41};
    int ncases = 0;
    for (size_t pi = 0; pi < pairs.size(); pi++) {
        for (int rep = 0; rep < 8; rep++) {
            int cn = rep % 4 == 1 ? 3 : rep % 4 == 3 ? 4 : 1;
            cv::Mat a, b;
            if (cn == 1) {
                cv::cvtColor(pairs[pi].a, a, cv::COLOR_BGR2GRAY);
                cv::cvtColor(pairs[pi].b, b, cv::COLOR_BGR2GRAY);
            } else if (cn == 3) {
                a = pairs[pi].a;
                b = pairs[pi].b;
            } else {
                cv::cvtColor(pairs[pi].a, a, cv::COLOR_BGR2BGRA);
                cv::cvtColor(pairs[pi].b, b, cv::COLOR_BGR2BGRA);
            }
            cv::Size win(wins[gen() % 15], wins[gen() % 15]);
            if (gen() % 2) win.height = win.width;
            int maxLevel = (int)(gen() % 6);
            int ctype = (int)(gen() % 3) + 1;  // COUNT, EPS, COUNT+EPS
            cv::TermCriteria crit(ctype, 5 + (int)(gen() % 40), std::pow(10.0, -1.0 - (double)(gen() % 4)));
            int flags = 0;
            double minEig = (gen() % 3 == 0) ? 1e-3 : (gen() % 2 ? 1e-4 : 0.0);
            if (gen() % 4 == 0) flags |= cv::OPTFLOW_LK_GET_MIN_EIGENVALS;
            bool useInit = gen() % 4 == 0;
            if (useInit) flags |= cv::OPTFLOW_USE_INITIAL_FLOW;

            cv::Mat gray;
            if (cn == 1) gray = a;
            else cv::cvtColor(a, gray, cn == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
            std::vector<cv::Point2f> pts;
            cv::goodFeaturesToTrack(gray, pts, 300, 0.005, 4);
            // add points near / beyond the border so they leave the image during tracking
            std::uniform_real_distribution<float> ux(-8.f, (float)a.cols + 8.f), uy(-8.f, (float)a.rows + 8.f);
            for (int i = 0; i < 20; i++) pts.push_back(cv::Point2f(ux(gen), uy(gen)));
            for (int i = 0; i < 10; i++) pts.push_back(cv::Point2f((float)(gen() % 3), (float)(gen() % a.rows)));

            std::vector<cv::Point2f> next;
            std::vector<cvl::Point2f> lnext;
            if (useInit) {
                std::normal_distribution<float> nd(0.f, 4.f);
                for (auto& p : pts) next.push_back(cv::Point2f(p.x + nd(gen), p.y + nd(gen)));
                lnext = toL(next);
            }
            std::vector<uchar> st, lst;
            std::vector<float> er, ler;
            cv::calcOpticalFlowPyrLK(a, b, pts, next, st, er, win, maxLevel, crit, flags, minEig);
            cvl::calcOpticalFlowPyrLK(toL(a), toL(b), toL(pts), lnext, lst, ler, cvl::Size(win.width, win.height), maxLevel,
                                      cvl::TermCriteria(crit.type, crit.maxCount, crit.epsilon), flags, minEig);
            char nm[256];
            std::snprintf(nm, sizeof(nm), "%s cn=%d win=%dx%d L=%d crit=%d/%d/%g flags=%d minEig=%g", pairs[pi].name.c_str(), cn, win.width,
                          win.height, maxLevel, crit.type, crit.maxCount, crit.epsilon, flags, minEig);
            record("LK stress nextPts", nm, compare(cv::Mat(next).reshape(1), toC(cvl::Mat(lnext)).reshape(1)));
            record("LK stress status", nm, compare(cv::Mat(st), toC(cvl::Mat(lst))));
            // err is only defined for tracked points (or always with GET_MIN_EIGENVALS)
            std::vector<float> e1, e2;
            for (size_t i = 0; i < st.size() && i < lst.size(); i++)
                if (st[i] || (flags & cv::OPTFLOW_LK_GET_MIN_EIGENVALS)) {
                    e1.push_back(er[i]);
                    e2.push_back(ler[i]);
                }
            record("LK stress err", nm, compare(cv::Mat(e1), cv::Mat(e2)));
            ncases++;
        }
    }
    std::printf("  lk_stress_random: %d configurations\n", ncases);
}

// Deterministic edge cases: window row widths W = winWidth*cn from 3 to 36 (OpenCV needs win >= 3), which
// exercises the scalar path (W<4), the single 4-pixel block (W==4), the masked tail (W%4!=0)
// and SVE2 partial chunks of KleidiCV-compatible builds as well as OpenCV's own tails.
VTEST(lk_small_windows) {
    cv::Mat a = loadColor("basketball1.png"), b = loadColor("basketball2.png");
    if (a.empty() || b.empty()) return;
    cv::resize(a, a, cv::Size(320, 240), 0, 0, cv::INTER_AREA);
    cv::resize(b, b, cv::Size(320, 240), 0, 0, cv::INTER_AREA);
    for (int cn : {1, 3, 4}) {
        cv::Mat A, B, gray;
        if (cn == 1) { cv::cvtColor(a, A, cv::COLOR_BGR2GRAY); cv::cvtColor(b, B, cv::COLOR_BGR2GRAY); }
        else if (cn == 3) { A = a; B = b; }
        else { cv::cvtColor(a, A, cv::COLOR_BGR2BGRA); cv::cvtColor(b, B, cv::COLOR_BGR2BGRA); }
        cv::cvtColor(a, gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> pts;
        cv::goodFeaturesToTrack(gray, pts, 120, 0.01, 5);
        for (int ww = 3; ww <= 9; ww++)
            for (int wh : {3, 4, 7}) {
                std::vector<cv::Point2f> next;
                std::vector<cvl::Point2f> lnext;
                std::vector<uchar> st, lst;
                std::vector<float> er, ler;
                cv::calcOpticalFlowPyrLK(A, B, pts, next, st, er, cv::Size(ww, wh), 2);
                cvl::calcOpticalFlowPyrLK(toL(A), toL(B), toL(pts), lnext, lst, ler, cvl::Size(ww, wh), 2);
                char nm[96];
                std::snprintf(nm, sizeof(nm), "cn=%d win=%dx%d (W=%d)", cn, ww, wh, ww * cn);
                record("LK small windows nextPts", nm, compare(cv::Mat(next).reshape(1), toC(cvl::Mat(lnext)).reshape(1)));
                record("LK small windows status", nm, compare(cv::Mat(st), toC(cvl::Mat(lst))));
                std::vector<float> e1, e2;
                for (size_t i = 0; i < st.size() && i < lst.size(); i++)
                    if (st[i]) { e1.push_back(er[i]); e2.push_back(ler[i]); }
                record("LK small windows err", nm, compare(cv::Mat(e1), cv::Mat(e2)));
            }
    }
}

// OpenCV rejects windows smaller than 3x3; cvlite must do the same.
VTEST(lk_invalid_window) {
    cv::Mat a = cv::Mat::zeros(64, 64, CV_8U);
    std::vector<cv::Point2f> pts{{32.f, 32.f}}, next;
    std::vector<uchar> st;
    std::vector<float> er;
    bool ocvThrew = false, liteThrew = false;
    try { cv::calcOpticalFlowPyrLK(a, a, pts, next, st, er, cv::Size(2, 5)); } catch (...) { ocvThrew = true; }
    std::vector<cvl::Point2f> lnext;
    try { cvl::calcOpticalFlowPyrLK(toL(a), toL(a), toL(pts), lnext, st, er, cvl::Size(2, 5)); } catch (...) { liteThrew = true; }
    recordBool("LK invalid window", "win 2x5 throws", ocvThrew == liteThrew, ocvThrew == liteThrew,
               std::string("OpenCV ") + (ocvThrew ? "threw" : "ok") + ", cvlite " + (liteThrew ? "threw" : "ok"));
}
