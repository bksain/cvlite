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
