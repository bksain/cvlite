// Verification of Mat::inv / invert / solve / determinant / eigen / SVD against OpenCV.
#include "test_common.hpp"

using namespace vt;

// Print every non-bit-exact comparison recorded so far (the summary only counts them).
static size_t g_lapackPrinted = 0;
static void dumpInexact() {
    auto& rs = results();
    for (; g_lapackPrinted < rs.size(); g_lapackPrinted++) {
        const Result& r = rs[g_lapackPrinted];
        if (!r.exact && r.pass)
            std::printf("  [inexact] %s / %s : mismatches=%lld/%lld maxAbs=%g maxULP=%lld\n", r.func.c_str(), r.name.c_str(),
                        r.mismatches, r.total, r.maxAbs, r.maxUlp);
    }
}

static std::string mname(int method) {
    switch (method) {
    case cv::DECOMP_LU: return "LU";
    case cv::DECOMP_SVD: return "SVD";
    case cv::DECOMP_EIG: return "EIG";
    case cv::DECOMP_CHOLESKY: return "CHOLESKY";
    case cv::DECOMP_QR: return "QR";
    }
    return "?";
}

// random well-conditioned / SPD / symmetric matrices
static cv::Mat makeMat(int rows, int cols, int type, int kind, uint64_t seed) {
    cv::Mat a = randomMat(rows, cols, CV_64F, seed, -1, 1);
    if (kind == 1 && rows == cols) {  // SPD: A*A^T + n*I
        cv::Mat s = a * a.t() + cv::Mat::eye(rows, rows, CV_64F) * (double)rows * 0.1;
        a = s;
    } else if (kind == 2 && rows == cols) {  // symmetric indefinite
        a = (a + a.t()) * 0.5;
    }
    cv::Mat r;
    a.convertTo(r, type);
    return r;
}

VTEST(lapack_invert) {
    int sizes[] = {1, 2, 3, 4, 6, 10, 17};
    int types[] = {CV_32F, CV_64F};
    for (int t : types)
        for (int n : sizes)
            for (int method : {cv::DECOMP_LU, cv::DECOMP_CHOLESKY, cv::DECOMP_SVD, cv::DECOMP_EIG})
                for (int rep = 0; rep < 3; rep++) {
                    int kind = method == cv::DECOMP_CHOLESKY ? 1 : method == cv::DECOMP_EIG ? 2 : (rep == 2 ? 1 : 0);
                    cv::Mat A = makeMat(n, n, t, kind, 100 + n * 7 + rep * 31 + method);
                    cv::Mat R;
                    double rr = cv::invert(A, R, method);
                    cvl::Mat L;
                    double rl = cvl::invert(toL(A), L, method);
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "%s %dx%d %s #%d", t == CV_32F ? "32F" : "64F", n, n, mname(method).c_str(), rep);
                    record("invert / Mat::inv", nm, compare(R, L), t == CV_32F ? 1e-3 : 1e-9);
                    recordBool("invert (return)", nm, rr == rl, rr == rl, std::to_string(rr) + " vs " + std::to_string(rl));
                }
    // Mat::inv() operator form, the user-facing API
    for (int t : types) {
        cv::Mat H = makeMat(3, 3, t, 0, 4242);
        cvl::Mat LH = toL(H);
        record("invert / Mat::inv", std::string("H.inv() 3x3 ") + (t == CV_32F ? "32F" : "64F"), compare(cv::Mat(H.inv()), cvl::Mat(LH.inv())));
        record("invert / Mat::inv", std::string("H.inv(SVD) 3x3 ") + (t == CV_32F ? "32F" : "64F"),
               compare(cv::Mat(H.inv(cv::DECOMP_SVD)), cvl::Mat(LH.inv(cvl::DECOMP_SVD))));
    }
    // pseudo-inverse of non-square matrices
    for (int t : types)
        for (auto sz : {std::make_pair(4, 6), std::make_pair(6, 4), std::make_pair(9, 3), std::make_pair(2, 5)}) {
            cv::Mat A = makeMat(sz.first, sz.second, t, 0, 555 + sz.first * 10 + sz.second);
            cv::Mat R;
            cv::invert(A, R, cv::DECOMP_SVD);
            cvl::Mat L;
            cvl::invert(toL(A), L, cvl::DECOMP_SVD);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "pinv %s %dx%d", t == CV_32F ? "32F" : "64F", sz.first, sz.second);
            record("invert / Mat::inv", nm, compare(R, L), t == CV_32F ? 1e-3 : 1e-9);
        }
    // singular / near-singular
    for (int t : types)
        for (int n : {2, 3, 5}) {
            cv::Mat A = makeMat(n, n, t, 0, 77 + n);
            A.row(0).copyTo(A.row(n - 1));  // exactly singular
            for (int method : {cv::DECOMP_LU, cv::DECOMP_SVD}) {
                cv::Mat R;
                double rr = cv::invert(A, R, method);
                cvl::Mat L;
                double rl = cvl::invert(toL(A), L, method);
                char nm[64];
                std::snprintf(nm, sizeof(nm), "singular %s %dx%d %s", t == CV_32F ? "32F" : "64F", n, n, mname(method).c_str());
                record("invert / Mat::inv", nm, compare(R, L), t == CV_32F ? 1e-3 : 1e-9);
                recordBool("invert (return)", nm, rr == rl, rr == rl, std::to_string(rr) + " vs " + std::to_string(rl));
            }
        }
    if (benchEnabled()) {
        cv::Mat H = makeMat(3, 3, CV_64F, 0, 1);
        cvl::Mat LH = toL(H);
        cv::Mat R; cvl::Mat L;
        Result& r = record("invert / Mat::inv", "bench 3x3 64F x1000", compare(cv::Mat(), cvl::Mat()));
        r.msRef = timeMs([&] { for (int i = 0; i < 1000; i++) R = H.inv(); });
        r.msLite = timeMs([&] { for (int i = 0; i < 1000; i++) L = LH.inv(); });
    }
    dumpInexact();
}

VTEST(lapack_determinant_solve_eigen_svd) {
    int types[] = {CV_32F, CV_64F};
    for (int t : types)
        for (int n : {1, 2, 3, 4, 7, 12}) {
            cv::Mat A = makeMat(n, n, t, 0, 900 + n);
            double dr = cv::determinant(A), dl = cvl::determinant(toL(A));
            cv::Mat d1(1, 1, CV_64F, &dr), d2(1, 1, CV_64F, &dl);
            record("determinant", std::string(t == CV_32F ? "32F " : "64F ") + std::to_string(n), compare(d1.clone(), d2.clone()));
        }
    for (int t : types)
        for (int n : {2, 3, 4, 8})
            for (int nb : {1, 3})
                for (int method : {cv::DECOMP_LU, cv::DECOMP_CHOLESKY, cv::DECOMP_SVD, cv::DECOMP_EIG, cv::DECOMP_QR}) {
                    int kind = method == cv::DECOMP_CHOLESKY || method == cv::DECOMP_EIG ? 1 : 0;
                    cv::Mat A = makeMat(n, n, t, kind, 300 + n + nb), B = makeMat(n, nb, t, 0, 400 + n + nb);
                    cv::Mat X;
                    bool rr = cv::solve(A, B, X, method);
                    cvl::Mat LX;
                    bool rl = cvl::solve(toL(A), toL(B), LX, method);
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "%s %dx%d nb=%d %s", t == CV_32F ? "32F" : "64F", n, n, nb, mname(method).c_str());
                    record("solve", nm, compare(X, LX), t == CV_32F ? 1e-3 : 1e-9);
                    recordBool("solve (return)", nm, rr == rl, true);
                }
    // over-determined least squares
    for (int t : types)
        for (int method : {(int)cv::DECOMP_SVD, (int)cv::DECOMP_QR, (int)cv::DECOMP_LU | (int)cv::DECOMP_NORMAL, (int)cv::DECOMP_CHOLESKY | (int)cv::DECOMP_NORMAL}) {
            cv::Mat A = makeMat(12, 4, t, 0, 1234), B = makeMat(12, 2, t, 0, 4321);
            cv::Mat X;
            cv::solve(A, B, X, method);
            cvl::Mat LX;
            cvl::solve(toL(A), toL(B), LX, method);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "lsq 12x4 %s m=%d", t == CV_32F ? "32F" : "64F", method);
            record("solve", nm, compare(X, LX), t == CV_32F ? 1e-3 : 1e-9);
        }
    for (int t : types)
        for (int n : {2, 3, 5, 9, 16}) {
            cv::Mat A = makeMat(n, n, t, 2, 700 + n);
            cv::Mat w, v;
            cv::eigen(A, w, v);
            cvl::Mat lw, lv;
            cvl::eigen(toL(A), lw, lv);
            std::string nm = std::string(t == CV_32F ? "32F " : "64F ") + std::to_string(n);
            record("eigen (values)", nm, compare(w, lw), t == CV_32F ? 1e-4 : 1e-10);
            record("eigen (vectors)", nm, compare(v, lv), t == CV_32F ? 1e-3 : 1e-9);
        }
    for (int t : types)
        for (auto sz : {std::make_pair(3, 3), std::make_pair(9, 9), std::make_pair(8, 5), std::make_pair(5, 8), std::make_pair(20, 9)})
            for (int flags : {0, 4 /*FULL_UV*/, 2 /*NO_UV*/}) {
                cv::Mat A = makeMat(sz.first, sz.second, t, 0, 800 + sz.first * 3 + sz.second);
                cv::Mat w, u, vt;
                cv::SVDecomp(A, w, u, vt, flags);
                cvl::Mat lw, lu, lvt;
                cvl::SVDecomp(toL(A), lw, lu, lvt, flags);
                char nm[64];
                std::snprintf(nm, sizeof(nm), "%s %dx%d flags=%d", t == CV_32F ? "32F" : "64F", sz.first, sz.second, flags);
                record("SVDecomp", std::string(nm) + " w", compare(w, lw), t == CV_32F ? 1e-4 : 1e-10);
                record("SVDecomp", std::string(nm) + " u", compare(u, lu), t == CV_32F ? 1e-3 : 1e-9);
                record("SVDecomp", std::string(nm) + " vt", compare(vt, lvt), t == CV_32F ? 1e-3 : 1e-9);
                if (flags == 0) {
                    cv::Mat B = makeMat(sz.first, 2, t, 0, 99), X;
                    cv::SVBackSubst(w, u, vt, B, X);
                    cvl::Mat LX;
                    cvl::SVBackSubst(lw, lu, lvt, toL(B), LX);
                    record("SVBackSubst", nm, compare(X, LX), t == CV_32F ? 1e-3 : 1e-9);
                }
            }
    dumpInexact();
}
