// Verification of floodFill and pyrDown.
#include "test_common.hpp"

using namespace vt;

static std::string tn(int t) {
    static const char* d[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    return std::string(d[CV_MAT_DEPTH(t)]) + "C" + std::to_string(CV_MAT_CN(t));
}

// Image with large plateaus + gentle gradients so that fills are non-trivial.
static cv::Mat structuredImage(int rows, int cols, int type, uint64_t seed, int levels) {
    cv::Mat base = randomMat(rows / 8 + 2, cols / 8 + 2, CV_32FC(CV_MAT_CN(type)), seed, 0, levels);
    cv::Mat up;
    cv::resize(base, up, cv::Size(cols, rows), 0, 0, cv::INTER_NEAREST);
    cv::Mat noise = randomMat(rows, cols, CV_32FC(CV_MAT_CN(type)), seed + 1, 0, 2);
    cv::Mat grad(rows, cols, CV_32FC(CV_MAT_CN(type)));
    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols * CV_MAT_CN(type); x++) grad.ptr<float>(y)[x] = (float)((x % 23) / 11);
    cv::Mat f = up + grad;
    cv::Mat sel = randomMat(rows, cols, CV_8U, seed + 2, 0, 10) < 2;  // sparse noise
    cv::add(f, noise, f, sel);
    cv::Mat out;
    f.convertTo(out, type, CV_MAT_DEPTH(type) == CV_32F ? 0.75 : 1.0);
    return out;
}

VTEST(floodfill_cases) {
    int types[] = {CV_8UC1, CV_8UC3, CV_32SC1, CV_32SC3, CV_32FC1, CV_32FC3};
    struct D { double lo, up; } diffs[] = {{0, 0}, {1, 1}, {2, 2}, {0, 3}, {3, 0}, {1, 2}, {5, 5}, {0.5, 1.5}};
    int cases = 0;
    for (int t : types)
        for (int conn : {4, 8})
            for (int fmode = 0; fmode < 4; fmode++)
                for (auto df : diffs)
                    for (int useMask = 0; useMask < 2; useMask++) {
                        int levels = CV_MAT_DEPTH(t) == CV_8U ? 6 : 5;
                        cv::Mat img = structuredImage(61, 83, t, 100 + t * 7 + conn + fmode, levels);
                        cvl::Mat limg = toL(img);
                        int flags = conn;
                        if (fmode & 1) flags |= cv::FLOODFILL_FIXED_RANGE;
                        if (fmode & 2) flags |= cv::FLOODFILL_MASK_ONLY | (200 << 8);
                        cv::Point seed(17 + (cases % 40), 9 + (cases % 37));
                        cv::Scalar nv(250, 128, 7), lo = cv::Scalar::all(df.lo), up = cv::Scalar::all(df.up);
                        cv::Rect r;
                        cvl::Rect lr;
                        cv::Mat mask;
                        cvl::Mat lmask;
                        int a, la;
                        if (useMask || (flags & cv::FLOODFILL_MASK_ONLY)) {
                            mask = cv::Mat::zeros(img.rows + 2, img.cols + 2, CV_8U);
                            if (useMask) {  // obstacles
                                cv::line(mask, cv::Point(0, 30), cv::Point(84, 35), cv::Scalar(1), 1);
                                cv::circle(mask, cv::Point(40, 20), 9, cv::Scalar(7), 1);
                            }
                            lmask = toL(mask);
                            a = cv::floodFill(img, mask, seed, nv, &r, lo, up, flags);
                            la = cvl::floodFill(limg, lmask, cvl::Point(seed.x, seed.y), cvl::Scalar(250, 128, 7), &lr,
                                                cvl::Scalar::all(df.lo), cvl::Scalar::all(df.up), flags);
                        } else {
                            a = cv::floodFill(img, seed, nv, &r, lo, up, flags);
                            la = cvl::floodFill(limg, cvl::Point(seed.x, seed.y), cvl::Scalar(250, 128, 7), &lr,
                                                cvl::Scalar::all(df.lo), cvl::Scalar::all(df.up), flags);
                        }
                        char nm[160];
                        std::snprintf(nm, sizeof(nm), "%s conn%d %s%s lo=%g up=%g%s", tn(t).c_str(), conn,
                                      (fmode & 1) ? "FIXED" : "FLOAT", (fmode & 2) ? "|MASK_ONLY" : "", df.lo, df.up,
                                      useMask ? " +usermask" : "");
                        record("floodFill", std::string(nm) + " image", compare(img, limg));
                        if (!mask.empty()) record("floodFill", std::string(nm) + " mask", compare(mask, lmask));
                        bool ok = a == la && r.x == lr.x && r.y == lr.y && r.width == lr.width && r.height == lr.height;
                        char note[128];
                        std::snprintf(note, sizeof(note), "area %d/%d rect %d,%d,%d,%d / %d,%d,%d,%d", a, la, r.x, r.y, r.width,
                                      r.height, lr.x, lr.y, lr.width, lr.height);
                        recordBool("floodFill", std::string(nm) + " area+rect", ok, ok, note);
                        cases++;
                    }
    // Real images, several seeds, floating range (asymmetric) and fixed range
    for (auto& im : grayImages()) {
        for (int k = 0; k < 6; k++) {
            cv::Mat img = im.second.clone();
            cvl::Mat limg = toL(img);
            cv::Point seed((k * 97 + 13) % img.cols, (k * 61 + 7) % img.rows);
            int flags = (k % 2 ? 8 : 4) | (k >= 3 ? cv::FLOODFILL_FIXED_RANGE : 0);
            double lo = 2 + k, up = 4 + 2 * (k % 3);
            cv::Rect r;
            cvl::Rect lr;
            int a = cv::floodFill(img, seed, cv::Scalar(255), &r, cv::Scalar(lo), cv::Scalar(up), flags);
            int la = cvl::floodFill(limg, cvl::Point(seed.x, seed.y), cvl::Scalar(255), &lr, cvl::Scalar(lo), cvl::Scalar(up), flags);
            std::string nm = im.first + " seed" + std::to_string(k);
            record("floodFill", nm + " image", compare(img, limg));
            bool ok = a == la && r.x == lr.x && r.y == lr.y && r.width == lr.width && r.height == lr.height;
            recordBool("floodFill", nm + " area+rect", ok, ok, std::to_string(a) + " vs " + std::to_string(la));
        }
        // color fill
        cv::Mat col = im.first.find('.') != std::string::npos ? loadColor(im.first) : cv::Mat();
        if (!col.empty()) {
            cvl::Mat lcol = toL(col);
            cv::Mat mask = cv::Mat::zeros(col.rows + 2, col.cols + 2, CV_8U);
            cvl::Mat lmask = toL(mask);
            int a = cv::floodFill(col, mask, cv::Point(col.cols / 2, col.rows / 2), cv::Scalar(0, 255, 0), nullptr,
                                  cv::Scalar(6, 6, 6), cv::Scalar(9, 9, 9), 8 | (255 << 8));
            int la = cvl::floodFill(lcol, lmask, cvl::Point(col.cols / 2, col.rows / 2), cvl::Scalar(0, 255, 0), nullptr,
                                    cvl::Scalar(6, 6, 6), cvl::Scalar(9, 9, 9), 8 | (255 << 8));
            record("floodFill", im.first + " color image", compare(col, lcol));
            record("floodFill", im.first + " color mask", compare(mask, lmask));
            recordBool("floodFill", im.first + " color area", a == la, a == la);
        }
    }
    // seed already equal to newVal with simple fill -> OpenCV falls through to the gradient path
    {
        cv::Mat img = structuredImage(40, 50, CV_8UC1, 5, 4);
        img.at<uchar>(10, 10) = 3;
        cvl::Mat limg = toL(img);
        cv::Rect r;
        cvl::Rect lr;
        int a = cv::floodFill(img, cv::Point(10, 10), cv::Scalar(3), &r);
        int la = cvl::floodFill(limg, cvl::Point(10, 10), cvl::Scalar(3), &lr);
        record("floodFill", "seed==newVal image", compare(img, limg));
        recordBool("floodFill", "seed==newVal area", a == la && r == cv::Rect(lr.x, lr.y, lr.width, lr.height), true);
    }
    // ROI image
    {
        cv::Mat big = structuredImage(80, 90, CV_8UC1, 9, 4);
        cvl::Mat lbig = toL(big);
        cv::Mat roi = big(cv::Rect(10, 12, 50, 40));
        cvl::Mat lroi = lbig(cvl::Rect(10, 12, 50, 40));
        int a = cv::floodFill(roi, cv::Point(5, 5), cv::Scalar(99), nullptr, cv::Scalar(1), cv::Scalar(1), 8);
        int la = cvl::floodFill(lroi, cvl::Point(5, 5), cvl::Scalar(99), nullptr, cvl::Scalar(1), cvl::Scalar(1), 8);
        record("floodFill", "ROI parent image", compare(big, lbig));
        recordBool("floodFill", "ROI area", a == la, a == la);
    }
    if (benchEnabled()) {
        cv::Mat img = loadGray("lena.jpg");
        if (!img.empty()) {
            cvl::Mat limg = toL(img);
            Result& r = recordBool("floodFill", "bench lena lo=up=20 8-conn", true, true);
            r.msRef = timeMs([&] { cv::Mat t = img.clone(); cv::floodFill(t, cv::Point(256, 256), cv::Scalar(255), nullptr, cv::Scalar(20), cv::Scalar(20), 8); });
            r.msLite = timeMs([&] { cvl::Mat t = limg.clone(); cvl::floodFill(t, cvl::Point(256, 256), cvl::Scalar(255), nullptr, cvl::Scalar(20), cvl::Scalar(20), 8); });
        }
    }
}

VTEST(pyrdown_cases) {
    int depths[] = {CV_8U, CV_16U, CV_16S, CV_32F, CV_64F};
    int borders[] = {cv::BORDER_REFLECT_101, cv::BORDER_REPLICATE, cv::BORDER_REFLECT};
    cv::Size sizes[] = {{64, 48}, {63, 47}, {1, 1}, {2, 3}, {5, 7}, {37, 21}, {128, 3}};
    for (int d : depths)
        for (int cn = 1; cn <= 4; cn++)
            for (int b : borders)
                for (auto sz : sizes)
                    for (int dmode = 0; dmode < 2; dmode++) {
                        int t = CV_MAKETYPE(d, cn);
                        double lo = d == CV_16S ? -3000 : 0, hi = d == CV_8U ? 256 : d == CV_16U ? 65536 : 3000;
                        cv::Mat src = randomMat(sz.height, sz.width, t, 31 + d * 5 + cn, lo, hi);
                        cvl::Mat lsrc = toL(src);
                        cv::Size ds = dmode == 0 ? cv::Size() : cv::Size(sz.width / 2 > 0 ? sz.width / 2 : 1, sz.height / 2 > 0 ? sz.height / 2 : 1);
                        cv::Mat dst;
                        cvl::Mat ldst;
                        char nm[128];
                        std::snprintf(nm, sizeof(nm), "%s %dx%d border%d %s", tn(t).c_str(), sz.width, sz.height, b, dmode ? "dst=floor" : "dst=ceil");
                        try {
                            cv::pyrDown(src, dst, ds, b);
                        } catch (...) {
                            continue;  // size not supported by OpenCV
                        }
                        cvl::pyrDown(lsrc, ldst, cvl::Size(ds.width, ds.height), b);
                        record("pyrDown", nm, compare(dst, ldst));
                    }
    for (auto& im : grayImages()) {
        cv::Mat dst;
        cvl::Mat ldst;
        cv::pyrDown(im.second, dst);
        cvl::pyrDown(toL(im.second), ldst);
        record("pyrDown", im.first, compare(dst, ldst));
        cv::Mat f;
        im.second.convertTo(f, CV_32F, 1.0 / 255);
        cv::pyrDown(f, dst);
        cvl::pyrDown(toL(f), ldst);
        record("pyrDown", im.first + " 32F", compare(dst, ldst));
        cv::Mat roi = im.second(cv::Rect(3, 5, im.second.cols - 10, im.second.rows - 9));
        cvl::Mat lfull = toL(im.second);
        cv::pyrDown(roi, dst);
        cvl::pyrDown(lfull(cvl::Rect(3, 5, im.second.cols - 10, im.second.rows - 9)), ldst);
        record("pyrDown", im.first + " ROI", compare(dst, ldst));
    }
    if (benchEnabled()) {
        cv::Mat img = randomMat(1080, 1920, CV_8UC1, 3);
        cvl::Mat limg = toL(img);
        cv::Mat d;
        cvl::Mat ld;
        Result& r = recordBool("pyrDown", "bench 1080p 8UC1", true, true);
        r.msRef = timeMs([&] { cv::pyrDown(img, d); });
        r.msLite = timeMs([&] { cvl::pyrDown(limg, ld); });
    }
}
