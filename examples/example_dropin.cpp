// Compiles against cvlite through the compat include path: the code is plain OpenCV code.
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <vector>

int main() {
    cv::Mat img(240, 320, CV_8UC1);
    for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) img.at<uchar>(y, x) = (uchar)(((x / 16 + y / 16) % 2) * 200 + (x * y) % 37);
    cv::Mat small, blurred;
    cv::resize(img, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
    cv::GaussianBlur(small, blurred, cv::Size(5, 5), 1.2);
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(blurred, corners, 200, 0.01, 5);
    cv::Mat shifted = cv::Mat::zeros(blurred.size(), blurred.type());
    blurred(cv::Rect(0, 0, blurred.cols - 3, blurred.rows - 2)).copyTo(shifted(cv::Rect(3, 2, blurred.cols - 3, blurred.rows - 2)));
    std::vector<cv::Point2f> next;
    std::vector<uchar> status;
    std::vector<float> err;
    cv::calcOpticalFlowPyrLK(blurred, shifted, corners, next, status, err);
    std::vector<cv::Point2f> a, b;
    for (size_t i = 0; i < corners.size(); i++)
        if (status[i]) { a.push_back(corners[i]); b.push_back(next[i]); }
    cv::Mat inliers;
    cv::Mat H = cv::findHomography(a, b, cv::RANSAC, 2.0, inliers);
    cv::Mat Hinv = H.inv();
    cv::Mat f1, f2;
    blurred.convertTo(f1, CV_32F);
    shifted.convertTo(f2, CV_32F);
    double response = 0;
    cv::Point2d shift = cv::phaseCorrelate(f1, f2, cv::noArray(), &response);
    cv::Mat mask = cv::Mat::zeros(blurred.rows + 2, blurred.cols + 2, CV_8U);
    cv::Mat filled = blurred.clone();
    int area = cv::floodFill(filled, mask, cv::Point(10, 10), cv::Scalar(255), nullptr, cv::Scalar(3), cv::Scalar(3));
    cv::Mat dil, inv, both;
    cv::dilate(mask, dil, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    cv::bitwise_not(dil, inv);
    cv::bitwise_and(inv, cv::Mat::ones(inv.size(), inv.type()) * 255, both);
    std::printf("corners=%zu tracked=%zu inliers=%d shift=(%.3f, %.3f) resp=%.3f area=%d\n", corners.size(), a.size(),
                inliers.empty() ? 0 : cv::countNonZero(inliers), shift.x, shift.y, response, area);
    std::printf("H=\n");
    for (int i = 0; i < 3; i++) std::printf("  %10.5f %10.5f %10.5f\n", H.at<double>(i, 0), H.at<double>(i, 1), H.at<double>(i, 2));
    std::printf("Hinv(0,2)=%.5f\n", Hinv.at<double>(0, 2));
    return 0;
}
