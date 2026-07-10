#ifndef USB_CAM__VIRTUAL_LIDAR_2D_NODE_HPP_
#define USB_CAM__VIRTUAL_LIDAR_2D_NODE_HPP_

#include <memory>
#include <string>
#include <unordered_map>

#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/time_synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>

#include <opencv2/opencv.hpp>
#include <opencv2/ximgproc.hpp>

namespace usb_cam {

class VirtualLidar2DNode : public rclcpp::Node {
public:
  static std::string const kDefaultTopicImageLeft;
  static std::string const kDefaultTopicImageRight;

  struct ImageEncodingInfo {
    std::string encoding{"mono8"};
    int32_t cv_cvtcolor_flag{-1};
  };
  static std::unordered_map<std::string, ImageEncodingInfo> const
      kSupportedImageEncodings;

  struct StereoMatcherParams {
    int32_t sgbm_min_disp{0};
    int32_t sgbm_num_disps{128};
    int32_t sgbm_block_size{21};
    int32_t sgbm_p1{2000};
    int32_t sgbm_p2{2500};
    int32_t sgbm_disp_12_max_diff{5};
    int32_t sgbm_prefilter_cap{31};
    int32_t sgbm_uniqueness_ratio{20};
    int32_t sgbm_speckle_window_size{1};
    int32_t sgbm_speckle_range{1};
    std::string sgbm_mode_name{"SGBM"};
    bool filter_disp_map{false};
    double wls_lambda{8000};
    double wls_sigma{1.5};

    std::string DebugStr() const {
      std::stringstream ss{};
      ss << "Stereo Matcher Params:\n";
      ss << "\tsgbm_min_disp: " << sgbm_min_disp << "\n";
      ss << "\tsgbm_num_disps: " << sgbm_num_disps << "\n";
      ss << "\tsgbm_block_size: " << sgbm_block_size << "\n";
      ss << "\tsgbm_p1: " << sgbm_p1 << "\n";
      ss << "\tsgbm_p2: " << sgbm_p2 << "\n";
      ss << "\tsgbm_disp_12_max_diff: " << sgbm_disp_12_max_diff << "\n";
      ss << "\tsgbm_prefilter_cap: " << sgbm_prefilter_cap << "\n";
      ss << "\tsgbm_uniqueness_ratio: " << sgbm_uniqueness_ratio << "\n";
      ss << "\tsgbm_speckle_window_size: " << sgbm_speckle_window_size << "\n";
      ss << "\tsgbm_speckle_range: " << sgbm_speckle_range << "\n";
      ss << "\tsgbm_mode_name: " << sgbm_mode_name << "\n";
      ss << "\tfilter_disp_map: " << filter_disp_map << "\n";
      ss << "\twls_lambda: " << wls_lambda << "\n";
      ss << "\twls_sigma: " << wls_sigma << "\n";

      return ss.str();
    }
  };

  struct DepthFilterParams {
    float max_abs_depth_diff{0.2f};
    float min_depth{0.3f};
    float max_depth{3.0f};

    std::string DebugStr() const {
      std::stringstream ss{};
      ss << "Depth Filter Params:\n";
      ss << "\tmax_abs_depth_diff: " << max_abs_depth_diff << "\n";
      ss << "\tmin_depth: " << min_depth << "\n";
      ss << "\tmax_depth: " << max_depth;

      return ss.str();
    }
  };

  explicit VirtualLidar2DNode(rclcpp::NodeOptions const &options);
  ~VirtualLidar2DNode() {}

  void callback_stereo(
      sensor_msgs::msg::Image::ConstSharedPtr const &msg_image_left,
      sensor_msgs::msg::Image::ConstSharedPtr const &msg_image_right);

  static bool IsImageEncodingSupported(std::string const &encoding) {
    return kSupportedImageEncodings.find(encoding) !=
           kSupportedImageEncodings.end();
  }

  static std::string PrintSupportedImageEncodings() {
    std::stringstream ss{};
    ss << "[";
    for (auto it{kSupportedImageEncodings.begin()};
         it != kSupportedImageEncodings.end(); ++it) {
      ss << it->first;
      if (it != std::prev(kSupportedImageEncodings.end())) {
        ss << ", ";
      }
    }
    ss << "]";

    return ss.str();
  }

  static void ConvertColorToGrayscale(cv::Mat const &src, cv::Mat &dst,
                                      std::string const &src_encoding) {
    int32_t const cv_cvtcolor_flag{
        kSupportedImageEncodings.at(src_encoding).cv_cvtcolor_flag};
    if (0 <= cv_cvtcolor_flag) {
      cv::cvtColor(src, dst, cv_cvtcolor_flag);
    }
  }

private:
  struct CameraCalibInfo {
    std::string data_dir{""};
    cv::Size original_image_size{};
    double fx_1{0.0};
    double fy_1{0.0};
    double cx_1{0.0};
    double cy_1{0.0};
    std::vector<double> dist_1{};
    double fx_2{0.0};
    double fy_2{0.0};
    double cx_2{0.0};
    double cy_2{0.0};
    std::vector<double> dist_2{};
    std::vector<double> R{};
    std::vector<double> T{};
  };

  struct StereoRectificationInfo {
    cv::Mat R1{};
    cv::Mat P1{};
    cv::Mat R2{};
    cv::Mat P2{};
    cv::Mat Q{};
    cv::Mat Q_roi{};
    cv::Mat map1_left{};
    cv::Mat map2_left{};
    cv::Mat map1_right{};
    cv::Mat map2_right{};
  };

  struct CameraInfo {
    CameraCalibInfo calib_info{};
    StereoRectificationInfo rect_info{};
    cv::Size roi_size{};
    cv::Point2i roi_offset{};
    cv::Rect roi_region{};
    int32_t half_roi_height{15};
  };

  void SetUp() {
    SetUpStereoMatcher();
    SetUpCameraInfo();
    SetUpDepthFilter();
    SetUpSubscribersAndPublishers();
  }

  void SetUpStereoMatcher();

  void SetUpCameraInfo();

  void SetUpDepthFilter();

  void SetUpSubscribersAndPublishers();

  void
  ComputeDisparityMap(cv_bridge::CvImageConstPtr const &original_cv_ptr_left,
                      cv_bridge::CvImageConstPtr const &original_cv_ptr_right);

  void ComputeAndPublishPointCloud(rclcpp::Time const &stamp);

private:
  std::string topic_image_left_{};
  std::shared_ptr<message_filters::Subscriber<sensor_msgs::msg::Image>>
      sub_image_left_{};
  std::string topic_image_right_{};
  std::shared_ptr<message_filters::Subscriber<sensor_msgs::msg::Image>>
      sub_image_right_{};
  typedef message_filters::sync_policies::ExactTime<sensor_msgs::msg::Image,
                                                    sensor_msgs::msg::Image>
      SyncPolicy;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_images_{};

  std::string topic_point_cloud_{"/point_cloud"};
  rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr pub_point_cloud_{};

  StereoMatcherParams stereo_matcher_params_{};
  cv::Ptr<cv::StereoMatcher> stereo_matcher_{};
  cv::Ptr<cv::StereoMatcher> stereo_matcher_right_{nullptr};
  cv::Ptr<cv::ximgproc::DisparityWLSFilter> disparity_filter_{nullptr};

  cv::Mat rect_roi_left_{};
  cv::Mat rect_roi_right_{};
  cv::Mat disp_map_left_{};
  cv::Mat disp_map_right_{};
  //* The final disparity map
  cv::Mat disp_map_{};
  cv::Mat point_map_{};
  bool is_first_frame_{true};
  cv::Mat prev_point_map_{};
  DepthFilterParams depth_filter_params_{};

  CameraInfo camera_info_{};
};

} // namespace usb_cam

#endif // USB_CAM__VIRTUAL_LIDAR_NODE_2D_HPP_