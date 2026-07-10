#include "usb_cam/virtual_lidar_2d_node.hpp"
#include "simple_json/json.hpp"

namespace usb_cam {

std::string const VirtualLidar2DNode::kDefaultTopicImageLeft{
    "/camera/image_raw/left"};
std::string const VirtualLidar2DNode::kDefaultTopicImageRight{
    "/camera/image_raw/right"};
std::unordered_map<std::string, VirtualLidar2DNode::ImageEncodingInfo> const
    VirtualLidar2DNode::kSupportedImageEncodings{
        {sensor_msgs::image_encodings::MONO8,
         {sensor_msgs::image_encodings::MONO8, -1}},
        {sensor_msgs::image_encodings::RGB8,
         {sensor_msgs::image_encodings::RGB8, cv::COLOR_RGB2GRAY}},
        {sensor_msgs::image_encodings::BGR8,
         {sensor_msgs::image_encodings::BGR8, cv::COLOR_BGR2GRAY}}};

VirtualLidar2DNode::VirtualLidar2DNode(rclcpp::NodeOptions const &options)
    : Node("virtual_lidar_2d_node", options) {
  this->declare_parameter("calib_info_path", "");
  this->declare_parameter("half_roi_height", 15);
  this->declare_parameter("topic_image_left", kDefaultTopicImageLeft);
  this->declare_parameter("topic_image_right", kDefaultTopicImageRight);
  this->declare_parameter("depth_filter_params.max_abs_depth_diff", 0.1);
  this->declare_parameter("depth_filter_params.min_depth", 0.1);
  this->declare_parameter("depth_filter_params.max_depth", 5.0);
  this->declare_parameter("stereo_matcher_params.sgbm_min_disp", 1);
  this->declare_parameter("stereo_matcher_params.sgbm_num_disps", 128);
  this->declare_parameter("stereo_matcher_params.sgbm_block_size", 21);
  this->declare_parameter("stereo_matcher_params.sgbm_p1", 2000);
  this->declare_parameter("stereo_matcher_params.sgbm_p2", 2500);
  this->declare_parameter("stereo_matcher_params.sgbm_disp_12_max_diff", 5);
  this->declare_parameter("stereo_matcher_params.sgbm_prefilter_cap", 31);
  this->declare_parameter("stereo_matcher_params.sgbm_uniqueness_ratio", 20);
  this->declare_parameter("stereo_matcher_params.sgbm_speckle_window_size", 1);
  this->declare_parameter("stereo_matcher_params.sgbm_speckle_range", 1);
  this->declare_parameter("stereo_matcher_params.sgbm_mode", "sgbm");
  this->declare_parameter("stereo_matcher_params.filter_disp_map", false);
  this->declare_parameter("stereo_matcher_params.wls_lambda", 8000.0);
  this->declare_parameter("stereo_matcher_params.wls_sigma", 1.5);

  SetUp();

  is_first_frame_ = true;
}

void VirtualLidar2DNode::callback_stereo(
    sensor_msgs::msg::Image::ConstSharedPtr const &msg_image_left,
    sensor_msgs::msg::Image::ConstSharedPtr const &msg_image_right) {
  if (!IsImageEncodingSupported(msg_image_left->encoding)) {
    RCLCPP_FATAL(
        this->get_logger(),
        "Left image encoding is not supported! Supported encoding(s): %s",
        PrintSupportedImageEncodings().c_str());
    return;
  }
  if (!IsImageEncodingSupported(msg_image_right->encoding)) {
    RCLCPP_FATAL(
        this->get_logger(),
        "Right image encoding is not supported! Supported encoding(s): %s",
        PrintSupportedImageEncodings().c_str());
    return;
  }
  cv::Size const &expected_image_size{
      camera_info_.calib_info.original_image_size};
  cv::Size const left_size{static_cast<int32_t>(msg_image_left->width),
                           static_cast<int32_t>(msg_image_left->height)};
  cv::Size const right_size{static_cast<int32_t>(msg_image_right->width),
                            static_cast<int32_t>(msg_image_right->height)};
  if (expected_image_size != left_size || expected_image_size != right_size) {
    RCLCPP_FATAL_STREAM(this->get_logger(),
                        "Image sizes mismatched! "
                            << "left_size: " << left_size << ", "
                            << "right_size: " << right_size << ", "
                            << "expected_size: " << expected_image_size);
    return;
  }

  auto const cv_left_ptr{
      cv_bridge::toCvShare(msg_image_left, msg_image_left->encoding)};
  auto const cv_right_ptr{
      cv_bridge::toCvShare(msg_image_right, msg_image_right->encoding)};

  cv::Mat vis_frame{};
  cv::hconcat(std::vector<cv::Mat>{cv_left_ptr->image, cv_right_ptr->image},
              vis_frame);
  cv::imshow("Frame", vis_frame);
  cv::waitKey(1);

  ComputeDisparityMap(cv_left_ptr, cv_right_ptr);
  ComputeAndPublishPointCloud(msg_image_left->header.stamp);
}

void VirtualLidar2DNode::SetUpStereoMatcher() {
  this->get_parameter("stereo_matcher_params.sgbm_min_disp",
                      stereo_matcher_params_.sgbm_min_disp);
  this->get_parameter("stereo_matcher_params.sgbm_num_disps",
                      stereo_matcher_params_.sgbm_num_disps);
  this->get_parameter("stereo_matcher_params.sgbm_block_size",
                      stereo_matcher_params_.sgbm_block_size);
  this->get_parameter("stereo_matcher_params.sgbm_p1",
                      stereo_matcher_params_.sgbm_p1);
  this->get_parameter("stereo_matcher_params.sgbm_p2",
                      stereo_matcher_params_.sgbm_p2);
  this->get_parameter("stereo_matcher_params.sgbm_disp_12_max_diff",
                      stereo_matcher_params_.sgbm_disp_12_max_diff);
  this->get_parameter("stereo_matcher_params.sgbm_prefilter_cap",
                      stereo_matcher_params_.sgbm_prefilter_cap);
  this->get_parameter("stereo_matcher_params.sgbm_uniqueness_ratio",
                      stereo_matcher_params_.sgbm_uniqueness_ratio);
  this->get_parameter("stereo_matcher_params.sgbm_speckle_window_size",
                      stereo_matcher_params_.sgbm_speckle_window_size);
  this->get_parameter("stereo_matcher_params.sgbm_speckle_range",
                      stereo_matcher_params_.sgbm_speckle_range);
  this->get_parameter("stereo_matcher_params.sgbm_mode_name",
                      stereo_matcher_params_.sgbm_mode_name);
  this->get_parameter("stereo_matcher_params.filter_disp_map",
                      stereo_matcher_params_.filter_disp_map);
  this->get_parameter("stereo_matcher_params.wls_lambda",
                      stereo_matcher_params_.wls_lambda);
  this->get_parameter("stereo_matcher_params.wls_sigma",
                      stereo_matcher_params_.wls_sigma);
  std::cout << stereo_matcher_params_.DebugStr() << std::endl;

  int32_t sgbm_mode{};
  if ("SGBM" == stereo_matcher_params_.sgbm_mode_name) {
    sgbm_mode = cv::StereoSGBM::MODE_SGBM;
  } else if ("HH" == stereo_matcher_params_.sgbm_mode_name) {
    sgbm_mode = cv::StereoSGBM::MODE_HH;
  } else if ("SGBM_3WAY" == stereo_matcher_params_.sgbm_mode_name) {
    sgbm_mode = cv::StereoSGBM::MODE_SGBM_3WAY;
  } else if ("HH4" == stereo_matcher_params_.sgbm_mode_name) {
    sgbm_mode = cv::StereoSGBM::MODE_HH4;
  }
  stereo_matcher_ = cv::StereoSGBM::create(
      stereo_matcher_params_.sgbm_min_disp,
      stereo_matcher_params_.sgbm_num_disps,
      stereo_matcher_params_.sgbm_block_size, stereo_matcher_params_.sgbm_p1,
      stereo_matcher_params_.sgbm_p2,
      stereo_matcher_params_.sgbm_disp_12_max_diff,
      stereo_matcher_params_.sgbm_prefilter_cap,
      stereo_matcher_params_.sgbm_uniqueness_ratio,
      stereo_matcher_params_.sgbm_speckle_window_size,
      stereo_matcher_params_.sgbm_speckle_range, sgbm_mode);
  assert(nullptr != stereo_matcher_);
  if (stereo_matcher_params_.filter_disp_map) {
    stereo_matcher_right_ = cv::ximgproc::createRightMatcher(stereo_matcher_);
    disparity_filter_ = cv::ximgproc::createDisparityWLSFilter(stereo_matcher_);
    assert(nullptr != stereo_matcher_right_ && nullptr != disparity_filter_);
    disparity_filter_->setLambda(stereo_matcher_params_.wls_lambda);
    disparity_filter_->setSigmaColor(stereo_matcher_params_.wls_sigma);
  }
}

void VirtualLidar2DNode::SetUpCameraInfo() {
  //* Load calib info
  std::string calib_info_path{
      this->get_parameter("calib_info_path").as_string()};
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "calib_info_path: " << calib_info_path);

  std::ifstream ifs{calib_info_path};
  if (!ifs.is_open()) {
    RCLCPP_FATAL(this->get_logger(), "Failed to load calib info from file %s",
                 calib_info_path.c_str());
    return;
  }

  sjson::Json json{ifs};
  if (!json.succeed()) {
    RCLCPP_FATAL(this->get_logger(), "Failed to parse JSON file %s",
                 calib_info_path.c_str());
    return;
  }

  sjson::JsonNode &root{json.getRoot()};
  camera_info_.calib_info.data_dir = root["data_dir"].as_string();
  camera_info_.calib_info.fx_1 = root["fx_1"].as_double();
  camera_info_.calib_info.fy_1 = root["fy_1"].as_double();
  camera_info_.calib_info.cx_1 = root["cx_1"].as_double();
  camera_info_.calib_info.cy_1 = root["cy_1"].as_double();
  camera_info_.calib_info.fx_2 = root["fx_2"].as_double();
  camera_info_.calib_info.fy_2 = root["fy_2"].as_double();
  camera_info_.calib_info.cx_2 = root["cx_2"].as_double();
  camera_info_.calib_info.cy_2 = root["cy_2"].as_double();
  auto dist_1_vec{root["dist_1"].as_vector()};
  camera_info_.calib_info.dist_1.resize(dist_1_vec.size());
  for (size_t i{0UL}; i < dist_1_vec.size(); ++i) {
    camera_info_.calib_info.dist_1.at(i) = dist_1_vec.at(i)->as_double();
  }
  auto dist_2_vec{root["dist_2"].as_vector()};
  camera_info_.calib_info.dist_2.resize(dist_2_vec.size());
  for (size_t i{0UL}; i < dist_2_vec.size(); ++i) {
    camera_info_.calib_info.dist_2.at(i) = dist_2_vec.at(i)->as_double();
  }

  auto R_vec{root["R"].as_vector()};
  camera_info_.calib_info.R.resize(R_vec.size());
  for (size_t i{0UL}; i < R_vec.size(); ++i) {
    camera_info_.calib_info.R.at(i) = R_vec.at(i)->as_double();
  }
  auto T_vec{root["T"].as_vector()};
  camera_info_.calib_info.T.resize(T_vec.size());
  for (size_t i{0UL}; i < T_vec.size(); ++i) {
    camera_info_.calib_info.T.at(i) = T_vec.at(i)->as_double();
  }

  camera_info_.calib_info.original_image_size.width =
      root["image_width"].as_int();
  camera_info_.calib_info.original_image_size.height =
      root["image_height"].as_int();

  if (camera_info_.calib_info.original_image_size.width <= 0 ||
      camera_info_.calib_info.original_image_size.height <= 0) {
    RCLCPP_FATAL_STREAM(this->get_logger(),
                        "Image size should not be empty! "
                            << "size: "
                            << camera_info_.calib_info.original_image_size);
    return;
  }

  int32_t const half_roi_height{
      static_cast<int32_t>(this->get_parameter("half_roi_height").as_int())};
  camera_info_.half_roi_height = half_roi_height;
  camera_info_.roi_size.width =
      camera_info_.calib_info.original_image_size.width;
  camera_info_.roi_size.height = 2 * half_roi_height + 1;
  camera_info_.roi_offset.x = 0;

  auto const &original_image_size{camera_info_.calib_info.original_image_size};
  int32_t const half_original_height{(original_image_size.height >> 1)};
  camera_info_.roi_offset.y = half_original_height - half_roi_height;
  if (0 > camera_info_.roi_offset.y) {
    camera_info_.half_roi_height =
        (original_image_size.height & 1)
            ? half_original_height
            : ((original_image_size.height - 1) >> 1);
    camera_info_.roi_offset.y = 0;
    camera_info_.roi_size.height = 2 * camera_info_.half_roi_height + 1;
    RCLCPP_WARN_STREAM(this->get_logger(), "ROI size to large! Clipped to: "
                                               << camera_info_.roi_size);
  } else {
    RCLCPP_INFO_STREAM(this->get_logger(),
                       "ROI size: " << camera_info_.roi_size);
  }

  //* Compute stereo rectification info (of ROI)
  cv::Mat const K1{(cv::Mat_<double>(3, 3) << camera_info_.calib_info.fx_1,
                    0.0f, camera_info_.calib_info.cx_1, 0.0f,
                    camera_info_.calib_info.fy_1, camera_info_.calib_info.cy_1,
                    0.0f, 0.0f, 1.0f)};
  cv::Mat const K2{(cv::Mat_<double>(3, 3) << camera_info_.calib_info.fx_2,
                    0.0f, camera_info_.calib_info.cx_2, 0.0f,
                    camera_info_.calib_info.fy_2, camera_info_.calib_info.cy_2,
                    0.0f, 0.0f, 1.0f)};
  cv::Mat const R{(cv::Mat_<double>(3, 3) << camera_info_.calib_info.R[0],
                   camera_info_.calib_info.R[1], camera_info_.calib_info.R[2],
                   camera_info_.calib_info.R[3], camera_info_.calib_info.R[4],
                   camera_info_.calib_info.R[5], camera_info_.calib_info.R[6],
                   camera_info_.calib_info.R[7], camera_info_.calib_info.R[8])};
  cv::Mat const T{(cv::Mat_<double>(3, 1) << camera_info_.calib_info.T[0],
                   camera_info_.calib_info.T[1], camera_info_.calib_info.T[2])};
  cv::stereoRectify(K1, camera_info_.calib_info.dist_1, K2,
                    camera_info_.calib_info.dist_2,
                    camera_info_.calib_info.original_image_size, R, T,
                    camera_info_.rect_info.R1, camera_info_.rect_info.R2,
                    camera_info_.rect_info.P1, camera_info_.rect_info.P2,
                    camera_info_.rect_info.Q, cv::CALIB_ZERO_DISPARITY, 0);
  camera_info_.rect_info.Q_roi = camera_info_.rect_info.Q.clone();
  camera_info_.rect_info.Q_roi.at<double>(1, 3) += camera_info_.roi_offset.y;

  cv::Mat original_map1_left{}, original_map2_left{};
  cv::Mat original_map1_right{}, original_map2_right{};
  cv::initUndistortRectifyMap(
      K1, camera_info_.calib_info.dist_1, camera_info_.rect_info.R1,
      camera_info_.rect_info.P1, camera_info_.calib_info.original_image_size,
      CV_32FC1, original_map1_left, original_map2_left);
  cv::initUndistortRectifyMap(
      K2, camera_info_.calib_info.dist_2, camera_info_.rect_info.R2,
      camera_info_.rect_info.P2, camera_info_.calib_info.original_image_size,
      CV_32FC1, original_map1_right, original_map2_right);

  cv::Rect const roi_region{camera_info_.roi_offset, camera_info_.roi_size};
  camera_info_.rect_info.map1_left = original_map1_left(roi_region).clone();
  camera_info_.rect_info.map2_left = original_map2_left(roi_region).clone();
  camera_info_.rect_info.map1_right = original_map1_right(roi_region).clone();
  camera_info_.rect_info.map2_right = original_map2_right(roi_region).clone();
  camera_info_.roi_region = roi_region;
}

void VirtualLidar2DNode::SetUpDepthFilter() {
  this->get_parameter("depth_filter_params.max_abs_depth_diff",
                      depth_filter_params_.max_abs_depth_diff);
  this->get_parameter("depth_filter_params.min_depth",
                      depth_filter_params_.min_depth);
  this->get_parameter("depth_filter_params.max_depth",
                      depth_filter_params_.max_depth);
  std::cout << depth_filter_params_.DebugStr() << std::endl;
}

void VirtualLidar2DNode::SetUpSubscribersAndPublishers() {
  this->get_parameter("topic_image_left", topic_image_left_);
  this->get_parameter("topic_image_right", topic_image_right_);
  sub_image_left_ =
      std::make_shared<message_filters::Subscriber<sensor_msgs::msg::Image>>(
          this, topic_image_left_);
  sub_image_right_ =
      std::make_shared<message_filters::Subscriber<sensor_msgs::msg::Image>>(
          this, topic_image_right_);
  sync_images_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
      SyncPolicy(10), *sub_image_left_, *sub_image_right_);
  sync_images_->registerCallback(std::bind(&VirtualLidar2DNode::callback_stereo,
                                           this, std::placeholders::_1,
                                           std::placeholders::_2));
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Subscribed to image topics: "
                         << "left [" << topic_image_left_ << "], "
                         << "right [" << topic_image_right_ << "]");

  pub_point_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud>(
      topic_point_cloud_, 10);
}

void VirtualLidar2DNode::ComputeDisparityMap(
    cv_bridge::CvImageConstPtr const &original_cv_ptr_left,
    cv_bridge::CvImageConstPtr const &original_cv_ptr_right) {
  cv::remap(original_cv_ptr_left->image, rect_roi_left_,
            camera_info_.rect_info.map1_left, camera_info_.rect_info.map2_left,
            cv::INTER_LINEAR);
  cv::remap(original_cv_ptr_right->image, rect_roi_right_,
            camera_info_.rect_info.map1_right,
            camera_info_.rect_info.map2_right, cv::INTER_LINEAR);

  ConvertColorToGrayscale(rect_roi_left_, rect_roi_left_,
                          original_cv_ptr_left->encoding);
  ConvertColorToGrayscale(rect_roi_right_, rect_roi_right_,
                          original_cv_ptr_right->encoding);

  assert(nullptr != stereo_matcher_);
  if (stereo_matcher_params_.filter_disp_map) {
    assert(nullptr != stereo_matcher_right_);
    assert(nullptr != disparity_filter_);

    stereo_matcher_->compute(rect_roi_left_, rect_roi_right_, disp_map_left_);
    stereo_matcher_right_->compute(rect_roi_right_, rect_roi_left_,
                                   disp_map_right_);
    disparity_filter_->filter(disp_map_left_, rect_roi_left_, disp_map_,
                              disp_map_right_);
  } else {
    stereo_matcher_->compute(rect_roi_left_, rect_roi_right_, disp_map_);
  }
  disp_map_.convertTo(disp_map_, CV_32F, 1.0 / 16.0);
}

void VirtualLidar2DNode::ComputeAndPublishPointCloud(
    rclcpp::Time const &stamp) {
  cv::reprojectImageTo3D(disp_map_, point_map_, camera_info_.rect_info.Q_roi);

  sensor_msgs::msg::PointCloud msg{};
  msg.header.stamp = stamp;
  msg.header.frame_id = "lidar";
  msg.points.reserve(camera_info_.roi_size.width);
  int32_t const v{camera_info_.half_roi_height};
  int32_t u{camera_info_.roi_offset.x};
  for (; u < camera_info_.roi_offset.x + camera_info_.roi_size.width; ++u) {
    cv::Point3f const pt{point_map_.at<cv::Point3f>(v, u)};
    // std::cout << pt.z << " ";
    if (pt.z < depth_filter_params_.min_depth ||
        pt.z > depth_filter_params_.max_depth) {
      continue;
    }

    if (!is_first_frame_) {
      cv::Point3f const prev_pt{prev_point_map_.at<cv::Point3f>(v, u)};
      if (std::abs(pt.z - prev_pt.z) >
          depth_filter_params_.max_abs_depth_diff) {
        continue;
      }
    }

    //* Transform to FLU frame
    geometry_msgs::msg::Point32 msg_pt{};
    msg_pt.x = static_cast<float>(pt.z);
    msg_pt.y = static_cast<float>(-pt.x);
    msg_pt.z = static_cast<float>(-pt.y);
    msg.points.emplace_back(msg_pt);
  }
  // std::cout << std::endl;

  // std::cout << "Got " << msg.points.size() << " points. " << std::endl;

  pub_point_cloud_->publish(msg);

  prev_point_map_ = point_map_.clone();
  is_first_frame_ = false;
}

} // namespace usb_cam

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(usb_cam::VirtualLidar2DNode)