// Copyright 2026 ruijianding
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "scan_slam/localizer/pose_persistence.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "scan_slam/common/logging.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc
{

namespace
{

bool extract_json_string(
  const std::string & text, const std::string & key, std::string & out)
{
  const std::string pat = "\"" + key + "\"";
  const auto kpos = text.find(pat);
  if (kpos == std::string::npos) {return false;}
  const auto colon = text.find(':', kpos + pat.size());
  if (colon == std::string::npos) {return false;}
  const auto q1 = text.find('"', colon + 1);
  if (q1 == std::string::npos) {return false;}
  const auto q2 = text.find('"', q1 + 1);
  if (q2 == std::string::npos) {return false;}
  out = text.substr(q1 + 1, q2 - q1 - 1);
  return true;
}

bool extract_json_double(
  const std::string & text, const std::string & key, double & out)
{
  const std::string pat = "\"" + key + "\"";
  const auto kpos = text.find(pat);
  if (kpos == std::string::npos) {return false;}
  const auto colon = text.find(':', kpos + pat.size());
  if (colon == std::string::npos) {return false;}
  std::size_t start = colon + 1;
  while (start < text.size() &&
    (text[start] == ' ' || text[start] == '\t' || text[start] == '\n' || text[start] == '\r'))
  {
    ++start;
  }
  if (start >= text.size()) {return false;}
  try {
    std::size_t consumed = 0;
    const double val = std::stod(text.substr(start), &consumed);
    if (consumed == 0 || !std::isfinite(val)) {return false;}
    out = val;
    return true;
  } catch (...) {
    return false;
  }
}

bool write_text_durable(const std::filesystem::path & tmp, const std::string & content)
{
#if defined(__unix__) || defined(__APPLE__)
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {return false;}
  const char * ptr = content.data();
  std::size_t remaining = content.size();
  while (remaining > 0) {
    const ssize_t written = ::write(fd, ptr, remaining);
    if (written < 0) {
      if (errno == EINTR) {continue;}
      ::close(fd);
      return false;
    }
    ptr += written;
    remaining -= static_cast<std::size_t>(written);
  }
  const int sync_rc = ::fsync(fd);
  const int close_rc = ::close(fd);
  return sync_rc == 0 && close_rc == 0;
#else
  std::ofstream ofs(tmp, std::ios::trunc);
  if (!ofs.is_open()) {return false;}
  ofs << content;
  ofs.flush();
  return ofs.good();
#endif
}

void fsync_directory_best_effort(const std::filesystem::path & dir)
{
#if defined(__unix__) || defined(__APPLE__)
  const std::filesystem::path target = dir.empty() ? std::filesystem::path(".") : dir;
  const int dfd = ::open(target.c_str(), O_RDONLY | O_DIRECTORY);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    (void)::close(dfd);
  }
#else
  (void)dir;
#endif
}

}  // namespace

bool save_persisted_pose(
  const std::string & path,
  const std::string & map_hash,
  const Pose2 & pose,
  double stamp_s)
{
  if (path.empty() || map_hash.empty() ||
    !std::isfinite(pose.x) || !std::isfinite(pose.y) ||
    !std::isfinite(pose.theta) || !std::isfinite(stamp_s))
  {
    return false;
  }
  namespace fs = std::filesystem;
  const fs::path dst(path);
  const fs::path parent = dst.parent_path();
  std::error_code ec;
  if (!parent.empty()) {
    fs::create_directories(parent, ec);
    if (ec) {
      log_message(
        LogLevel::kWarn, "PosePersistence",
        "failed to create directory for: " + path);
      return false;
    }
  }

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6);
  oss << "{\n"
      << "  \"version\": \"" << version_string() << "\",\n"
      << "  \"map_hash\": \"" << map_hash << "\",\n"
      << "  \"stamp_s\": " << stamp_s << ",\n"
      << "  \"x\": " << pose.x << ",\n"
      << "  \"y\": " << pose.y << ",\n"
      << "  \"theta\": " << wrap_angle(pose.theta) << "\n"
      << "}\n";

  const fs::path tmp = dst.string() + ".tmp";
  if (!write_text_durable(tmp, oss.str())) {
    fs::remove(tmp, ec);
    log_message(
      LogLevel::kWarn, "PosePersistence",
      "failed to durably write temporary pose file: " + tmp.string());
    return false;
  }
  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(tmp, ec);
    log_message(
      LogLevel::kWarn, "PosePersistence",
      "failed to atomically rename pose file: " + path);
    return false;
  }
  fsync_directory_best_effort(parent);
  return true;
}

bool load_persisted_pose(
  const std::string & path,
  const std::string & expected_map_hash,
  PersistedPose & out)
{
  out = PersistedPose{};
  if (path.empty()) {return false;}
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) {return false;}
  const auto fsize = std::filesystem::file_size(path, ec);
  constexpr std::uintmax_t kMaxPersistedPoseBytes = 65536u;
  if (ec || fsize == 0u || fsize > kMaxPersistedPoseBytes) {return false;}
  std::ifstream ifs(path);
  if (!ifs.is_open()) {return false;}
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string text = oss.str();
  if (text.empty()) {return false;}

  std::string mhash;
  double x = 0.0;
  double y = 0.0;
  double theta = 0.0;
  double stamp_s = 0.0;
  if (!extract_json_string(text, "map_hash", mhash) || mhash.empty() ||
    !extract_json_double(text, "x", x) ||
    !extract_json_double(text, "y", y) ||
    !extract_json_double(text, "theta", theta) ||
    !extract_json_double(text, "stamp_s", stamp_s))
  {
    log_message(
      LogLevel::kWarn, "PosePersistence",
      "corrupt persisted pose file: " + path);
    return false;
  }
  if (!expected_map_hash.empty() && mhash != expected_map_hash) {
    log_message(
      LogLevel::kInfo, "PosePersistence",
      "persisted pose map_hash mismatch (" + mhash + " != " + expected_map_hash + ")");
    return false;
  }
  out.map_hash = std::move(mhash);
  out.pose = Pose2(x, y, wrap_angle(theta));
  out.stamp_s = stamp_s;
  return true;
}

}  // namespace sloc
