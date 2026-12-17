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

#include "scan_slam/localizer/semantic_zone.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "scan_slam/common/logging.hpp"

namespace sloc
{

namespace
{

constexpr std::size_t kMaxJsonBytes = 4u * 1024u * 1024u;
constexpr int kMaxJsonDepth = 16;

struct JsonValue
{
  enum class Type : std::uint8_t
  {
    kNull = 0,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject,
  };

  Type type{Type::kNull};
  bool bval{false};
  double nval{0.0};
  std::string sval;
  std::vector<JsonValue> arr;
  std::map<std::string, JsonValue> obj;

  const JsonValue * find(const std::string & key) const
  {
    if (type != Type::kObject) {return nullptr;}
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
};

class MiniJsonParser {
public:
  explicit MiniJsonParser(const std::string & src)
  : s_(src) {}

  bool parse(JsonValue & out, std::string & err)
  {
    skip_ws();
    if (!parse_value(out, 0, err)) {
      return false;
    }
    skip_ws();
    if (pos_ != s_.size()) {
      err = "trailing characters after JSON root";
      return false;
    }
    return true;
  }

private:
  void skip_ws()
  {
    while (pos_ < s_.size() &&
      std::isspace(static_cast<unsigned char>(s_[pos_])) != 0)
    {
      ++pos_;
    }
  }

  bool consume(char c)
  {
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool parse_value(JsonValue & out, int depth, std::string & err)
  {
    if (depth > kMaxJsonDepth) {
      err = "JSON nesting exceeds maximum depth";
      return false;
    }
    skip_ws();
    if (pos_ >= s_.size()) {
      err = "unexpected end of JSON";
      return false;
    }
    const char c = s_[pos_];
    if (c == '{') {return parse_object(out, depth + 1, err);}
    if (c == '[') {return parse_array(out, depth + 1, err);}
    if (c == '"') {
      out.type = JsonValue::Type::kString;
      return parse_string(out.sval, err);
    }
    if (c == 't' && s_.compare(pos_, 4u, "true") == 0) {
      pos_ += 4u;
      out.type = JsonValue::Type::kBool;
      out.bval = true;
      return true;
    }
    if (c == 'f' && s_.compare(pos_, 5u, "false") == 0) {
      pos_ += 5u;
      out.type = JsonValue::Type::kBool;
      out.bval = false;
      return true;
    }
    if (c == 'n' && s_.compare(pos_, 4u, "null") == 0) {
      pos_ += 4u;
      out.type = JsonValue::Type::kNull;
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c)) != 0) {
      return parse_number(out, err);
    }
    err = "unexpected token in JSON";
    return false;
  }

  bool parse_string(std::string & out, std::string & err)
  {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      err = "expected '\"'";
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') {
        return true;
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          err = "unterminated escape sequence";
          return false;
        }
        const char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default:
            err = "unsupported JSON escape sequence";
            return false;
        }
      } else if (static_cast<unsigned char>(c) < 0x20u) {
        err = "unescaped control character in JSON string";
        return false;
      } else {
        out.push_back(c);
      }
    }
    err = "unterminated JSON string";
    return false;
  }

  bool parse_number(JsonValue & out, std::string & err)
  {
    const std::size_t start = pos_;
    if (s_[pos_] == '-') {++pos_;}
    const std::size_t digits_start = pos_;
    while (pos_ < s_.size() &&
      std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0)
    {
      ++pos_;
    }
    if (pos_ == digits_start) {
      err = "invalid JSON number";
      return false;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      const std::size_t frac_start = pos_;
      while (pos_ < s_.size() &&
        std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0)
      {
        ++pos_;
      }
      if (pos_ == frac_start) {
        err = "invalid JSON fractional number";
        return false;
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {++pos_;}
      const std::size_t exp_start = pos_;
      while (pos_ < s_.size() &&
        std::isdigit(static_cast<unsigned char>(s_[pos_])) != 0)
      {
        ++pos_;
      }
      if (pos_ == exp_start) {
        err = "invalid JSON exponent";
        return false;
      }
    }
    const std::string token = s_.substr(start, pos_ - start);
    char * endp = nullptr;
    const double v = std::strtod(token.c_str(), &endp);
    if (endp == nullptr || *endp != '\0' || !std::isfinite(v)) {
      err = "non-finite or malformed JSON number";
      return false;
    }
    out.type = JsonValue::Type::kNumber;
    out.nval = v;
    return true;
  }

  bool parse_array(JsonValue & out, int depth, std::string & err)
  {
    ++pos_;  // '['
    out.type = JsonValue::Type::kArray;
    out.arr.clear();
    if (consume(']')) {return true;}
    while (true) {
      JsonValue elem;
      if (!parse_value(elem, depth, err)) {return false;}
      out.arr.push_back(std::move(elem));
      if (consume(']')) {return true;}
      if (!consume(',')) {
        err = "expected ',' or ']' in JSON array";
        return false;
      }
    }
  }

  bool parse_object(JsonValue & out, int depth, std::string & err)
  {
    ++pos_;  // '{'
    out.type = JsonValue::Type::kObject;
    out.obj.clear();
    if (consume('}')) {return true;}
    while (true) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) {return false;}
      if (!consume(':')) {
        err = "expected ':' after JSON object key";
        return false;
      }
      JsonValue val;
      if (!parse_value(val, depth, err)) {return false;}
      out.obj[std::move(key)] = std::move(val);
      if (consume('}')) {return true;}
      if (!consume(',')) {
        err = "expected ',' or '}' in JSON object";
        return false;
      }
    }
  }

  const std::string & s_;
  std::size_t pos_{0u};
};

double point_to_segment_dist_sq(const Vec2 & p, const Vec2 & a, const Vec2 & b)
{
  const Vec2 ab = b - a;
  const double len2 = ab.squaredNorm();
  if (len2 <= 1e-18) {
    return (p - a).squaredNorm();
  }
  const double t = std::clamp((p - a).dot(ab) / len2, 0.0, 1.0);
  const Vec2 proj = a + t * ab;
  return (p - proj).squaredNorm();
}

void parse_policy_override(const JsonValue & obj, ZonePolicyOverride & out)
{
  if (obj.type != JsonValue::Type::kObject) {return;}
  for (const auto & kv : obj.obj) {
    const std::string & k = kv.first;
    const JsonValue & v = kv.second;
    const bool is_num = (v.type == JsonValue::Type::kNumber);
    const bool is_unit = is_num && v.nval >= 0.0 && v.nval <= 1.0;
    if (k == "min_score" && is_unit) {
      out.min_score = v.nval;
    } else if (k == "min_inlier_ratio" && is_unit) {
      out.min_inlier_ratio = v.nval;
    } else if (k == "mahal_gate" && is_num && v.nval > 0.0) {
      out.mahal_gate = v.nval;
    } else if (k == "max_cov_eig" && is_num && v.nval > 0.0) {
      out.max_cov_eig = v.nval;
    } else if (k == "global_jump_score_margin" && is_unit) {
      out.global_jump_score_margin = v.nval;
    } else if (k == "hyp_ambiguous_confirm_frames" && is_num && v.nval >= 1.0 && v.nval <= 100.0) {
      out.hyp_ambiguous_confirm_frames = static_cast<int>(std::llround(v.nval));
    } else if (k == "odom_trans_var_per_m" && is_num && v.nval >= 0.0) {
      out.odom_trans_var_per_m = v.nval;
    } else if (k == "odom_rot_var_per_rad" && is_num && v.nval >= 0.0) {
      out.odom_rot_var_per_rad = v.nval;
    } else if (k == "scan_range_max" && is_num && v.nval >= 0.0) {
      out.scan_range_max = v.nval;
    } else if (k == "scan_outlier_radius" && is_num && v.nval >= 0.0) {
      out.scan_outlier_radius = v.nval;
    } else if (k == "scan_jump_edge_m" && is_num && v.nval >= 0.0) {
      out.scan_jump_edge_m = v.nval;
    } else if (k == "scan_max_grazing_deg" && is_num && v.nval >= 0.0 && v.nval <= 89.5) {
      out.scan_max_grazing_deg = v.nval;
    } else if (k == "scan_stack_frames" && is_num && v.nval >= 1.0 && v.nval <= 8.0) {
      out.scan_stack_frames = static_cast<int>(std::llround(v.nval));
    } else if (k == "disable_wall_phys" && v.type == JsonValue::Type::kBool) {
      out.disable_wall_phys = v.bval;
    } else {
      log_message(
        LogLevel::kWarn, "semantic_zone",
        "ignoring unknown or invalid override key: " + k);
    }
  }
}

}  // namespace

void ZonePolicyOverride::merge_from(const ZonePolicyOverride & other)
{
  if (other.min_score.has_value()) {min_score = other.min_score;}
  if (other.min_inlier_ratio.has_value()) {min_inlier_ratio = other.min_inlier_ratio;}
  if (other.mahal_gate.has_value()) {mahal_gate = other.mahal_gate;}
  if (other.max_cov_eig.has_value()) {max_cov_eig = other.max_cov_eig;}
  if (other.global_jump_score_margin.has_value()) {
    global_jump_score_margin = other.global_jump_score_margin;
  }
  if (other.hyp_ambiguous_confirm_frames.has_value()) {
    hyp_ambiguous_confirm_frames = other.hyp_ambiguous_confirm_frames;
  }
  if (other.odom_trans_var_per_m.has_value()) {odom_trans_var_per_m = other.odom_trans_var_per_m;}
  if (other.odom_rot_var_per_rad.has_value()) {odom_rot_var_per_rad = other.odom_rot_var_per_rad;}
  if (other.scan_range_max.has_value()) {scan_range_max = other.scan_range_max;}
  if (other.scan_outlier_radius.has_value()) {scan_outlier_radius = other.scan_outlier_radius;}
  if (other.scan_jump_edge_m.has_value()) {scan_jump_edge_m = other.scan_jump_edge_m;}
  if (other.scan_max_grazing_deg.has_value()) {
    scan_max_grazing_deg = other.scan_max_grazing_deg;
  }
  if (other.scan_stack_frames.has_value()) {scan_stack_frames = other.scan_stack_frames;}
  if (other.disable_wall_phys.has_value()) {disable_wall_phys = other.disable_wall_phys;}
}

bool point_in_polygon(const Vec2 & p, const std::vector<Vec2> & poly)
{
  const std::size_t n = poly.size();
  if (n < 3u || !std::isfinite(p.x()) || !std::isfinite(p.y())) {
    return false;
  }
  bool inside = false;
  for (std::size_t i = 0u, j = n - 1u; i < n; j = i++) {
    const double xi = poly[i].x();
    const double yi = poly[i].y();
    const double xj = poly[j].x();
    const double yj = poly[j].y();
    const bool intersect = ((yi > p.y()) != (yj > p.y())) &&
      (p.x() < (xj - xi) * (p.y() - yi) / (yj - yi) + xi);
    if (intersect) {
      inside = !inside;
    }
  }
  return inside;
}

double point_to_polygon_edge_dist(const Vec2 & p, const std::vector<Vec2> & poly)
{
  const std::size_t n = poly.size();
  if (n < 2u || !std::isfinite(p.x()) || !std::isfinite(p.y())) {
    return std::numeric_limits<double>::infinity();
  }
  double best_sq = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0u, j = n - 1u; i < n; j = i++) {
    const double d2 = point_to_segment_dist_sq(p, poly[j], poly[i]);
    if (d2 < best_sq) {
      best_sq = d2;
    }
  }
  return std::sqrt(best_sq);
}

ZonePolicyOverride SemanticZoneMap::builtin_profile(const std::string & name)
{
  ZonePolicyOverride p;
  if (name == "corridor") {
    p.global_jump_score_margin = 0.25;
    p.hyp_ambiguous_confirm_frames = 8;
  } else if (name == "precision_dock") {
    p.scan_range_max = 6.0;
    p.max_cov_eig = 0.25;
    p.global_jump_score_margin = 0.30;
  } else if (name == "high_dynamic") {
    p.min_inlier_ratio = 0.30;
    p.min_score = 0.28;
    p.scan_outlier_radius = 0.30;
  } else if (name == "glass") {
    p.disable_wall_phys = true;
    p.min_inlier_ratio = 0.30;
  }
  return p;
}

void SemanticZoneMap::clear()
{
  map_hash_.clear();
  map_meta_ = ZoneMapMeta{};
  zones_.clear();
  has_scan_mask_ = false;
}

void SemanticZoneMap::set_metadata(std::string hash, ZoneMapMeta meta)
{
  map_hash_ = std::move(hash);
  map_meta_ = meta;
}

bool SemanticZoneMap::add_zone(SemanticZone z)
{
  if (zones_.size() >= kMaxSemanticZones) {
    log_message(LogLevel::kWarn, "semantic_zone", "zone limit (256) reached; dropping extra zone");
    return false;
  }
  if (z.polygon.size() < 3u) {
    log_message(LogLevel::kWarn, "semantic_zone", "dropping polygon with < 3 vertices: " + z.id);
    return false;
  }
  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
  for (const auto & v : z.polygon) {
    if (!std::isfinite(v.x()) || !std::isfinite(v.y())) {
      log_message(
        LogLevel::kWarn, "semantic_zone",
        "dropping polygon with non-finite vertex: " + z.id);
      return false;
    }
    min_x = std::min(min_x, v.x());
    max_x = std::max(max_x, v.x());
    min_y = std::min(min_y, v.y());
    max_y = std::max(max_y, v.y());
  }
  if (!std::isfinite(z.hysteresis_m) || z.hysteresis_m < 0.0) {
    z.hysteresis_m = 0.15;
  }
  z.min_x = min_x;
  z.max_x = max_x;
  z.min_y = min_y;
  z.max_y = max_y;
  zones_.push_back(std::move(z));
  return true;
}

void SemanticZoneMap::finalize()
{
  // 低优先级在前、高优先级在后，便于叠加时高优先级覆盖低优先级
  std::stable_sort(
    zones_.begin(), zones_.end(),
    [](const SemanticZone & a, const SemanticZone & b) {
      return a.priority < b.priority;
    });
  has_scan_mask_ = false;
  for (const auto & z : zones_) {
    if (z.scope == ZoneScope::kScanMask) {
      has_scan_mask_ = true;
      break;
    }
  }
}

ZoneHashMatch SemanticZoneMap::validate_against(
  const MapField & field, bool strict_hash) const
{
  if (map_meta_.valid) {
    const auto & g = field.grid();
    const bool meta_ok =
      g.width == map_meta_.width &&
      g.height == map_meta_.height &&
      std::abs(g.resolution - map_meta_.resolution) <= 1e-6 &&
      std::abs(g.origin_x - map_meta_.origin_x) <= 1e-4 &&
      std::abs(g.origin_y - map_meta_.origin_y) <= 1e-4;
    if (!meta_ok) {
      return ZoneHashMatch::kMismatch;
    }
  }
  if (!map_hash_.empty()) {
    if (map_hash_ == field.map_hash()) {
      return ZoneHashMatch::kExactHash;
    }
    if (strict_hash || !map_meta_.valid) {
      return ZoneHashMatch::kMismatch;
    }
    return ZoneHashMatch::kMetaOnly;
  }
  return map_meta_.valid ? ZoneHashMatch::kMetaOnly : ZoneHashMatch::kUnchecked;
}

ZoneMask SemanticZoneMap::evaluate_robot_zones(
  const Pose2 & pose, const ZoneMask & prev_mask) const
{
  ZoneMask out;
  if (zones_.empty() || !std::isfinite(pose.x) || !std::isfinite(pose.y)) {
    return out;
  }
  const Vec2 pt(pose.x, pose.y);
  for (std::size_t i = 0u; i < zones_.size(); ++i) {
    const auto & z = zones_[i];
    if (z.scope != ZoneScope::kRobotPose) {continue;}
    const bool was_in = prev_mask.test(i);
    const double pad = was_in ? z.hysteresis_m : 0.0;
    if (pt.x() < z.min_x - pad || pt.x() > z.max_x + pad ||
      pt.y() < z.min_y - pad || pt.y() > z.max_y + pad)
    {
      continue;
    }
    if (point_in_polygon(pt, z.polygon)) {
      out.set(i);
    } else if (was_in && z.hysteresis_m > 0.0) {
      if (point_to_polygon_edge_dist(pt, z.polygon) <= z.hysteresis_m) {
        out.set(i);
      }
    }
  }
  return out;
}

void SemanticZoneMap::apply_policy(
  const ZoneMask & mask,
  LocState state,
  bool manual_global,
  double pos_sigma_m,
  CoreConfig & core_cfg,
  ScanFilterConfig & filter_cfg) const
{
  if (!mask.any()) {return;}
  if (state == LocState::UNINIT || state == LocState::LOST) {return;}
  if (!std::isfinite(pos_sigma_m) || pos_sigma_m > 1.0) {return;}
  if (state == LocState::GLOBAL && manual_global) {return;}

  ZonePolicyOverride merged;
  for (std::size_t i = 0u; i < zones_.size(); ++i) {
    if (!mask.test(i)) {continue;}
    merged.merge_from(zones_[i].policy);
  }

  // 自动触发的 GLOBAL 仅保留防对称误跳字段，不修改其他门控阈值
  if (state == LocState::GLOBAL) {
    if (merged.global_jump_score_margin.has_value()) {
      core_cfg.global_jump_score_margin = *merged.global_jump_score_margin;
    }
    if (merged.hyp_ambiguous_confirm_frames.has_value()) {
      core_cfg.hyp_ambiguous_confirm_frames = *merged.hyp_ambiguous_confirm_frames;
    }
    return;
  }

  // TRACKING / DEGRADED：全量叠加白名单字段
  if (merged.min_score.has_value()) {core_cfg.min_score = *merged.min_score;}
  if (merged.min_inlier_ratio.has_value()) {core_cfg.min_inlier_ratio = *merged.min_inlier_ratio;}
  if (merged.mahal_gate.has_value()) {core_cfg.mahal_gate = *merged.mahal_gate;}
  if (merged.max_cov_eig.has_value()) {core_cfg.max_cov_eig = *merged.max_cov_eig;}
  if (merged.global_jump_score_margin.has_value()) {
    core_cfg.global_jump_score_margin = *merged.global_jump_score_margin;
  }
  if (merged.hyp_ambiguous_confirm_frames.has_value()) {
    core_cfg.hyp_ambiguous_confirm_frames = *merged.hyp_ambiguous_confirm_frames;
  }
  if (merged.odom_trans_var_per_m.has_value()) {
    core_cfg.odom_trans_var_per_m = *merged.odom_trans_var_per_m;
  }
  if (merged.odom_rot_var_per_rad.has_value()) {
    core_cfg.odom_rot_var_per_rad = *merged.odom_rot_var_per_rad;
  }
  if (merged.disable_wall_phys.has_value() && *merged.disable_wall_phys) {
    core_cfg.min_wall_visibility = 0.0;
  }
  if (merged.scan_range_max.has_value()) {
    filter_cfg.range_max = *merged.scan_range_max;
  }
  if (merged.scan_outlier_radius.has_value()) {
    filter_cfg.outlier_radius = *merged.scan_outlier_radius;
  }
  if (merged.scan_jump_edge_m.has_value()) {
    filter_cfg.jump_edge_thresh_m = *merged.scan_jump_edge_m;
  }
  if (merged.scan_max_grazing_deg.has_value()) {
    filter_cfg.max_grazing_angle_deg = *merged.scan_max_grazing_deg;
  }
}

Scan SemanticZoneMap::apply_scan_mask(
  const Scan & in,
  const Pose2 & pose_pred,
  LocState state,
  double pos_sigma_m,
  std::size_t min_surviving_points,
  double min_surviving_ratio) const
{
  if (!has_scan_mask_ || in.points.empty()) {return in;}
  if (state != LocState::TRACKING) {return in;}
  if (!std::isfinite(pos_sigma_m) || pos_sigma_m >= 0.25) {return in;}
  if (!std::isfinite(pose_pred.x) || !std::isfinite(pose_pred.y) ||
    !std::isfinite(pose_pred.theta))
  {
    return in;
  }

  const double c = std::cos(pose_pred.theta);
  const double s = std::sin(pose_pred.theta);

  const bool has_origins = (in.origins.size() == in.points.size());
  Scan out;
  out.points.reserve(in.points.size());
  if (has_origins) {out.origins.reserve(in.origins.size());}
  for (std::size_t i = 0; i < in.points.size(); ++i) {
    const auto & pt = in.points[i];
    if (!std::isfinite(pt.x()) || !std::isfinite(pt.y())) {continue;}
    const Vec2 pw(
      pose_pred.x + c * pt.x() - s * pt.y(),
      pose_pred.y + s * pt.x() + c * pt.y());
    bool masked = false;
    for (const auto & z : zones_) {
      if (z.scope != ZoneScope::kScanMask) {continue;}
      if (pw.x() < z.min_x || pw.x() > z.max_x ||
        pw.y() < z.min_y || pw.y() > z.max_y)
      {
        continue;
      }
      if (point_in_polygon(pw, z.polygon)) {
        masked = true;
        break;
      }
    }
    if (!masked) {
      out.points.push_back(pt);
      if (has_origins) {out.origins.push_back(in.origins[i]);}
      if (in.hasIntensities()) {out.intensities.push_back(in.intensities[i]);}
      if (in.sensor_ids.size() == in.points.size()) {
        out.sensor_ids.push_back(in.sensor_ids[i]);
      }
    }
  }

  // 保底点数/比例下限：绝不因过度遮罩饿死匹配器
  const std::size_t ratio_floor = static_cast<std::size_t>(
    std::ceil(std::max(0.0, min_surviving_ratio) * static_cast<double>(in.points.size())));
  const std::size_t floor_pts = std::min(
    in.points.size(), std::max(min_surviving_points, ratio_floor));
  if (out.points.size() < floor_pts) {
    return in;
  }
  return out;
}

std::string SemanticZoneMap::format_active_names(const ZoneMask & mask) const
{
  if (!mask.any()) {return "";}
  std::string out;
  for (std::size_t i = 0u; i < zones_.size(); ++i) {
    if (!mask.test(i)) {continue;}
    if (!out.empty()) {out.push_back(',');}
    out += !zones_[i].name.empty() ? zones_[i].name : zones_[i].id;
  }
  return out;
}

bool load_semantic_zones_json(
  const std::string & json_text,
  SemanticZoneMap & out,
  std::string * err_out)
{
  out.clear();
  if (json_text.size() > kMaxJsonBytes) {
    const std::string msg = "semantic zones JSON exceeds 4 MiB limit";
    if (err_out != nullptr) {*err_out = msg;}
    log_message(LogLevel::kWarn, "semantic_zone", msg);
    return false;
  }

  JsonValue root;
  std::string err;
  MiniJsonParser parser(json_text);
  if (!parser.parse(root, err) || root.type != JsonValue::Type::kObject) {
    if (err.empty()) {err = "semantic zones root must be a JSON object";}
    if (err_out != nullptr) {*err_out = err;}
    log_message(LogLevel::kWarn, "semantic_zone", err);
    return false;
  }

  if (const auto * sv = root.find("schema_version"); sv != nullptr) {
    if (sv->type != JsonValue::Type::kNumber || sv->nval < 1.0) {
      const std::string msg = "invalid schema_version in semantic zones JSON";
      if (err_out != nullptr) {*err_out = msg;}
      return false;
    }
  }

  std::string map_hash;
  if (const auto * mh = root.find("map_hash");
    mh != nullptr && mh->type == JsonValue::Type::kString)
  {
    map_hash = mh->sval;
  }

  ZoneMapMeta meta;
  if (const auto * mm = root.find("map_meta");
    mm != nullptr && mm->type == JsonValue::Type::kObject)
  {
    const auto * w = mm->find("width");
    const auto * h = mm->find("height");
    const auto * r = mm->find("resolution");
    const auto * ox = mm->find("origin_x");
    const auto * oy = mm->find("origin_y");
    if (w != nullptr && h != nullptr && r != nullptr && ox != nullptr && oy != nullptr &&
      w->type == JsonValue::Type::kNumber && h->type == JsonValue::Type::kNumber &&
      r->type == JsonValue::Type::kNumber && ox->type == JsonValue::Type::kNumber &&
      oy->type == JsonValue::Type::kNumber &&
      w->nval > 0.0 && h->nval > 0.0 && r->nval > 0.0)
    {
      meta.valid = true;
      meta.width = static_cast<int>(std::llround(w->nval));
      meta.height = static_cast<int>(std::llround(h->nval));
      meta.resolution = r->nval;
      meta.origin_x = ox->nval;
      meta.origin_y = oy->nval;
    }
  }
  out.set_metadata(std::move(map_hash), meta);

  // 加载用户自定义策略模板（可覆盖内置默认模板）
  std::map<std::string, ZonePolicyOverride> custom_profiles;
  if (const auto * profs = root.find("profiles");
    profs != nullptr && profs->type == JsonValue::Type::kObject)
  {
    for (const auto & kv : profs->obj) {
      ZonePolicyOverride p = SemanticZoneMap::builtin_profile(kv.first);
      parse_policy_override(kv.second, p);
      custom_profiles[kv.first] = p;
    }
  }

  const auto * zarr = root.find("zones");
  if (zarr != nullptr) {
    if (zarr->type != JsonValue::Type::kArray) {
      const std::string msg = "'zones' must be a JSON array";
      if (err_out != nullptr) {*err_out = msg;}
      return false;
    }
    std::size_t idx = 0u;
    for (const auto & zv : zarr->arr) {
      ++idx;
      if (zv.type != JsonValue::Type::kObject) {continue;}
      SemanticZone z;
      if (const auto * v = zv.find("id"); v != nullptr && v->type == JsonValue::Type::kString) {
        z.id = v->sval;
      } else {
        z.id = "zone_" + std::to_string(idx);
      }
      if (const auto * v = zv.find("name"); v != nullptr && v->type == JsonValue::Type::kString) {
        z.name = v->sval;
      } else {
        z.name = z.id;
      }
      const auto * prof_v = zv.find("profile");
      const auto * type_v = zv.find("type");
      if (prof_v != nullptr && prof_v->type == JsonValue::Type::kString) {
        z.profile = prof_v->sval;
      } else if (type_v != nullptr && type_v->type == JsonValue::Type::kString) {
        z.profile = type_v->sval;
      }
      if (const auto * v = zv.find("scope");
        v != nullptr && v->type == JsonValue::Type::kString)
      {
        if (v->sval == "scan_mask") {
          z.scope = ZoneScope::kScanMask;
        } else if (v->sval != "robot_pose") {
          log_message(LogLevel::kWarn, "semantic_zone", "unknown zone scope: " + v->sval);
        }
      }
      if (const auto * v = zv.find("priority");
        v != nullptr && v->type == JsonValue::Type::kNumber)
      {
        z.priority = static_cast<int>(std::llround(v->nval));
      }
      if (const auto * v = zv.find("hysteresis_m");
        v != nullptr && v->type == JsonValue::Type::kNumber && v->nval >= 0.0)
      {
        z.hysteresis_m = v->nval;
      }

      if (const auto * poly = zv.find("polygon");
        poly != nullptr && poly->type == JsonValue::Type::kArray)
      {
        z.polygon.reserve(poly->arr.size());
        for (const auto & pt : poly->arr) {
          if (pt.type == JsonValue::Type::kArray && pt.arr.size() >= 2u &&
            pt.arr[0].type == JsonValue::Type::kNumber &&
            pt.arr[1].type == JsonValue::Type::kNumber)
          {
            z.polygon.emplace_back(pt.arr[0].nval, pt.arr[1].nval);
          }
        }
      }

      // 策略合成：内置/自定义模板 + 本区域局部 overrides
      if (!z.profile.empty()) {
        const auto it = custom_profiles.find(z.profile);
        if (it != custom_profiles.end()) {
          z.policy = it->second;
        } else {
          z.policy = SemanticZoneMap::builtin_profile(z.profile);
        }
      }
      if (const auto * ov = zv.find("overrides"); ov != nullptr) {
        parse_policy_override(*ov, z.policy);
      }

      out.add_zone(std::move(z));
    }
  }

  out.finalize();
  return true;
}

bool load_semantic_zones_file(
  const std::string & path,
  SemanticZoneMap & out,
  std::string * err_out)
{
  out.clear();
  if (path.empty()) {
    if (err_out != nullptr) {*err_out = "empty semantic zones path";}
    return false;
  }
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    if (err_out != nullptr) {*err_out = "failed to open semantic zones file: " + path;}
    return false;
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 0 || static_cast<std::size_t>(sz) > kMaxJsonBytes) {
    if (err_out != nullptr) {*err_out = "semantic zones file size invalid or exceeds 4 MiB";}
    return false;
  }
  ifs.seekg(0);
  std::string text(static_cast<std::size_t>(sz), '\0');
  if (sz > 0 && !ifs.read(text.data(), sz)) {
    if (err_out != nullptr) {*err_out = "failed to read semantic zones file: " + path;}
    return false;
  }
  return load_semantic_zones_json(text, out, err_out);
}

}  // namespace sloc
