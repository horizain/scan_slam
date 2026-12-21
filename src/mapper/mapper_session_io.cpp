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

#include "scan_slam/mapper/mapper_core.hpp"

#ifdef __unix__
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "scan_slam/common/ssmap_checksum.hpp"
#include "scan_slam/common/ssmap_rle.hpp"
#include "scan_slam/map/ssmap_session_commit.hpp"
#include "scan_slam/version_info.hpp"

namespace sloc {

namespace {

constexpr char kSsmapMagic[8] = {'S', 'S', 'M', 'A', 'P', '0', '0', '1'};

template <typename T>
bool write_pod(std::ostream& os, const T& v, std::uint32_t& crc) {
  crc = ssmap_fnv1a(crc, &v, sizeof(T));
  return static_cast<bool>(os.write(reinterpret_cast<const char*>(&v), sizeof(T)));
}

template <typename T>
bool read_pod(std::istream& is, T& v, std::uint32_t& crc) {
  if (!is.read(reinterpret_cast<char*>(&v), sizeof(T))) {
    return false;
  }
  crc = ssmap_fnv1a(crc, &v, sizeof(T));
  return true;
}

bool write_session_durable_atomic(const std::string& path, const std::string& payload,
                                  std::string& err) {
  namespace fs = std::filesystem;
  const fs::path dst(path);
  const fs::path tmp = dst.string() + ".tmp";
  std::error_code ec;
#ifdef __unix__
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    err = "MapperCore::saveSession: cannot open temp file for writing";
    return false;
  }
  const char* ptr = payload.data();
  std::size_t remaining = payload.size();
  while (remaining > 0u) {
    const ssize_t n = ::write(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      fs::remove(tmp, ec);
      err = "MapperCore::saveSession: write failed";
      return false;
    }
    ptr += n;
    remaining -= static_cast<std::size_t>(n);
  }
  const int sync_rc = ::fsync(fd);
  const int close_rc = ::close(fd);
  if (sync_rc != 0 || close_rc != 0) {
    fs::remove(tmp, ec);
    err = "MapperCore::saveSession: fsync/close failed";
    return false;
  }
#else
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      err = "MapperCore::saveSession: cannot open temp file for writing";
      return false;
    }
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      fs::remove(tmp, ec);
      err = "MapperCore::saveSession: write failed";
      return false;
    }
  }
#endif
  if (fs::exists(dst, ec) && !ec && fs::is_regular_file(dst, ec) && !ec) {
    std::ifstream previous(dst, std::ios::binary);
    // 从 .bak 恢复后的首次保存不能让损坏的主文件覆盖唯一可用的备份。
    if (check_ssmap_checksum(previous)) {
      const fs::path bak = dst.string() + ".bak";
      const fs::path staging = dst.string() + ".bak.tmp";
      fs::remove(staging, ec);
      if (!ec) {
        fs::create_hard_link(dst, staging, ec);
        if (ec) {
          fs::copy_file(dst, staging, ec);
        }
      }
      if (!ec) {
        fs::rename(staging, bak, ec);
      }
      if (ec) {
        fs::remove(staging, ec);
        fs::remove(tmp, ec);
        err = "MapperCore::saveSession: backup rotation failed";
        return false;
      }
    }
  }
  ec.clear();
  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(tmp, ec);
    err = "MapperCore::saveSession: atomic rename failed";
    return false;
  }
#ifdef __unix__
  const fs::path parent = dst.parent_path();
  const fs::path dir = parent.empty() ? fs::path(".") : parent;
  const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    ::close(dfd);
  }
#endif
  return true;
}

}  // namespace

bool MapperCore::saveSession(const std::string& ssmap_path, std::string& err) {
  if (ssmap_path.empty()) {
    err = "MapperCore::saveSession: empty path";
    return false;
  }
  optimizeGraph();

  std::vector<const SubmapRecord*> all_sms;
  all_sms.reserve(finished_submaps_.size() + active_submaps_.size());
  for (const auto& sm : finished_submaps_) {
    if (sm.grid && !sm.grid->empty()) {
      all_sms.push_back(&sm);
    }
  }
  flushSecondarySubmapWriter();
  for (const auto& sm : active_submaps_) {
    if (sm.grid && !sm.grid->empty()) {
      all_sms.push_back(&sm);
    }
  }
  if (graph_.numNodes() == 0u || all_sms.empty()) {
    err = "MapperCore::saveSession: empty graph or submaps";
    return false;
  }

  std::ostringstream ofs(std::ios::binary);

  std::uint32_t crc = 2166136261u;
  ofs.write(kSsmapMagic, sizeof(kSsmapMagic));
  crc = ssmap_fnv1a(crc, kSsmapMagic, sizeof(kSsmapMagic));

  const std::uint32_t ver = detail::kSsmapVersion;
  const double res = cfg_.submap.resolution;
  const std::int32_t next_sm_id = next_submap_id_;
  const std::uint32_t n_nodes = static_cast<std::uint32_t>(graph_.numNodes());
  const std::uint32_t n_edges = static_cast<std::uint32_t>(graph_.numEdges());
  const std::uint32_t n_sms = static_cast<std::uint32_t>(all_sms.size());

  bool ok = write_pod(ofs, ver, crc) && write_pod(ofs, res, crc) &&
            write_pod(ofs, next_sm_id, crc) && write_pod(ofs, n_nodes, crc) &&
            write_pod(ofs, n_edges, crc) && write_pod(ofs, n_sms, crc);

  for (std::uint32_t i = 0; i < n_nodes && ok; ++i) {
    const Pose2 p = graph_.nodePose(static_cast<int>(i));
    const std::uint8_t fixed = graph_.isNodeFixed(static_cast<int>(i)) ? 1u : 0u;
    ok = write_pod(ofs, p.x, crc) && write_pod(ofs, p.y, crc) && write_pod(ofs, p.theta, crc) &&
         write_pod(ofs, fixed, crc);
  }

  for (const auto& e : graph_.edges()) {
    if (!ok) {
      break;
    }
    const std::int32_t fid = e.from_id;
    const std::int32_t tid = e.to_id;
    const std::uint8_t is_loop = e.is_loop_closure ? 1u : 0u;
    ok = write_pod(ofs, fid, crc) && write_pod(ofs, tid, crc) &&
         write_pod(ofs, e.measurement.x, crc) && write_pod(ofs, e.measurement.y, crc) &&
         write_pod(ofs, e.measurement.theta, crc);
    for (int r = 0; r < 3 && ok; ++r) {
      for (int c = 0; c < 3 && ok; ++c) {
        const double v = e.information(r, c);
        ok = write_pod(ofs, v, crc);
      }
    }
    const std::uint8_t kind_u8 = static_cast<std::uint8_t>(e.kind);
    const std::uint8_t mfc_u8 = e.multi_frame_confirmed ? 1u : 0u;
    const std::uint8_t streak_u8 = e.gnc_reject_streak;
    const std::uint8_t dormant_u8 = e.gnc_dormant ? 1u : 0u;
    ok = ok && write_pod(ofs, is_loop, crc) && write_pod(ofs, kind_u8, crc) &&
         write_pod(ofs, mfc_u8, crc) && write_pod(ofs, streak_u8, crc) &&
         write_pod(ofs, dormant_u8, crc) && write_pod(ofs, e.odom_forward_m, crc) &&
         write_pod(ofs, e.imu_dt_s, crc);
  }

  for (const SubmapRecord* sm : all_sms) {
    if (!ok) {
      break;
    }
    const SubmapGrid& sg = *sm->grid;
    const std::int32_t sid = sm->id;
    const std::int32_t akf = sm->anchor_kf_id;
    const std::int32_t w = sg.width();
    const std::int32_t h = sg.height();
    const std::int32_t ni = sg.numInserts();
    const double ox = sg.originX();
    const double oy = sg.originY();
    const double sres = sg.resolution();
    const auto& p8 = sg.quantizedProbData();
    const std::uint64_t expected_cells =
        (w > 0 && h > 0) ? (static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h)) : 0u;
    if (expected_cells == 0u || p8.size() != expected_cells) {
      err = "MapperCore::saveSession: invalid or empty submap grid";
      ok = false;
      break;
    }
    ok = write_pod(ofs, sid, crc) && write_pod(ofs, akf, crc) && write_pod(ofs, w, crc) &&
         write_pod(ofs, h, crc) && write_pod(ofs, ni, crc) &&
         write_pod(ofs, sm->anchor_pose_at_creation.x, crc) &&
         write_pod(ofs, sm->anchor_pose_at_creation.y, crc) &&
         write_pod(ofs, sm->anchor_pose_at_creation.theta, crc) && write_pod(ofs, ox, crc) &&
         write_pod(ofs, oy, crc) && write_pod(ofs, sres, crc);
    if (ok) {
      const auto p8_enc = rle_encode_bytes(p8.data(), p8.size());
      const std::uint32_t p8_enc_len = static_cast<std::uint32_t>(p8_enc.size());
      ok = (p8_enc_len > 0u) && write_pod(ofs, p8_enc_len, crc);
      if (ok) {
        crc = ssmap_fnv1a(crc, p8_enc.data(), p8_enc.size());
        ok = static_cast<bool>(ofs.write(reinterpret_cast<const char*>(p8_enc.data()),
                                         static_cast<std::streamsize>(p8_enc.size())));
      }
    }
    if (ok) {
      std::vector<std::int8_t> tsdf_buf;
      const auto& qtsdf = sg.quantizedTsdfData();
      const std::vector<std::int8_t>* tsdf_ptr = &qtsdf;
      if (qtsdf.empty() && !sg.empty()) {
        auto comp = sg.createCompressedCopy();
        if (comp && !comp->quantizedTsdfData().empty()) {
          tsdf_buf = comp->quantizedTsdfData();
          tsdf_ptr = &tsdf_buf;
        }
      }
      const double trunc_m = sg.tsdfTruncM();
      const std::uint32_t tsdf_len = static_cast<std::uint32_t>(tsdf_ptr->size());
      ok = write_pod(ofs, trunc_m, crc) && write_pod(ofs, tsdf_len, crc);
      if (ok && tsdf_len > 0u) {
        const auto tsdf_enc = rle_encode_bytes(
            reinterpret_cast<const std::uint8_t*>(tsdf_ptr->data()), tsdf_ptr->size());
        const std::uint32_t tsdf_enc_len = static_cast<std::uint32_t>(tsdf_enc.size());
        ok = write_pod(ofs, tsdf_enc_len, crc);
        if (ok && tsdf_enc_len > 0u) {
          crc = ssmap_fnv1a(crc, tsdf_enc.data(), tsdf_enc.size());
          ok = static_cast<bool>(ofs.write(reinterpret_cast<const char*>(tsdf_enc.data()),
                                           static_cast<std::streamsize>(tsdf_enc.size())));
        }
      }
    }
  }

  ok = ok && static_cast<bool>(ofs.write(reinterpret_cast<const char*>(&crc), sizeof(crc)));
  if (!ok || !ofs.good()) {
    err = "MapperCore::saveSession: serialization failed";
    return false;
  }
  return write_session_durable_atomic(ssmap_path, ofs.str(), err);
}

bool MapperCore::loadSession(const std::string& ssmap_path, std::string& err,
                             const Pose2& resume_pose_hint, bool has_resume_hint) {
  if (loadSessionSingleFile(ssmap_path, err, resume_pose_hint, has_resume_hint)) {
    last_load_used_backup_ = false;
    err.clear();
    return true;
  }
  const std::string bak_path = ssmap_path + ".bak";
  std::error_code ec;
  if (std::filesystem::exists(bak_path, ec) && !ec) {
    std::string bak_err;
    if (loadSessionSingleFile(bak_path, bak_err, resume_pose_hint, has_resume_hint)) {
      last_load_used_backup_ = true;
      err.clear();
      return true;
    }
    err += " (backup fallback failed: " + bak_err + ")";
  }
  return false;
}

bool MapperCore::loadSessionSingleFile(const std::string& ssmap_path, std::string& err,
                                       const Pose2& resume_pose_hint, bool has_resume_hint) {
  std::ifstream ifs(ssmap_path, std::ios::binary);
  if (!ifs) {
    err = "MapperCore::loadSession: cannot open file";
    return false;
  }

  if (!check_ssmap_checksum(ifs)) {
    err = "MapperCore::loadSession: checksum mismatch";
    return false;
  }
  char magic[8]{};
  if (!ifs.read(magic, sizeof(magic)) || std::memcmp(magic, kSsmapMagic, sizeof(magic)) != 0) {
    err = "MapperCore::loadSession: invalid magic header";
    return false;
  }
  std::uint32_t crc = ssmap_fnv1a(2166136261u, magic, sizeof(magic));

  std::uint32_t ver = 0u;
  double res = 0.05;
  std::int32_t next_sm_id = 0;
  std::uint32_t n_nodes = 0u;
  std::uint32_t n_edges = 0u;
  std::uint32_t n_sms = 0u;
  constexpr std::uint32_t kMaxNodes = 1000000u;
  constexpr std::uint32_t kMaxEdges = 5000000u;
  constexpr std::uint32_t kMaxSubmaps = 100000u;
  constexpr std::int32_t kMaxGridDim = 65536;
  if (!read_pod(ifs, ver, crc) || ver < 1u || ver > detail::kSsmapVersion ||
      !read_pod(ifs, res, crc) || !std::isfinite(res) || res <= 0.0 ||
      !read_pod(ifs, next_sm_id, crc) || !read_pod(ifs, n_nodes, crc) || n_nodes == 0u ||
      n_nodes > kMaxNodes || !read_pod(ifs, n_edges, crc) || n_edges > kMaxEdges ||
      !read_pod(ifs, n_sms, crc) || n_sms == 0u || n_sms > kMaxSubmaps) {
    err = "MapperCore::loadSession: invalid header fields";
    return false;
  }

  PoseGraph2D loaded_graph;
  for (std::uint32_t i = 0; i < n_nodes; ++i) {
    double x = 0.0, y = 0.0, th = 0.0;
    std::uint8_t fixed = 0u;
    if (!read_pod(ifs, x, crc) || !read_pod(ifs, y, crc) || !read_pod(ifs, th, crc) ||
        !read_pod(ifs, fixed, crc) || !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(th)) {
      err = "MapperCore::loadSession: truncated or non-finite node data";
      return false;
    }
    loaded_graph.addNode(Pose2{x, y, th}, fixed != 0u);
  }

  for (std::uint32_t i = 0; i < n_edges; ++i) {
    std::int32_t fid = 0, tid = 0;
    PoseEdge2D e;
    std::uint8_t is_loop = 0u;
    if (!read_pod(ifs, fid, crc) || !read_pod(ifs, tid, crc) ||
        !read_pod(ifs, e.measurement.x, crc) || !read_pod(ifs, e.measurement.y, crc) ||
        !read_pod(ifs, e.measurement.theta, crc) || fid < 0 || tid < 0 || fid == tid ||
        static_cast<std::uint32_t>(fid) >= n_nodes || static_cast<std::uint32_t>(tid) >= n_nodes ||
        !std::isfinite(e.measurement.x) || !std::isfinite(e.measurement.y) ||
        !std::isfinite(e.measurement.theta)) {
      err = "MapperCore::loadSession: invalid or truncated edge data";
      return false;
    }
    e.from_id = fid;
    e.to_id = tid;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double v = 0.0;
        if (!read_pod(ifs, v, crc) || !std::isfinite(v)) {
          err = "MapperCore::loadSession: invalid or truncated edge info";
          return false;
        }
        e.information(r, c) = v;
      }
    }
    if (!read_pod(ifs, is_loop, crc)) {
      err = "MapperCore::loadSession: truncated edge flag";
      return false;
    }
    e.is_loop_closure = (is_loop != 0u);
    if (ver >= 4u) {
      std::uint8_t kind_u8 = 0u, mfc_u8 = 0u, streak_u8 = 0u, dormant_u8 = 0u;
      double odom_fwd = 0.0, imu_dt = 0.0;
      if (!read_pod(ifs, kind_u8, crc) || !read_pod(ifs, mfc_u8, crc) ||
          !read_pod(ifs, streak_u8, crc) || !read_pod(ifs, dormant_u8, crc) ||
          !read_pod(ifs, odom_fwd, crc) || !read_pod(ifs, imu_dt, crc) ||
          kind_u8 > static_cast<std::uint8_t>(PoseEdgeKind::kImuYaw) || !std::isfinite(odom_fwd) ||
          !std::isfinite(imu_dt)) {
        err = "MapperCore::loadSession: invalid or truncated v4 edge metadata";
        return false;
      }
      e.kind = static_cast<PoseEdgeKind>(kind_u8);
      e.multi_frame_confirmed = (mfc_u8 != 0u);
      e.gnc_reject_streak = streak_u8;
      e.gnc_dormant = (dormant_u8 != 0u);
      e.odom_forward_m = odom_fwd;
      e.imu_dt_s = imu_dt;
    }
    loaded_graph.addEdge(e);
  }

  constexpr std::uint64_t kMaxSessionDecodedBytes = 512ull * 1024ull * 1024ull;
  std::uint64_t total_decoded_bytes = 0u;
  std::vector<SubmapRecord> loaded_sms;
  loaded_sms.reserve(n_sms);
  for (std::uint32_t i = 0; i < n_sms; ++i) {
    std::int32_t sid = 0, akf = 0, w = 0, h = 0, ni = 0;
    Pose2 ap{};
    double ox = 0.0, oy = 0.0, sres = 0.05;
    if (!read_pod(ifs, sid, crc) || !read_pod(ifs, akf, crc) || !read_pod(ifs, w, crc) ||
        !read_pod(ifs, h, crc) || !read_pod(ifs, ni, crc) || !read_pod(ifs, ap.x, crc) ||
        !read_pod(ifs, ap.y, crc) || !read_pod(ifs, ap.theta, crc) || !read_pod(ifs, ox, crc) ||
        !read_pod(ifs, oy, crc) || !read_pod(ifs, sres, crc) || sid < 0 || ni < 0 || akf < 0 ||
        static_cast<std::uint32_t>(akf) >= n_nodes || w <= 0 || h <= 0 || w > kMaxGridDim ||
        h > kMaxGridDim || !std::isfinite(sres) || sres <= 0.0 || !std::isfinite(ox) ||
        !std::isfinite(oy) || !std::isfinite(ap.x) || !std::isfinite(ap.y) ||
        !std::isfinite(ap.theta)) {
      err = "MapperCore::loadSession: invalid or truncated submap header";
      return false;
    }
    constexpr std::uint64_t kMaxSubmapCells = 64ull * 1024ull * 1024ull;
    const std::uint64_t n_cells_u64 = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
    if (n_cells_u64 == 0u || n_cells_u64 > kMaxSubmapCells) {
      err = "MapperCore::loadSession: submap grid too large";
      return false;
    }
    if (n_cells_u64 > kMaxSessionDecodedBytes - total_decoded_bytes) {
      err = "MapperCore::loadSession: cumulative session payload too large";
      return false;
    }
    total_decoded_bytes += n_cells_u64;
    const std::size_t n_bytes = static_cast<std::size_t>(n_cells_u64);
    const std::size_t max_rle_bytes = n_bytes * 2u + 16u;
    std::vector<std::uint8_t> p8(n_bytes);
    if (ver >= 3u) {
      std::uint32_t p8_enc_len = 0u;
      if (!read_pod(ifs, p8_enc_len, crc) || p8_enc_len == 0u ||
          static_cast<std::size_t>(p8_enc_len) > max_rle_bytes) {
        err = "MapperCore::loadSession: invalid v3 rle header";
        return false;
      }
      std::vector<std::uint8_t> p8_enc(p8_enc_len);
      if (!ifs.read(reinterpret_cast<char*>(p8_enc.data()), p8_enc_len)) {
        err = "MapperCore::loadSession: truncated v3 rle payload";
        return false;
      }
      crc = ssmap_fnv1a(crc, p8_enc.data(), p8_enc.size());
      if (!rle_decode_bytes(p8_enc.data(), p8_enc.size(), n_bytes, p8)) {
        err = "MapperCore::loadSession: corrupt v3 rle payload";
        return false;
      }
    } else {
      if (!ifs.read(reinterpret_cast<char*>(p8.data()), static_cast<std::streamsize>(n_bytes))) {
        err = "MapperCore::loadSession: truncated submap payload";
        return false;
      }
      crc = ssmap_fnv1a(crc, p8.data(), p8.size());
    }

    double tsdf_trunc_m = cfg_.submap.tsdf_trunc_m;
    std::vector<std::int8_t> tsdf_i8;
    if (ver >= 2u) {
      std::uint32_t tsdf_len = 0u;
      if (!read_pod(ifs, tsdf_trunc_m, crc) || !read_pod(ifs, tsdf_len, crc) ||
          !std::isfinite(tsdf_trunc_m) || tsdf_trunc_m <= 0.0 ||
          (tsdf_len != 0u && tsdf_len != n_bytes)) {
        err = "MapperCore::loadSession: invalid tsdf header";
        return false;
      }
      if (tsdf_len > 0u) {
        if (static_cast<std::uint64_t>(tsdf_len) > kMaxSessionDecodedBytes - total_decoded_bytes) {
          err = "MapperCore::loadSession: cumulative session payload too large";
          return false;
        }
        total_decoded_bytes += static_cast<std::uint64_t>(tsdf_len);
        if (ver >= 3u) {
          std::uint32_t tsdf_enc_len = 0u;
          if (!read_pod(ifs, tsdf_enc_len, crc) || tsdf_enc_len == 0u ||
              static_cast<std::size_t>(tsdf_enc_len) > max_rle_bytes) {
            err = "MapperCore::loadSession: invalid v3 tsdf rle header";
            return false;
          }
          std::vector<std::uint8_t> tsdf_enc(tsdf_enc_len);
          if (!ifs.read(reinterpret_cast<char*>(tsdf_enc.data()), tsdf_enc_len)) {
            err = "MapperCore::loadSession: truncated v3 tsdf rle payload";
            return false;
          }
          crc = ssmap_fnv1a(crc, tsdf_enc.data(), tsdf_enc.size());
          std::vector<std::uint8_t> tsdf_u8;
          if (!rle_decode_bytes(tsdf_enc.data(), tsdf_enc.size(), tsdf_len, tsdf_u8)) {
            err = "MapperCore::loadSession: corrupt v3 tsdf rle payload";
            return false;
          }
          tsdf_i8.resize(tsdf_len);
          std::memcpy(tsdf_i8.data(), tsdf_u8.data(), tsdf_len);
        } else {
          tsdf_i8.resize(tsdf_len);
          if (!ifs.read(reinterpret_cast<char*>(tsdf_i8.data()),
                        static_cast<std::streamsize>(tsdf_len))) {
            err = "MapperCore::loadSession: truncated v2 tsdf payload";
            return false;
          }
          crc = ssmap_fnv1a(crc, tsdf_i8.data(), tsdf_i8.size());
        }
      }
    }

    SubmapConfig sc = cfg_.submap;
    sc.resolution = sres;
    sc.tsdf_trunc_m = tsdf_trunc_m;
    SubmapRecord rec;
    rec.id = sid;
    rec.anchor_kf_id = akf;
    rec.anchor_pose_at_creation = ap;
    rec.grid = SubmapGrid::fromCompressed(sid, ap, sc, w, h, ox, oy, ni, std::move(p8),
                                          std::move(tsdf_i8), static_cast<float>(tsdf_trunc_m));
    if (!cfg_.async_loop_closure) {
      rec.field = rec.grid->freezeToMapField(cfg_.map_field_sigma, cfg_.loop_map_resolution_m);
    } else {
      rec.freeze_pending = true;
    }
    loaded_sms.push_back(std::move(rec));
  }

  std::uint32_t stored_crc = 0u;
  if (!ifs.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc)) || stored_crc != crc) {
    err = "MapperCore::loadSession: checksum mismatch";
    return false;
  }

  reset();
  cfg_.submap.resolution = res;
  graph_ = std::move(loaded_graph);
  finished_submaps_ = std::move(loaded_sms);
  int max_sid = -1;
  for (const auto& sm : finished_submaps_) {
    max_sid = std::max(max_sid, sm.id);
  }
  next_submap_id_ = std::max({next_sm_id, max_sid + 1, static_cast<int>(finished_submaps_.size())});
  for (const auto& sm : finished_submaps_) {
    if (sm.field && sm.field->valid()) {
      field_lru_order_.push_back(sm.id);
    }
  }
  enforceLoopFieldLru();
  rebuildSubmapSpatialHash();

  current_pose_ = has_resume_hint ? resume_pose_hint
                                  : graph_.nodePose(static_cast<int>(graph_.numNodes() - 1u));
  last_kf_pose_ = current_pose_;
  initialized_ = true;
  resuming_session_ = true;
  ++map_version_;
  return true;
}

int MapperCore::mergeSessionSubmap(const SubmapGrid& world_session_grid, double blend_alpha,
                                   const SubmapGrid::LifelongMergeOptions& opt,
                                   bool* guard_tripped_out) {
  if (guard_tripped_out != nullptr) {
    *guard_tripped_out = false;
  }
  if (world_session_grid.empty()) {
    return 0;
  }
  const double wx_min = world_session_grid.originX();
  const double wy_min = world_session_grid.originY();
  const double wx_max = wx_min + world_session_grid.width() * world_session_grid.resolution();
  const double wy_max = wy_min + world_session_grid.height() * world_session_grid.resolution();
  const double wcx = 0.5 * (wx_min + wx_max);
  const double wcy = 0.5 * (wy_min + wy_max);
  const double wr = 0.5 * std::hypot(wx_max - wx_min, wy_max - wy_min);

  int updated_count = 0;
  for (auto& sm : finished_submaps_) {
    if (!sm.grid || sm.grid->empty() || sm.anchor_kf_id < 0 ||
        static_cast<std::size_t>(sm.anchor_kf_id) >= graph_.numNodes()) {
      continue;
    }
    const Pose2 sm_to_w = graph_.nodePose(sm.anchor_kf_id) * sm.anchor_pose_at_creation.inverse();
    const Vec2 c_local = sm.grid->centerWorld();
    const double cs = std::cos(sm_to_w.theta);
    const double sn = std::sin(sm_to_w.theta);
    const double scx = sm_to_w.x + cs * c_local.x() - sn * c_local.y();
    const double scy = sm_to_w.y + sn * c_local.x() + cs * c_local.y();
    const double sr = 0.5 * std::hypot(sm.grid->width() * sm.grid->resolution(),
                                       sm.grid->height() * sm.grid->resolution());
    if (std::hypot(scx - wcx, scy - wcy) > sr + wr + 0.5) {
      continue;
    }
    bool changed = false;
    bool tripped = false;
    auto merged = sm.grid->mergeWorldGridAndCompress(sm_to_w, world_session_grid, blend_alpha,
                                                     &changed, opt, &tripped);
    if (tripped && guard_tripped_out != nullptr) {
      *guard_tripped_out = true;
    }
    if (changed && merged) {
      sm.grid = std::move(merged);
      sm.field.reset();
      ++updated_count;
    }
  }
  if (updated_count > 0) {
    ++map_version_;
  }
  return updated_count;
}

bool MapperCore::replaceFinishedSubmapGrid(int submap_id,
                                           std::shared_ptr<const SubmapGrid> new_grid) {
  if (!new_grid || new_grid->empty()) {
    return false;
  }
  for (auto& sm : finished_submaps_) {
    if (sm.id == submap_id) {
      sm.grid = new_grid->createCompressedCopy();
      sm.field.reset();
      ++map_version_;
      return true;
    }
  }
  return false;
}

bool MapperCore::removeLoopEdgeAndReoptimize(std::size_t edge_index) {
  if (edge_index >= graph_.numEdges()) {
    return false;
  }
  if (!graph_.edges()[edge_index].is_loop_closure) {
    return false;
  }
  if (!graph_.removeEdgeByIndex(edge_index)) {
    return false;
  }
  optimizeGraph();
  ++map_version_;
  return true;
}

bool commit_ssmap_lifelong_patches(
    const std::string& in_ssmap_path, const std::string& out_ssmap_path,
    const std::vector<std::pair<int, std::shared_ptr<const SubmapGrid>>>& dirty_submaps,
    const SubmapGrid* session_submap, double blend_alpha,
    const SubmapGrid::LifelongMergeOptions& opt, std::string& err) {
  MapperConfig mcfg;
  mcfg.async_loop_closure = false;
  MapperCore mapper(mcfg);
  if (!mapper.loadSession(in_ssmap_path, err)) {
    return false;
  }
  int total_updated = 0;
  for (const auto& item : dirty_submaps) {
    if (item.second && mapper.replaceFinishedSubmapGrid(item.first, item.second)) {
      ++total_updated;
    }
  }
  bool guard_tripped = false;
  if (session_submap != nullptr && !session_submap->empty()) {
    total_updated += mapper.mergeSessionSubmap(*session_submap, blend_alpha, opt, &guard_tripped);
  }
  if (guard_tripped && total_updated == 0) {
    err = "commit_lifelong_updates_to_ssmap: aborted by lifelong change-ratio circuit breaker";
    return false;
  }
  return mapper.saveSession(out_ssmap_path, err);
}

}  // namespace sloc
