// Copyright 2026 horizain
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

#include "scan_slam/common/slocds_recorder.hpp"

#ifdef __unix__
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#ifdef SLOC_HAS_ZLIB
#include <zlib.h>
#endif
#include <limits>
#include <utility>
#include <vector>

#include "scan_slam/common/thread_utils.hpp"
#include "scan_slam/common/version.hpp"

namespace sloc
{
namespace
{

constexpr std::size_t kFileHeaderBytes = 16u;
constexpr std::size_t kRecordHeaderBytes = 8u;
constexpr std::size_t kRecordCrcBytes = 4u;
constexpr std::uint32_t kMaxPayloadBytes = 16u * 1024u * 1024u;

double finite_or_zero(double v)
{
  return std::isfinite(v) ? v : 0.0;
}

float finite_or_zero_f(float v)
{
  return std::isfinite(v) ? v : 0.0f;
}

std::string sanitize_single_line(const std::string & in)
{
  std::string out;
  out.reserve(in.size());
  for (char c : in) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u == '\r' || u == '\n' || u == '\t') {
      out.push_back(' ');
    } else if (u >= 0x20u) {
      out.push_back(c);
    }
  }
  return out;
}

void fsync_path_best_effort(const std::string & path)
{
#ifdef __unix__
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    (void)::fsync(fd);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

std::uint32_t ieee_crc32(const std::uint8_t * data, std::size_t len)
{
  static const std::array<std::uint32_t, 256> kTable = []() {
      std::array<std::uint32_t, 256> t{};
      for (std::uint32_t i = 0; i < 256u; ++i) {
        std::uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
          c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        t[i] = c;
      }
      return t;
    }();
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
  }
  return crc ^ 0xFFFFFFFFu;
}

template<typename T>
inline void write_le(std::uint8_t * & ptr, T val)
{
  static_assert(std::is_trivially_copyable_v<T>);
  std::memcpy(ptr, &val, sizeof(T));
  ptr += sizeof(T);
}

template<typename T>
void append_le(std::vector<std::uint8_t> & buf, T val)
{
  static_assert(std::is_trivially_copyable_v<T>);
  std::uint8_t raw[sizeof(T)];
  std::memcpy(raw, &val, sizeof(T));
  buf.insert(buf.end(), raw, raw + sizeof(T));
}

template<typename T>
bool read_le(const std::uint8_t * data, std::size_t len, std::size_t & off, T & out)
{
  static_assert(std::is_trivially_copyable_v<T>);
  if (off + sizeof(T) > len) {
    return false;
  }
  std::memcpy(&out, data + off, sizeof(T));
  off += sizeof(T);
  return true;
}

void append_str(std::vector<std::uint8_t> & buf, const std::string & s)
{
  const std::uint32_t n = static_cast<std::uint32_t>(
    std::min<std::size_t>(s.size(), 65535u));
  append_le<std::uint32_t>(buf, n);
  buf.insert(buf.end(), s.begin(), s.begin() + static_cast<std::ptrdiff_t>(n));
}

bool read_str(
  const std::uint8_t * data, std::size_t len, std::size_t & off, std::string & out)
{
  std::uint32_t n = 0u;
  if (!read_le<std::uint32_t>(data, len, off, n) || off + n > len) {
    return false;
  }
  out.assign(reinterpret_cast<const char *>(data + off), n);
  off += n;
  return true;
}

std::vector<std::uint8_t> build_file_header()
{
  std::vector<std::uint8_t> hdr;
  hdr.reserve(kFileHeaderBytes);
  hdr.insert(hdr.end(), kSlocRawMagic, kSlocRawMagic + 8);
  append_le<std::uint16_t>(hdr, kSlocRawFormatVersion);
  append_le<std::uint16_t>(hdr, 0u);
  append_le<std::uint32_t>(hdr, 0u);
  return hdr;
}

std::vector<std::uint8_t> pack_frame(
  SlocRawRecordType type,
  std::uint8_t flags,
  const std::vector<std::uint8_t> & payload)
{
  std::vector<std::uint8_t> frame;
  frame.reserve(kRecordHeaderBytes + payload.size() + kRecordCrcBytes);
  frame.push_back(static_cast<std::uint8_t>(type));
  frame.push_back(flags);
  append_le<std::uint16_t>(frame, 0u);
  append_le<std::uint32_t>(frame, static_cast<std::uint32_t>(payload.size()));
  frame.insert(frame.end(), payload.begin(), payload.end());
  const std::uint32_t crc = ieee_crc32(frame.data(), frame.size());
  append_le<std::uint32_t>(frame, crc);
  return frame;
}

std::vector<std::uint8_t> encode_meta_frame(const std::string & k, const std::string & v)
{
  std::vector<std::uint8_t> payload;
  payload.reserve(8u + k.size() + v.size());
  append_str(payload, k);
  append_str(payload, v);
  return pack_frame(SlocRawRecordType::kMeta, 0u, payload);
}

#ifdef SLOC_HAS_ZLIB
bool compress_file_to_gz(const std::string & src_path, const std::string & gz_path)
{
  std::ifstream ifs(src_path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  gzFile gz = gzopen(gz_path.c_str(), "wb1");
  if (gz == nullptr) {
    return false;
  }
  std::array<char, 32768> buf{};
  bool ok = true;
  while (ifs.good()) {
    ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = ifs.gcount();
    if (n > 0) {
      if (gzwrite(gz, buf.data(), static_cast<unsigned int>(n)) != static_cast<int>(n)) {
        ok = false;
        break;
      }
    }
  }
  if (gzclose(gz) != Z_OK) {
    ok = false;
  }
  if (ok) {
    fsync_path_best_effort(gz_path);
    std::error_code ec;
    std::filesystem::remove(src_path, ec);
  }
  return ok;
}
#endif

}  // namespace

float read_process_rss_mb()
{
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double kb = 0.0;
      if (iss >> kb) {
        return static_cast<float>(kb / 1024.0);
      }
    }
  }
  return 0.0f;
}

bool is_slocraw_file(const std::string & path)
{
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  char magic[8] = {};
  ifs.read(magic, 8);
  return ifs.gcount() == 8 && std::memcmp(magic, kSlocRawMagic, 8) == 0;
}

bool read_slocraw_file(
  const std::string & path,
  SlocRawDataset & out,
  std::string & err)
{
  out = SlocRawDataset{};
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs.is_open()) {
    err = "read_slocraw_file: cannot open " + path;
    return false;
  }
  std::uint8_t hdr[kFileHeaderBytes] = {};
  ifs.read(reinterpret_cast<char *>(hdr), kFileHeaderBytes);
  if (ifs.gcount() != static_cast<std::streamsize>(kFileHeaderBytes) ||
    std::memcmp(hdr, kSlocRawMagic, 8) != 0)
  {
    err = "read_slocraw_file: invalid SLOCRAW1 magic header";
    return false;
  }
  std::size_t hoff = 8u;
  std::uint16_t ver = 0u;
  if (!read_le<std::uint16_t>(hdr, kFileHeaderBytes, hoff, ver) || ver != kSlocRawFormatVersion) {
    err = "read_slocraw_file: unsupported format version";
    return false;
  }
  out.format_version = ver;

  std::vector<std::uint8_t> frame_buf;
  while (true) {
    std::uint8_t rhdr[kRecordHeaderBytes] = {};
    ifs.read(reinterpret_cast<char *>(rhdr), kRecordHeaderBytes);
    const std::streamsize got_h = ifs.gcount();
    if (got_h == 0) {
      break;
    }
    if (got_h < static_cast<std::streamsize>(kRecordHeaderBytes)) {
      out.truncated_tail = true;
      break;
    }
    const auto rtype = static_cast<SlocRawRecordType>(rhdr[0]);
    const std::uint8_t rflags = rhdr[1];
    std::size_t roff = 4u;
    std::uint32_t plen = 0u;
    read_le<std::uint32_t>(rhdr, kRecordHeaderBytes, roff, plen);
    if (plen > kMaxPayloadBytes) {
      out.crc_errors += 1u;
      err = "read_slocraw_file: absurd record payload length";
      return false;
    }

    frame_buf.resize(kRecordHeaderBytes + plen);
    std::memcpy(frame_buf.data(), rhdr, kRecordHeaderBytes);
    if (plen > 0u) {
      ifs.read(reinterpret_cast<char *>(frame_buf.data() + kRecordHeaderBytes), plen);
      if (ifs.gcount() != static_cast<std::streamsize>(plen)) {
        out.truncated_tail = true;
        break;
      }
    }
    std::uint8_t crc_raw[kRecordCrcBytes] = {};
    ifs.read(reinterpret_cast<char *>(crc_raw), kRecordCrcBytes);
    if (ifs.gcount() != static_cast<std::streamsize>(kRecordCrcBytes)) {
      out.truncated_tail = true;
      break;
    }
    std::uint32_t stored_crc = 0u;
    std::size_t coff = 0u;
    read_le<std::uint32_t>(crc_raw, kRecordCrcBytes, coff, stored_crc);
    const std::uint32_t calc_crc = ieee_crc32(frame_buf.data(), frame_buf.size());
    if (calc_crc != stored_crc) {
      out.crc_errors += 1u;
      continue;
    }

    const std::uint8_t * p = frame_buf.data() + kRecordHeaderBytes;
    std::size_t off = 0u;
    bool ok = true;
    switch (rtype) {
      case SlocRawRecordType::kMeta: {
          std::string k, v;
          ok = read_str(p, plen, off, k) && read_str(p, plen, off, v);
          if (ok) {
            out.metas.emplace_back(std::move(k), std::move(v));
          }
          break;
        }
      case SlocRawRecordType::kOdom: {
          SlocRawOdomRecord r{};
          ok = read_le(p, plen, off, r.stamp_s) &&
            read_le(p, plen, off, r.pose.x) &&
            read_le(p, plen, off, r.pose.y) &&
            read_le(p, plen, off, r.pose.theta) &&
            read_le(p, plen, off, r.vx) &&
            read_le(p, plen, off, r.vy) &&
            read_le(p, plen, off, r.wz);
          if (ok) {
            out.odoms.push_back(r);
          }
          break;
        }
      case SlocRawRecordType::kImu: {
          SlocRawImuRecord r{};
          ok = read_le(p, plen, off, r.stamp_s) && read_le(p, plen, off, r.wz);
          if (ok) {
            out.imus.push_back(r);
          }
          break;
        }
      case SlocRawRecordType::kRawScan: {
          SlocRawScanRecord r{};
          r.have_odom = (rflags & RawScanFlag::kHaveOdom) != 0u;
          std::uint32_t npts = 0u;
          ok = read_le(p, plen, off, r.stamp_s) &&
            read_le(p, plen, off, r.odom_pose.x) &&
            read_le(p, plen, off, r.odom_pose.y) &&
            read_le(p, plen, off, r.odom_pose.theta) &&
            read_le(p, plen, off, npts);
          if (ok && npts > 200000u) {
            ok = false;
          }
          if (ok) {
            r.scan.points.resize(npts);
            for (std::uint32_t i = 0; i < npts && ok; ++i) {
              float x = 0.0f, y = 0.0f;
              ok = read_le(p, plen, off, x) && read_le(p, plen, off, y);
              r.scan.points[i] = Vec2(static_cast<double>(x), static_cast<double>(y));
            }
          }
          if (ok && (rflags & RawScanFlag::kHasIntensities) != 0u) {
            r.scan.intensities.resize(npts);
            for (std::uint32_t i = 0; i < npts && ok; ++i) {
              ok = read_le(p, plen, off, r.scan.intensities[i]);
            }
          }
          if (ok && (rflags & RawScanFlag::kHasRelTimes) != 0u) {
            r.rel_times_s.resize(npts);
            for (std::uint32_t i = 0; i < npts && ok; ++i) {
              float dt = 0.0f;
              ok = read_le(p, plen, off, dt);
              r.rel_times_s[i] = static_cast<double>(dt);
            }
          }
          if (ok && (rflags & RawScanFlag::kHasOrigins) != 0u) {
            r.scan.origins.resize(npts);
            for (std::uint32_t i = 0; i < npts && ok; ++i) {
              float ox = 0.0f, oy = 0.0f;
              ok = read_le(p, plen, off, ox) && read_le(p, plen, off, oy);
              r.scan.origins[i] = Vec2(static_cast<double>(ox), static_cast<double>(oy));
            }
          }
          if (ok && (rflags & RawScanFlag::kHasSensorIds) != 0u) {
            r.scan.sensor_ids.resize(npts);
            for (std::uint32_t i = 0; i < npts && ok; ++i) {
              ok = read_le(p, plen, off, r.scan.sensor_ids[i]);
            }
          }
          if (ok) {
            out.scans.push_back(std::move(r));
          }
          break;
        }
      case SlocRawRecordType::kMapperResult: {
          RecordedMapperResult r{};
          std::uint8_t bflags = 0u;
          ok = read_le(p, plen, off, r.stamp_s) &&
            read_le(p, plen, off, r.pose.x) &&
            read_le(p, plen, off, r.pose.y) &&
            read_le(p, plen, off, r.pose.theta) &&
            read_le(p, plen, off, r.map_to_odom.x) &&
            read_le(p, plen, off, r.map_to_odom.y) &&
            read_le(p, plen, off, r.map_to_odom.theta) &&
            read_le(p, plen, off, r.match_score) &&
            read_le(p, plen, off, r.match_inlier_ratio) &&
            read_le(p, plen, off, r.known_overlap_ratio) &&
            read_le(p, plen, off, r.match_cpu_ms) &&
            read_le(p, plen, off, r.gyro_bias) &&
            read_le(p, plen, off, r.keyframe_id) &&
            read_le(p, plen, off, r.num_keyframes) &&
            read_le(p, plen, off, r.num_finished_submaps) &&
            read_le(p, plen, off, r.num_loop_closures) &&
            read_le(p, plen, off, r.new_loop_closures) &&
            read_le(p, plen, off, r.consecutive_match_failures) &&
            read_le(p, plen, off, r.fault_flags) &&
            read_le(p, plen, off, bflags);
          if (ok) {
            r.keyframe_inserted = (bflags & (1u << 0)) != 0u;
            r.match_accepted = (bflags & (1u << 1)) != 0u;
            r.map_write_allowed = (bflags & (1u << 2)) != 0u;
            out.mapper_results.push_back(r);
          }
          break;
        }
      case SlocRawRecordType::kLocalizerResult: {
          RecordedLocalizerResult r{};
          std::uint16_t bflags = 0u;
          ok = read_le(p, plen, off, r.stamp_s) &&
            read_le(p, plen, off, r.pose.x) &&
            read_le(p, plen, off, r.pose.y) &&
            read_le(p, plen, off, r.pose.theta) &&
            read_le(p, plen, off, r.map_to_odom.x) &&
            read_le(p, plen, off, r.map_to_odom.y) &&
            read_le(p, plen, off, r.map_to_odom.theta) &&
            read_le(p, plen, off, r.score) &&
            read_le(p, plen, off, r.inlier_ratio) &&
            read_le(p, plen, off, r.raw_score) &&
            read_le(p, plen, off, r.raw_inlier) &&
            read_le(p, plen, off, r.wall_visibility) &&
            read_le(p, plen, off, r.frontier_visibility) &&
            read_le(p, plen, off, r.short_ratio) &&
            read_le(p, plen, off, r.frontier_ratio) &&
            read_le(p, plen, off, r.mahal_dist) &&
            read_le(p, plen, off, r.match_cpu_ms) &&
            read_le(p, plen, off, r.gyro_bias) &&
            read_le(p, plen, off, r.reject_streak) &&
            read_le(p, plen, off, r.reject_flags) &&
            read_le(p, plen, off, r.state) &&
            read_le(p, plen, off, bflags);
          if (ok) {
            r.accepted = (bflags & (1u << 0)) != 0u;
            r.fine_on = (bflags & (1u << 1)) != 0u;
            r.odom_jump = (bflags & (1u << 2)) != 0u;
            r.kidnap_triggered = (bflags & (1u << 3)) != 0u;
            r.ekf_solve_failed = (bflags & (1u << 4)) != 0u;
            r.ekf_update_clamped = (bflags & (1u << 5)) != 0u;
            r.gyro_bias_saturated = (bflags & (1u << 6)) != 0u;
            r.global_timeout_lost = (bflags & (1u << 7)) != 0u;
            out.localizer_results.push_back(r);
          }
          break;
        }
      case SlocRawRecordType::kFault: {
          FaultEvent ev{};
          std::uint8_t src_u = 0u, sev_u = 0u;
          std::uint16_t code_u = 0u;
          std::string msg;
          ok = read_le(p, plen, off, ev.stamp_s) &&
            read_le(p, plen, off, src_u) &&
            read_le(p, plen, off, sev_u) &&
            read_le(p, plen, off, code_u) &&
            read_le(p, plen, off, ev.value1) &&
            read_le(p, plen, off, ev.value2) &&
            read_str(p, plen, off, msg);
          if (ok) {
            ev.source = static_cast<FaultSource>(src_u);
            ev.severity = static_cast<FaultSeverity>(sev_u);
            ev.code = static_cast<FaultCode>(code_u);
            ev.set_detail(msg.c_str());
            out.faults.push_back(ev);
          }
          break;
        }
      case SlocRawRecordType::kSysStat: {
          RecordedSysStat st{};
          ok = read_le(p, plen, off, st.stamp_s) &&
            read_le(p, plen, off, st.rss_mb) &&
            read_le(p, plen, off, st.match_cpu_ms) &&
            read_le(p, plen, off, st.worker_cpu_ms) &&
            read_le(p, plen, off, st.queue_depth) &&
            read_le(p, plen, off, st.recorder_dropped) &&
            read_le(p, plen, off, st.worker_dropped) &&
            read_le(p, plen, off, st.total_faults);
          if (ok && off + 10u <= plen) {
            ok = read_le(p, plen, off, st.system_cpu_pct) &&
              read_le(p, plen, off, st.max_temp_c) &&
              read_le(p, plen, off, st.governor_state) &&
              read_le(p, plen, off, st.shed_level);
          }
          if (ok && off + 54u <= plen) {
            std::uint8_t vflags = 0u;
            std::uint8_t reserved = 0u;
            ok = read_le(p, plen, off, vflags) &&
              read_le(p, plen, off, reserved) &&
              read_le(p, plen, off, st.iowait_pct) &&
              read_le(p, plen, off, st.cpu_freq_ratio) &&
              read_le(p, plen, off, st.psi_cpu_some10) &&
              read_le(p, plen, off, st.psi_mem_some10) &&
              read_le(p, plen, off, st.psi_io_some10) &&
              read_le(p, plen, off, st.mem_available_mb) &&
              read_le(p, plen, off, st.swap_used_mb) &&
              read_le(p, plen, off, st.disk_free_mb) &&
              read_le(p, plen, off, st.loadavg_1m) &&
              read_le(p, plen, off, st.wakeup_jitter_ms) &&
              read_le(p, plen, off, st.clock_jump_ms) &&
              read_le(p, plen, off, st.d_state_count) &&
              read_le(p, plen, off, st.pgmajfault_delta);
            (void)reserved;
            if (ok) {
              st.temp_valid = (vflags & (1u << 0)) != 0u;
              st.cpu_freq_valid = (vflags & (1u << 1)) != 0u;
              st.disk_valid = (vflags & (1u << 2)) != 0u;
            }
          }
          if (ok) {
            out.sys_stats.push_back(st);
          }
          break;
        }
      case SlocRawRecordType::kSysProcSnapshot: {
          gov::SystemProcessSnapshot snap{};
          float f[15] = {0.0f};
          std::uint32_t d_state = 0u;
          std::uint32_t pgmaj = 0u;
          std::uint8_t vflags = 0u;
          ok = read_le(p, plen, off, snap.stamp_s) &&
            read_str(p, plen, off, snap.trigger_reason);
          for (int i = 0; ok && i < 15; ++i) {
            ok = read_le(p, plen, off, f[i]);
          }
          ok = ok && read_le(p, plen, off, d_state) &&
            read_le(p, plen, off, pgmaj) &&
            read_le(p, plen, off, vflags);
          auto read_proc_vec = [&](std::vector<gov::ExternalProcEntry> & vec) -> bool {
              std::uint16_t cnt = 0u;
              if (!read_le(p, plen, off, cnt) || cnt > 64u) {return false;}
              vec.resize(cnt);
              for (std::uint16_t i = 0; i < cnt; ++i) {
                std::int32_t pid = 0;
                std::int32_t tid = 0;
                float cpu = 0.0f;
                float rss = 0.0f;
                std::uint8_t st_ch = '?';
                if (!read_le(p, plen, off, pid) || !read_le(p, plen, off, tid) ||
                  !read_le(p, plen, off, cpu) || !read_le(p, plen, off, rss) ||
                  !read_le(p, plen, off, st_ch) ||
                  !read_str(p, plen, off, vec[i].comm) ||
                  !read_str(p, plen, off, vec[i].cmdline))
                {
                  return false;
                }
                vec[i].pid = static_cast<int>(pid);
                vec[i].tid = static_cast<int>(tid);
                vec[i].cpu_pct = cpu;
                vec[i].rss_mb = rss;
                vec[i].state = static_cast<char>(st_ch);
              }
              return true;
            };
          ok = ok && read_proc_vec(snap.top_cpu) && read_proc_vec(snap.top_mem);
          if (ok) {
            auto & h = snap.health;
            h.stamp_s = snap.stamp_s;
            h.system_cpu_pct = f[0];
            h.iowait_pct = f[1];
            h.max_temp_c = f[2];
            h.cpu_freq_ratio = f[3];
            h.psi_cpu_some10 = f[4];
            h.psi_mem_some10 = f[5];
            h.psi_io_some10 = f[6];
            h.mem_total_mb = f[7];
            h.mem_available_mb = f[8];
            h.swap_used_mb = f[9];
            h.loadavg_1m = f[10];
            h.disk_free_mb = f[11];
            h.wakeup_jitter_ms = f[12];
            h.clock_jump_ms = f[13];
            h.scan_dt_max_ms = f[14];
            h.d_state_count = d_state;
            h.pgmajfault_delta = pgmaj;
            h.temp_valid = (vflags & (1u << 0)) != 0u;
            h.cpu_freq_valid = (vflags & (1u << 1)) != 0u;
            h.disk_valid = (vflags & (1u << 2)) != 0u;
            out.sys_proc_snapshots.push_back(std::move(snap));
          }
          break;
        }
      default:
        // 未知记录类型向前兼容忽略
        break;
    }
    if (ok) {
      out.total_records += 1u;
    } else {
      out.crc_errors += 1u;
    }
  }
  return true;
}

SlocdsRecorder::SlocdsRecorder(std::size_t max_queued_records)
: max_queued_records_(std::max<std::size_t>(64u, max_queued_records))
{
}

SlocdsRecorder::~SlocdsRecorder()
{
  stop();
}

bool SlocdsRecorder::start(
  const std::string & path,
  std::string & err,
  std::size_t max_file_bytes,
  std::size_t max_rotated_files,
  bool compress_rotated)
{
  if (path.empty()) {
    err = "SlocdsRecorder::start: empty output path";
    return false;
  }
  std::lock_guard<std::mutex> lifecycle(lifecycle_mtx_);
  stop_locked();

  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  const std::vector<std::uint8_t> header = build_file_header();
  const std::vector<std::uint8_t> ver_meta =
    encode_meta_frame("software_version", version_string());
  {
    std::ofstream probe(path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!probe.is_open()) {
      err = "SlocdsRecorder::start: cannot open output file: " + path;
      return false;
    }
    probe.write(
      reinterpret_cast<const char *>(header.data()),
      static_cast<std::streamsize>(header.size()));
    probe.write(
      reinterpret_cast<const char *>(ver_meta.data()),
      static_cast<std::streamsize>(ver_meta.size()));
    probe.flush();
    if (!probe.good()) {
      err = "SlocdsRecorder::start: failed writing header to: " + path;
      return false;
    }
  }

  {
    std::lock_guard<std::mutex> lk(mtx_);
    queue_.clear();
    cached_metas_.clear();
    cached_metas_.emplace_back("software_version", version_string());
    output_path_ = path;
  }
  recorded_scans_.store(0u, std::memory_order_relaxed);
  recorded_imus_.store(0u, std::memory_order_relaxed);
  recorded_odoms_.store(0u, std::memory_order_relaxed);
  recorded_results_.store(0u, std::memory_order_relaxed);
  recorded_faults_.store(0u, std::memory_order_relaxed);
  dropped_records_.store(0u, std::memory_order_relaxed);
  write_errors_.store(0u, std::memory_order_relaxed);
  bytes_written_.store(header.size() + ver_meta.size(), std::memory_order_relaxed);
  rotations_.store(0u, std::memory_order_relaxed);
  stop_requested_.store(false, std::memory_order_release);
  writer_thread_ = std::thread(
    &SlocdsRecorder::writer_loop, this, path, max_file_bytes,
    std::max<std::size_t>(1u, max_rotated_files), compress_rotated);
  recording_.store(true, std::memory_order_release);
  return true;
}

void SlocdsRecorder::stop()
{
  // The disk governor and the operator can request a stop together.
  std::lock_guard<std::mutex> lifecycle(lifecycle_mtx_);
  stop_locked();
}

void SlocdsRecorder::stop_locked()
{
  recording_.store(false, std::memory_order_release);
  if (!writer_thread_.joinable()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stop_requested_.store(true, std::memory_order_release);
  }
  cv_.notify_all();
  writer_thread_.join();
}

std::size_t SlocdsRecorder::queue_depth() const
{
  std::lock_guard<std::mutex> lk(mtx_);
  return queue_.size();
}

std::string SlocdsRecorder::output_path() const
{
  std::lock_guard<std::mutex> lk(mtx_);
  return output_path_;
}

void SlocdsRecorder::enqueue_frame(std::vector<std::uint8_t> frame)
{
  std::lock_guard<std::mutex> lk(mtx_);
  if (queue_.size() >= max_queued_records_) {
    dropped_records_.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  queue_.push_back(std::move(frame));
  cv_.notify_one();
}

void SlocdsRecorder::record_meta(const std::string & key, const std::string & value)
{
  if (!recording_.load(std::memory_order_acquire) || key.empty()) {
    return;
  }
  const std::string sk = sanitize_single_line(key);
  const std::string sv = sanitize_single_line(value);
  std::vector<std::uint8_t> frame = encode_meta_frame(sk, sv);
  {
    std::lock_guard<std::mutex> lk(mtx_);
    constexpr std::size_t kMaxCachedMetas = 256u;
    bool updated = false;
    for (auto & kv : cached_metas_) {
      if (kv.first == sk) {
        kv.second = sv;
        updated = true;
        break;
      }
    }
    if (!updated) {
      if (cached_metas_.size() >= kMaxCachedMetas) {
        cached_metas_.erase(cached_metas_.begin());
      }
      cached_metas_.emplace_back(sk, sv);
    }
    if (queue_.size() >= max_queued_records_) {
      dropped_records_.fetch_add(1u, std::memory_order_relaxed);
      return;
    }
    queue_.push_back(std::move(frame));
  }
  cv_.notify_one();
}

void SlocdsRecorder::record_odom(
  double stamp_s, const Pose2 & odom_pose, double vx, double vy, double wz)
{
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(44u);
  append_le<double>(payload, finite_or_zero(stamp_s));
  append_le<double>(payload, finite_or_zero(odom_pose.x));
  append_le<double>(payload, finite_or_zero(odom_pose.y));
  append_le<double>(payload, finite_or_zero(odom_pose.theta));
  append_le<float>(payload, static_cast<float>(finite_or_zero(vx)));
  append_le<float>(payload, static_cast<float>(finite_or_zero(vy)));
  append_le<float>(payload, static_cast<float>(finite_or_zero(wz)));
  recorded_odoms_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(pack_frame(SlocRawRecordType::kOdom, 0u, payload));
}

void SlocdsRecorder::record_scan(
  double stamp_s, const Pose2 & odom_pose, const Scan & scan,
  bool have_odom, const std::vector<double> & rel_times_s)
{
  if (!recording_.load(std::memory_order_acquire) || scan.points.empty()) {
    return;
  }
  const std::size_t n = scan.points.size();
  const bool has_int = scan.hasIntensities();
  const bool has_rt = !rel_times_s.empty() && rel_times_s.size() == n;
  const bool has_ori = !scan.origins.empty() && scan.origins.size() == n;
  const bool has_sid = !scan.sensor_ids.empty() && scan.sensor_ids.size() == n;

  std::uint8_t flags = RawScanFlag::kNone;
  if (have_odom) {flags |= RawScanFlag::kHaveOdom;}
  if (has_int) {flags |= RawScanFlag::kHasIntensities;}
  if (has_rt) {flags |= RawScanFlag::kHasRelTimes;}
  if (has_ori) {flags |= RawScanFlag::kHasOrigins;}
  if (has_sid) {flags |= RawScanFlag::kHasSensorIds;}

  const std::size_t bytes_per_pt =
    8u + (has_int ? 4u : 0u) + (has_rt ? 4u : 0u) + (has_ori ? 8u : 0u) + (has_sid ? 1u : 0u);
  const std::size_t payload_bytes = 36u + n * bytes_per_pt;
  const std::size_t total_bytes = kRecordHeaderBytes + payload_bytes + kRecordCrcBytes;
  // 单次分配并直接指针写入帧头 + 载荷 + CRC32，消除逐点 _M_range_insert 与 pack_frame 二次拷贝
  std::vector<std::uint8_t> frame(total_bytes);
  std::uint8_t * ptr = frame.data();
  write_le<std::uint8_t>(ptr, static_cast<std::uint8_t>(SlocRawRecordType::kRawScan));
  write_le<std::uint8_t>(ptr, flags);
  write_le<std::uint16_t>(ptr, 0u);
  write_le<std::uint32_t>(ptr, static_cast<std::uint32_t>(payload_bytes));
  write_le<double>(ptr, finite_or_zero(stamp_s));
  write_le<double>(ptr, finite_or_zero(odom_pose.x));
  write_le<double>(ptr, finite_or_zero(odom_pose.y));
  write_le<double>(ptr, finite_or_zero(odom_pose.theta));
  write_le<std::uint32_t>(ptr, static_cast<std::uint32_t>(n));

  for (std::size_t i = 0; i < n; ++i) {
    write_le<float>(ptr, static_cast<float>(finite_or_zero(scan.points[i].x())));
    write_le<float>(ptr, static_cast<float>(finite_or_zero(scan.points[i].y())));
  }
  if (has_int) {
    for (std::size_t i = 0; i < n; ++i) {
      write_le<float>(ptr, finite_or_zero_f(scan.intensities[i]));
    }
  }
  if (has_rt) {
    for (std::size_t i = 0; i < n; ++i) {
      write_le<float>(ptr, static_cast<float>(finite_or_zero(rel_times_s[i])));
    }
  }
  if (has_ori) {
    for (std::size_t i = 0; i < n; ++i) {
      write_le<float>(ptr, static_cast<float>(finite_or_zero(scan.origins[i].x())));
      write_le<float>(ptr, static_cast<float>(finite_or_zero(scan.origins[i].y())));
    }
  }
  if (has_sid) {
    std::memcpy(ptr, scan.sensor_ids.data(), n);
    ptr += n;
  }
  const std::uint32_t crc = ieee_crc32(frame.data(), total_bytes - kRecordCrcBytes);
  write_le<std::uint32_t>(ptr, crc);
  recorded_scans_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(std::move(frame));
}

void SlocdsRecorder::record_imu(double stamp_s, double wz)
{
  if (!recording_.load(std::memory_order_acquire) || !std::isfinite(wz)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(16u);
  append_le<double>(payload, finite_or_zero(stamp_s));
  append_le<double>(payload, wz);
  recorded_imus_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(pack_frame(SlocRawRecordType::kImu, 0u, payload));
}

void SlocdsRecorder::record_mapper_result(const RecordedMapperResult & res)
{
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(105u);
  append_le<double>(payload, finite_or_zero(res.stamp_s));
  append_le<double>(payload, finite_or_zero(res.pose.x));
  append_le<double>(payload, finite_or_zero(res.pose.y));
  append_le<double>(payload, finite_or_zero(res.pose.theta));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.x));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.y));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.theta));
  append_le<float>(payload, finite_or_zero_f(res.match_score));
  append_le<float>(payload, finite_or_zero_f(res.match_inlier_ratio));
  append_le<float>(payload, finite_or_zero_f(res.known_overlap_ratio));
  append_le<float>(payload, finite_or_zero_f(res.match_cpu_ms));
  append_le<float>(payload, finite_or_zero_f(res.gyro_bias));
  append_le<std::int32_t>(payload, res.keyframe_id);
  append_le<std::uint32_t>(payload, res.num_keyframes);
  append_le<std::uint32_t>(payload, res.num_finished_submaps);
  append_le<std::uint32_t>(payload, res.num_loop_closures);
  append_le<std::uint32_t>(payload, res.new_loop_closures);
  append_le<std::uint32_t>(payload, res.consecutive_match_failures);
  append_le<std::uint32_t>(payload, res.fault_flags);
  std::uint8_t bflags = 0u;
  if (res.keyframe_inserted) {bflags |= (1u << 0);}
  if (res.match_accepted) {bflags |= (1u << 1);}
  if (res.map_write_allowed) {bflags |= (1u << 2);}
  append_le<std::uint8_t>(payload, bflags);
  recorded_results_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(pack_frame(SlocRawRecordType::kMapperResult, 0u, payload));
}

void SlocdsRecorder::record_localizer_result(const RecordedLocalizerResult & res)
{
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(111u);
  append_le<double>(payload, finite_or_zero(res.stamp_s));
  append_le<double>(payload, finite_or_zero(res.pose.x));
  append_le<double>(payload, finite_or_zero(res.pose.y));
  append_le<double>(payload, finite_or_zero(res.pose.theta));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.x));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.y));
  append_le<double>(payload, finite_or_zero(res.map_to_odom.theta));
  append_le<float>(payload, finite_or_zero_f(res.score));
  append_le<float>(payload, finite_or_zero_f(res.inlier_ratio));
  append_le<float>(payload, finite_or_zero_f(res.raw_score));
  append_le<float>(payload, finite_or_zero_f(res.raw_inlier));
  append_le<float>(payload, finite_or_zero_f(res.wall_visibility));
  append_le<float>(payload, finite_or_zero_f(res.frontier_visibility));
  append_le<float>(payload, finite_or_zero_f(res.short_ratio));
  append_le<float>(payload, finite_or_zero_f(res.frontier_ratio));
  append_le<float>(payload, finite_or_zero_f(res.mahal_dist));
  append_le<float>(payload, finite_or_zero_f(res.match_cpu_ms));
  append_le<float>(payload, finite_or_zero_f(res.gyro_bias));
  append_le<std::int32_t>(payload, res.reject_streak);
  append_le<std::uint32_t>(payload, res.reject_flags);
  append_le<std::uint8_t>(payload, res.state);
  std::uint16_t bflags = 0u;
  if (res.accepted) {bflags |= (1u << 0);}
  if (res.fine_on) {bflags |= (1u << 1);}
  if (res.odom_jump) {bflags |= (1u << 2);}
  if (res.kidnap_triggered) {bflags |= (1u << 3);}
  if (res.ekf_solve_failed) {bflags |= (1u << 4);}
  if (res.ekf_update_clamped) {bflags |= (1u << 5);}
  if (res.gyro_bias_saturated) {bflags |= (1u << 6);}
  if (res.global_timeout_lost) {bflags |= (1u << 7);}
  append_le<std::uint16_t>(payload, bflags);
  recorded_results_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(pack_frame(SlocRawRecordType::kLocalizerResult, 0u, payload));
}

void SlocdsRecorder::record_fault(const FaultEvent & ev)
{
  if (!recording_.load(std::memory_order_acquire) || ev.code == FaultCode::kNone) {
    return;
  }
  const std::string msg = sanitize_single_line(ev.detail.data());
  std::vector<std::uint8_t> payload;
  payload.reserve(32u + msg.size());
  append_le<double>(payload, finite_or_zero(ev.stamp_s));
  append_le<std::uint8_t>(payload, static_cast<std::uint8_t>(ev.source));
  append_le<std::uint8_t>(payload, static_cast<std::uint8_t>(ev.severity));
  append_le<std::uint16_t>(payload, static_cast<std::uint16_t>(ev.code));
  append_le<double>(payload, finite_or_zero(ev.value1));
  append_le<double>(payload, finite_or_zero(ev.value2));
  append_str(payload, msg);
  recorded_faults_.fetch_add(1u, std::memory_order_relaxed);
  enqueue_frame(pack_frame(SlocRawRecordType::kFault, 0u, payload));
}

void SlocdsRecorder::record_sys_stat(const RecordedSysStat & st)
{
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(112u);
  append_le<double>(payload, finite_or_zero(st.stamp_s));
  append_le<float>(payload, finite_or_zero_f(st.rss_mb));
  append_le<float>(payload, finite_or_zero_f(st.match_cpu_ms));
  append_le<float>(payload, finite_or_zero_f(st.worker_cpu_ms));
  append_le<std::uint32_t>(payload, st.queue_depth);
  append_le<std::uint64_t>(payload, st.recorder_dropped);
  append_le<std::uint64_t>(payload, st.worker_dropped);
  append_le<std::uint64_t>(payload, st.total_faults);
  // 扩展 64 字节整机健康与资源治理负载
  std::uint8_t vflags = 0u;
  if (st.temp_valid) {vflags |= 1u << 0;}
  if (st.cpu_freq_valid) {vflags |= 1u << 1;}
  if (st.disk_valid) {vflags |= 1u << 2;}
  append_le<float>(payload, finite_or_zero_f(st.system_cpu_pct));
  append_le<float>(payload, finite_or_zero_f(st.max_temp_c));
  append_le<std::uint8_t>(payload, st.governor_state);
  append_le<std::uint8_t>(payload, st.shed_level);
  append_le<std::uint8_t>(payload, vflags);
  append_le<std::uint8_t>(payload, 0u);
  append_le<float>(payload, finite_or_zero_f(st.iowait_pct));
  append_le<float>(payload, finite_or_zero_f(st.cpu_freq_ratio));
  append_le<float>(payload, finite_or_zero_f(st.psi_cpu_some10));
  append_le<float>(payload, finite_or_zero_f(st.psi_mem_some10));
  append_le<float>(payload, finite_or_zero_f(st.psi_io_some10));
  append_le<float>(payload, finite_or_zero_f(st.mem_available_mb));
  append_le<float>(payload, finite_or_zero_f(st.swap_used_mb));
  append_le<float>(payload, finite_or_zero_f(st.disk_free_mb));
  append_le<float>(payload, finite_or_zero_f(st.loadavg_1m));
  append_le<float>(payload, finite_or_zero_f(st.wakeup_jitter_ms));
  append_le<float>(payload, finite_or_zero_f(st.clock_jump_ms));
  append_le<std::uint32_t>(payload, st.d_state_count);
  append_le<std::uint32_t>(payload, st.pgmajfault_delta);
  enqueue_frame(pack_frame(SlocRawRecordType::kSysStat, 1u, payload));
}

void SlocdsRecorder::record_sys_proc_snapshot(const gov::SystemProcessSnapshot & snap)
{
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<std::uint8_t> payload;
  payload.reserve(512u);
  append_le<double>(payload, finite_or_zero(snap.stamp_s));
  append_str(payload, snap.trigger_reason.substr(0, 64u));
  const auto & h = snap.health;
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.system_cpu_pct)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.iowait_pct)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.max_temp_c)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.cpu_freq_ratio)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.psi_cpu_some10)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.psi_mem_some10)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.psi_io_some10)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.mem_total_mb)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.mem_available_mb)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.swap_used_mb)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.loadavg_1m)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.disk_free_mb)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.wakeup_jitter_ms)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.clock_jump_ms)));
  append_le<float>(payload, finite_or_zero_f(static_cast<float>(h.scan_dt_max_ms)));
  append_le<std::uint32_t>(payload, h.d_state_count);
  append_le<std::uint32_t>(
    payload, static_cast<std::uint32_t>(std::min<std::uint64_t>(h.pgmajfault_delta, 0xFFFFFFFFu)));
  std::uint8_t vflags = 0u;
  if (h.temp_valid) {vflags |= 1u << 0;}
  if (h.cpu_freq_valid) {vflags |= 1u << 1;}
  if (h.disk_valid) {vflags |= 1u << 2;}
  append_le<std::uint8_t>(payload, vflags);

  auto write_proc_vec = [&](const std::vector<gov::ExternalProcEntry> & vec) {
      const std::uint16_t cnt = static_cast<std::uint16_t>(
        std::min<std::size_t>(vec.size(), 32u));
      append_le<std::uint16_t>(payload, cnt);
      for (std::uint16_t i = 0; i < cnt; ++i) {
        const auto & e = vec[i];
        append_le<std::int32_t>(payload, static_cast<std::int32_t>(e.pid));
        append_le<std::int32_t>(payload, static_cast<std::int32_t>(e.tid));
        append_le<float>(payload, finite_or_zero_f(static_cast<float>(e.cpu_pct)));
        append_le<float>(payload, finite_or_zero_f(static_cast<float>(e.rss_mb)));
        append_le<std::uint8_t>(payload, static_cast<std::uint8_t>(e.state));
        append_str(payload, e.comm.substr(0, 64u));
        append_str(payload, e.cmdline.substr(0, 128u));
      }
    };
  write_proc_vec(snap.top_cpu);
  write_proc_vec(snap.top_mem);
  enqueue_frame(pack_frame(SlocRawRecordType::kSysProcSnapshot, 0u, payload));
}

bool SlocdsRecorder::rotate_files(
  const std::string & path,
  std::size_t max_rotated_files,
  bool compress_rotated,
  std::vector<std::pair<std::string, std::string>> & metas)
{
  std::error_code ec;
  if (max_rotated_files <= 1u) {
    std::filesystem::remove(path, ec);
  } else {
    const std::string oldest = path + "." + std::to_string(max_rotated_files - 1u);
    std::filesystem::remove(oldest, ec);
    std::filesystem::remove(oldest + ".gz", ec);
    for (std::size_t idx = max_rotated_files - 1u; idx >= 2u; --idx) {
      const std::string src = path + "." + std::to_string(idx - 1u);
      const std::string dst = path + "." + std::to_string(idx);
      if (std::filesystem::exists(src, ec)) {
        std::filesystem::rename(src, dst, ec);
      }
      if (std::filesystem::exists(src + ".gz", ec)) {
        std::filesystem::rename(src + ".gz", dst + ".gz", ec);
      }
    }
    if (std::filesystem::exists(path, ec)) {
      const std::string seg1 = path + ".1";
      std::filesystem::rename(path, seg1, ec);
#ifdef SLOC_HAS_ZLIB
      if (compress_rotated && !ec) {
        (void)compress_file_to_gz(seg1, seg1 + ".gz");
      }
#else
      (void)compress_rotated;
#endif
    }
  }
  std::ofstream fresh(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!fresh.is_open()) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  const std::vector<std::uint8_t> header = build_file_header();
  fresh.write(
    reinterpret_cast<const char *>(header.data()),
    static_cast<std::streamsize>(header.size()));
  for (const auto & kv : metas) {
    const std::vector<std::uint8_t> mf = encode_meta_frame(kv.first, kv.second);
    fresh.write(
      reinterpret_cast<const char *>(mf.data()),
      static_cast<std::streamsize>(mf.size()));
  }
  fresh.flush();
  if (!fresh.good()) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return false;
  }
  rotations_.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

void SlocdsRecorder::writer_loop(
  std::string path,
  std::size_t max_file_bytes,
  std::size_t max_rotated_files,
  bool compress_rotated)
{
  set_current_thread_name("sloc_rec");
  std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::app);
  if (!ofs.is_open()) {
    write_errors_.fetch_add(1u, std::memory_order_relaxed);
    return;
  }
  const auto init_pos = ofs.tellp();
  std::size_t current_file_bytes =
    (init_pos >= 0) ? static_cast<std::size_t>(init_pos) : 0u;
  std::size_t since_flush = 0u;
  while (true) {
    std::deque<std::vector<std::uint8_t>> batch;
    {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_.wait(
        lk, [&]() {
          return stop_requested_.load(std::memory_order_acquire) || !queue_.empty();
        });
      batch.swap(queue_);
    }
    for (const auto & frame : batch) {
      if (max_file_bytes > 0u && current_file_bytes > 0u &&
        current_file_bytes + frame.size() > max_file_bytes)
      {
        ofs.flush();
        ofs.close();
        fsync_path_best_effort(path);
        std::vector<std::pair<std::string, std::string>> metas_copy;
        {
          std::lock_guard<std::mutex> lk(mtx_);
          metas_copy = cached_metas_;
        }
        if (!rotate_files(path, max_rotated_files, compress_rotated, metas_copy)) {
          return;
        }
        ofs.open(path, std::ios::out | std::ios::binary | std::ios::app);
        if (!ofs.is_open()) {
          write_errors_.fetch_add(1u, std::memory_order_relaxed);
          return;
        }
        const auto rot_pos = ofs.tellp();
        current_file_bytes =
          (rot_pos >= 0) ? static_cast<std::size_t>(rot_pos) : 0u;
        since_flush = 0u;
      }
      ofs.write(
        reinterpret_cast<const char *>(frame.data()),
        static_cast<std::streamsize>(frame.size()));
      if (!ofs.good()) {
        write_errors_.fetch_add(1u, std::memory_order_relaxed);
      } else {
        bytes_written_.fetch_add(frame.size(), std::memory_order_relaxed);
        current_file_bytes += frame.size();
      }
      if (++since_flush >= 32u) {
        ofs.flush();
        since_flush = 0u;
      }
    }
    if (stop_requested_.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mtx_);
      if (queue_.empty()) {
        break;
      }
    }
  }
  ofs.flush();
  ofs.close();
  fsync_path_best_effort(path);
}

}  // namespace sloc
