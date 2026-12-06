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

#pragma once
// ============================================================================
// ssmap_rle —— 轻量无损 PackBits 字节游程编码（专为 .ssmap v3 栅格/TSDF 压缩）
//
// 编码格式（每段控制字节 ctrl 为 int8_t）：
//   · ctrl >= 0：后跟 (ctrl + 1) 个原始字节（1..128 字节）；
//   · ctrl <  0：重复下一单个字节 (-ctrl + 1) 次（2..129 次，ctrl == -128 保留）。
// ============================================================================
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sloc
{

inline std::vector<std::uint8_t> rle_encode_bytes(
  const std::uint8_t * data, std::size_t len)
{
  std::vector<std::uint8_t> out;
  if (data == nullptr || len == 0u) {
    return out;
  }
  out.reserve(len / 3u + 16u);
  std::size_t i = 0u;
  while (i < len) {
    // 检查连续相同字节游程（至少 3 字节才启用游程，避免短重复抖动）
    std::size_t run = 1u;
    while (i + run < len && run < 128u && data[i + run] == data[i]) {
      ++run;
    }
    if (run >= 3u) {
      const int ctrl = -(static_cast<int>(run) - 1);
      out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(ctrl)));
      out.push_back(data[i]);
      i += run;
    } else {
      const std::size_t lit_start = i;
      std::size_t lit_len = 0u;
      while (i < len && lit_len < 128u) {
        if (i + 2u < len && data[i] == data[i + 1u] && data[i] == data[i + 2u]) {
          break;
        }
        ++i;
        ++lit_len;
      }
      out.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(lit_len - 1u)));
      out.insert(out.end(), data + lit_start, data + lit_start + lit_len);
    }
  }
  return out;
}

inline bool rle_decode_bytes(
  const std::uint8_t * enc, std::size_t enc_len,
  std::size_t expected_out_len, std::vector<std::uint8_t> & out)
{
  out.clear();
  out.reserve(expected_out_len);
  std::size_t i = 0u;
  while (i < enc_len) {
    const std::int8_t ctrl = static_cast<std::int8_t>(enc[i++]);
    if (ctrl == -128) {
      return false;
    }
    if (ctrl >= 0) {
      const std::size_t count = static_cast<std::size_t>(ctrl) + 1u;
      if (i + count > enc_len || out.size() + count > expected_out_len) {
        return false;
      }
      out.insert(out.end(), enc + i, enc + i + count);
      i += count;
    } else {
      const std::size_t count = static_cast<std::size_t>(-static_cast<int>(ctrl)) + 1u;
      if (i >= enc_len || out.size() + count > expected_out_len) {
        return false;
      }
      out.insert(out.end(), count, enc[i++]);
    }
  }
  return out.size() == expected_out_len;
}

}  // namespace sloc
