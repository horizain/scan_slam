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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>

namespace sloc
{

inline std::uint32_t ssmap_fnv1a(std::uint32_t hash, const void * data, std::size_t n)
{
  const auto * bytes = static_cast<const std::uint8_t *>(data);
  for (std::size_t i = 0; i < n; ++i) {
    hash ^= static_cast<std::uint32_t>(bytes[i]);
    hash *= 16777619u;
  }
  return hash;
}

// 在根据文件头分配子图和节点前校验文件，避免断电或介质错误导致错误的大尺寸分配。
inline bool check_ssmap_checksum(std::istream & in)
{
  constexpr std::streamoff kChecksumSize = sizeof(std::uint32_t);
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size < 8 + kChecksumSize) {return false;}
  in.seekg(0);
  std::array<char, 16384> buf;
  std::uint32_t hash = 2166136261u;
  std::streamoff remaining = size - kChecksumSize;
  while (remaining > 0) {
    const auto n = std::min<std::streamoff>(remaining, buf.size());
    if (!in.read(buf.data(), n)) {return false;}
    hash = ssmap_fnv1a(hash, buf.data(), static_cast<std::size_t>(n));
    remaining -= n;
  }
  std::uint32_t stored = 0u;
  if (!in.read(reinterpret_cast<char *>(&stored), kChecksumSize) || stored != hash) {
    return false;
  }
  return static_cast<bool>(in.seekg(0));
}

}  // namespace sloc
