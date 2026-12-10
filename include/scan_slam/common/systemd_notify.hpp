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
// systemd_notify.hpp —— 零外部依赖的轻量 POSIX sd_notify 客户端
//
// 直接通过 AF_UNIX / SOCK_DGRAM 向 NOTIFY_SOCKET（支持文件路径与 @ 抽象命名空间）
// 发送 READY=1 / WATCHDOG=1 / STOPPING=1 报文，无需链接 libsystemd。
// ============================================================================
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string_view>

#if defined(__linux__)
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace sloc
{

// 向 systemd NOTIFY_SOCKET 发送状态报文；未配置 NOTIFY_SOCKET 时静默返回 false
inline bool sd_notify_state(
  std::string_view state,
  const char * socket_override = nullptr)
{
  if (state.empty()) {
    return false;
  }
#if defined(__linux__)
  const char * sock_env = (socket_override != nullptr) ?
    socket_override : std::getenv("NOTIFY_SOCKET");
  if (sock_env == nullptr || sock_env[0] == '\0') {
    return false;
  }
  const std::size_t path_len = std::strlen(sock_env);
  if (path_len < 2u || (sock_env[0] != '/' && sock_env[0] != '@')) {
    return false;
  }

  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  if (path_len >= sizeof(addr.sun_path)) {
    return false;
  }
  std::memcpy(addr.sun_path, sock_env, path_len);
  socklen_t addr_len = 0;
  if (sock_env[0] == '@') {
    addr.sun_path[0] = '\0';
    addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + path_len);
  } else {
    addr.sun_path[path_len] = '\0';
    addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + path_len + 1u);
  }

  const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  if (fd < 0) {
    return false;
  }
  const ssize_t sent = ::sendto(
    fd, state.data(), state.size(), MSG_NOSIGNAL,
    reinterpret_cast<const struct sockaddr *>(&addr), addr_len);
  ::close(fd);
  return sent == static_cast<ssize_t>(state.size());
#else
  (void)socket_override;
  return false;
#endif
}

inline bool sd_notify_ready(const char * socket_override = nullptr)
{
  return sd_notify_state("READY=1", socket_override);
}

inline bool sd_notify_watchdog(const char * socket_override = nullptr)
{
  return sd_notify_state("WATCHDOG=1", socket_override);
}

inline bool sd_notify_stopping(const char * socket_override = nullptr)
{
  return sd_notify_state("STOPPING=1", socket_override);
}

}  // namespace sloc
