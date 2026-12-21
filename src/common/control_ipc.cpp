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

#include "scan_slam/common/control_ipc.hpp"

#ifdef __unix__
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <utility>

#include "scan_slam/common/thread_utils.hpp"

namespace sloc {

namespace {

bool find_json_value_start(const std::string& json, const std::string& key, std::size_t& pos) {
  const std::string needle = "\"" + key + "\"";
  std::size_t idx = json.find(needle);
  while (idx != std::string::npos) {
    std::size_t p = idx + needle.size();
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) {
      ++p;
    }
    if (p < json.size() && json[p] == ':') {
      ++p;
      while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) {
        ++p;
      }
      if (p < json.size()) {
        pos = p;
        return true;
      }
    }
    idx = json.find(needle, idx + 1u);
  }
  return false;
}

}  // namespace

bool json_get_string(const std::string& json, const std::string& key, std::string& out) {
  std::size_t p = 0u;
  if (!find_json_value_start(json, key, p) || json[p] != '"') {
    return false;
  }
  ++p;
  std::string res;
  while (p < json.size()) {
    const char ch = json[p++];
    if (ch == '\\' && p < json.size()) {
      const char esc = json[p++];
      if (esc == 'n') {
        res.push_back('\n');
      } else if (esc == 't') {
        res.push_back('\t');
      } else {
        res.push_back(esc);
      }
    } else if (ch == '"') {
      out = std::move(res);
      return true;
    } else {
      res.push_back(ch);
    }
  }
  return false;
}

bool json_get_double(const std::string& json, const std::string& key, double& out) {
  std::size_t p = 0u;
  if (!find_json_value_start(json, key, p)) {
    return false;
  }
  char* endptr = nullptr;
  const double v = std::strtod(json.c_str() + p, &endptr);
  if (endptr == json.c_str() + p || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

bool json_get_int(const std::string& json, const std::string& key, int& out) {
  double v = 0.0;
  if (!json_get_double(json, key, v)) {
    return false;
  }
  out = static_cast<int>(std::llround(v));
  return true;
}

bool json_get_bool(const std::string& json, const std::string& key, bool& out) {
  std::size_t p = 0u;
  if (!find_json_value_start(json, key, p)) {
    return false;
  }
  if (json.compare(p, 4u, "true") == 0) {
    out = true;
    return true;
  }
  if (json.compare(p, 5u, "false") == 0) {
    out = false;
    return true;
  }
  return false;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8u);
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (ch == '\t') {
      out += "\\t";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

ControlIpcServer::~ControlIpcServer() {
  stop();
}

bool ControlIpcServer::start(const std::string& socket_path, HandlerFn handler, std::string& err) {
  if (socket_path.empty() || !handler) {
    err = "ControlIpcServer::start: empty socket_path or handler";
    return false;
  }
  std::lock_guard<std::mutex> life_lk(lifecycle_mtx_);
  stop_locked();

#ifdef __unix__
  if (socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
    err = "ControlIpcServer::start: socket_path too long";
    return false;
  }
  int sock_type = SOCK_STREAM;
#ifdef SOCK_NONBLOCK
  sock_type |= SOCK_NONBLOCK;
#endif
#ifdef SOCK_CLOEXEC
  sock_type |= SOCK_CLOEXEC;
#endif
  const int fd = ::socket(AF_UNIX, sock_type, 0);
  if (fd < 0) {
    err = "ControlIpcServer::start: socket() failed";
    return false;
  }
  ::unlink(socket_path.c_str());

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1u);
  if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
    err = "ControlIpcServer::start: bind() failed on " + socket_path;
    ::close(fd);
    return false;
  }
  // 限制本机 UDS 控制面仅当前用户可读写，避免同机其他账户误操作
  (void)::chmod(socket_path.c_str(), 0600);
  if (::listen(fd, 8) < 0) {
    err = "ControlIpcServer::start: listen() failed";
    ::close(fd);
    ::unlink(socket_path.c_str());
    return false;
  }

  socket_path_ = socket_path;
  handler_ = std::move(handler);
  listen_fd_ = fd;
  stop_requested_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  server_thread_ = std::thread(&ControlIpcServer::serve_loop, this);
  return true;
#else
  err = "ControlIpcServer::start: Unix domain sockets not supported on this platform";
  return false;
#endif
}

void ControlIpcServer::stop() {
  if (server_tid_.load(std::memory_order_acquire) == std::this_thread::get_id()) {
    stop_requested_.store(true, std::memory_order_release);
    return;
  }
  std::lock_guard<std::mutex> life_lk(lifecycle_mtx_);
  stop_locked();
}

void ControlIpcServer::stop_locked() {
  stop_requested_.store(true, std::memory_order_release);
  if (server_thread_.joinable()) {
    if (server_thread_.get_id() == std::this_thread::get_id()) {
      return;
    }
    server_thread_.join();
    server_tid_.store(std::thread::id{}, std::memory_order_release);
  }
  running_.store(false, std::memory_order_release);
#ifdef __unix__
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (!socket_path_.empty()) {
    ::unlink(socket_path_.c_str());
    socket_path_.clear();
  }
#endif
}

void ControlIpcServer::serve_loop() {
#ifdef __unix__
  server_tid_.store(std::this_thread::get_id(), std::memory_order_release);
  const ScopedThreadName scoped_name("sloc_ipc");
  constexpr int kPollSliceMs = 50;
  constexpr std::size_t kMaxReqBytes = 65536u;
  while (!stop_requested_.load(std::memory_order_acquire)) {
    pollfd pfd{};
    pfd.fd = listen_fd_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, kPollSliceMs);
    if (pr <= 0 || (pfd.revents & POLLIN) == 0) {
      continue;
    }
#if defined(__linux__) && defined(SOCK_CLOEXEC) && defined(SOCK_NONBLOCK)
    const int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
#else
    const int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd >= 0) {
      const int flags = ::fcntl(cfd, F_GETFL, 0);
      if (flags >= 0) {
        (void)::fcntl(cfd, F_SETFL, flags | O_NONBLOCK);
      }
    }
#endif
    if (cfd < 0) {
      continue;
    }

    const int timeout_ms = io_timeout_ms_.load(std::memory_order_acquire);
    const auto read_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::string req;
    req.reserve(512u);
    char buf[1024];
    bool got_newline = false;
    bool timed_out = false;
    bool too_large = false;
    while (!stop_requested_.load(std::memory_order_acquire)) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= read_deadline) {
        timed_out = true;
        break;
      }
      const int rem_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(read_deadline - now).count());
      pollfd cpfd{};
      cpfd.fd = cfd;
      cpfd.events = POLLIN;
      const int cr = ::poll(&cpfd, 1, std::max(1, std::min(kPollSliceMs, rem_ms)));
      if (cr < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (cr == 0) {
        continue;
      }
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
          continue;
        }
        break;
      }
      if (n == 0) {
        break;
      }
      req.append(buf, static_cast<std::size_t>(n));
      const std::size_t nl = req.find('\n');
      if (nl != std::string::npos) {
        req.resize(nl);
        got_newline = true;
        break;
      }
      if (req.size() > kMaxReqBytes) {
        too_large = true;
        break;
      }
    }

    if (stop_requested_.load(std::memory_order_acquire)) {
      ::close(cfd);
      break;
    }

    std::string resp = "{\"ok\":false,\"error\":\"empty request\"}";
    if (too_large) {
      resp = "{\"ok\":false,\"error\":\"request too large\"}";
    } else if (timed_out && !got_newline) {
      resp = "{\"ok\":false,\"error\":\"request timeout\"}";
    } else if (!req.empty() && handler_) {
      try {
        resp = handler_(req);
      } catch (const std::exception& ex) {
        resp = std::string("{\"ok\":false,\"error\":\"handler exception: ") +
               json_escape(ex.what()) + "\"}";
      } catch (...) {
        resp = "{\"ok\":false,\"error\":\"unknown handler exception\"}";
      }
    }
    resp.push_back('\n');

    const auto write_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::size_t sent = 0u;
    while (sent < resp.size() && !stop_requested_.load(std::memory_order_acquire)) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= write_deadline) {
        break;
      }
      const int rem_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(write_deadline - now).count());
      pollfd cpfd{};
      cpfd.fd = cfd;
      cpfd.events = POLLOUT;
      const int cr = ::poll(&cpfd, 1, std::max(1, std::min(kPollSliceMs, rem_ms)));
      if (cr < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (cr == 0) {
        continue;
      }
      const ssize_t n = ::send(cfd, resp.data() + sent, resp.size() - sent, MSG_NOSIGNAL);
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
          continue;
        }
        break;
      }
      if (n == 0) {
        break;
      }
      sent += static_cast<std::size_t>(n);
    }
    ::close(cfd);
  }
#endif
}

}  // namespace sloc
