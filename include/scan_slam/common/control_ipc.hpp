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
// ControlIpcServer —— 零第三方依赖本机 Unix Domain Socket (JSON-Line) 旁路控制面
//
// 面向旧系统通过薄 bridge 接入 scan_slam 的场景：
//   · 数据面（/scan, /odom, /imu, pose）继续走原有 bridge，旧系统零改造；
//   · 控制面与调试面通过本机 UDS 独立收发单行 JSON 指令（状态查询、热调参数、
//     切出/热挂载 2cm 补丁图、启停 .slocds 录制、重定位/存图）；
//   · 无请求时 poll() 休眠 0% CPU，默认不启用零开销。
// ============================================================================
#include <atomic>
#include <functional>
#include <string>
#include <mutex>
#include <thread>

namespace sloc
{

// 极简零依赖 JSON 字段解析与转义工具（供旁路控制面单行 JSON 协议使用）
bool json_get_string(const std::string & json, const std::string & key, std::string & out);
bool json_get_double(const std::string & json, const std::string & key, double & out);
bool json_get_int(const std::string & json, const std::string & key, int & out);
bool json_get_bool(const std::string & json, const std::string & key, bool & out);
std::string json_escape(const std::string & s);

class ControlIpcServer
{
public:
  using HandlerFn = std::function<std::string(const std::string & req_json)>;

  ControlIpcServer() = default;
  ~ControlIpcServer();

  ControlIpcServer(const ControlIpcServer &) = delete;
  ControlIpcServer & operator=(const ControlIpcServer &) = delete;

  bool start(const std::string & socket_path, HandlerFn handler, std::string & err);
  void stop();

  void set_io_timeout_ms(int timeout_ms)
  {
    io_timeout_ms_.store(timeout_ms < 50 ? 50 : timeout_ms, std::memory_order_release);
  }
  int io_timeout_ms() const {return io_timeout_ms_.load(std::memory_order_acquire);}

  bool running() const {return running_.load(std::memory_order_acquire);}
  const std::string & socket_path() const {return socket_path_;}

private:
  void stop_locked();
  void serve_loop();

  mutable std::mutex lifecycle_mtx_;
  std::string socket_path_;
  HandlerFn handler_;
  int listen_fd_{-1};
  std::atomic<int> io_timeout_ms_{2000};
  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<std::thread::id> server_tid_{};
  std::thread server_thread_;
};

}  // namespace sloc
