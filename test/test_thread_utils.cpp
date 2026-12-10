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

#if defined(__linux__)
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>

#include "gtest/gtest.h"
#include "scan_slam/common/systemd_notify.hpp"
#include "scan_slam/common/thread_utils.hpp"

using namespace sloc;  // NOLINT

TEST(ThreadUtilsTest, SetGetAndTruncateThreadName)
{
  std::string observed_short;
  std::string observed_trunc;

  std::thread t([&]() {
      EXPECT_TRUE(set_current_thread_name("sloc_global"));
      observed_short = get_current_thread_name();

      EXPECT_TRUE(set_current_thread_name("very_long_thread_name_exceeding_15"));
      observed_trunc = get_current_thread_name();
    });
  t.join();

#if defined(__linux__)
  EXPECT_EQ(observed_short, "sloc_global");
  EXPECT_EQ(observed_trunc.size(), kMaxOsThreadNameLen);
  EXPECT_EQ(observed_trunc, "very_long_threa");
#endif
}

TEST(ThreadUtilsTest, ScopedThreadNameRestoresNestedNames)
{
  std::string outer_name;
  std::string inner_name;
  std::string restored_outer;
  std::string restored_base;

  std::thread t([&]() {
      EXPECT_TRUE(set_current_thread_name("base_worker"));
      {
        ScopedThreadName s1("smap_match");
        outer_name = get_current_thread_name();
        {
          ScopedThreadName s2("smap_mapbuild");
          inner_name = get_current_thread_name();
        }
        restored_outer = get_current_thread_name();
      }
      restored_base = get_current_thread_name();
    });
  t.join();

#if defined(__linux__)
  EXPECT_EQ(outer_name, "smap_match");
  EXPECT_EQ(inner_name, "smap_mapbuild");
  EXPECT_EQ(restored_outer, "smap_match");
  EXPECT_EQ(restored_base, "base_worker");
#endif
}

TEST(ThreadUtilsTest, ThreadCpuTimerExcludesSleepAndMeasuresWork)
{
  ThreadCpuTimer sleep_timer;
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const double sleep_cpu_ms = sleep_timer.elapsed_ms();

  ThreadCpuTimer work_timer;
  double acc = 0.0;
  for (int i = 1; i <= 200000; ++i) {
    acc += std::sin(static_cast<double>(i) * 1e-4);
  }
  const volatile double sink = acc;
  (void)sink;
  const double work_cpu_ms = work_timer.elapsed_ms();

#if defined(__linux__)
  // 20ms 睡眠几乎不消耗线程 CPU 时间，而真实浮点计算应有可观测 CPU 耗时
  EXPECT_LT(sleep_cpu_ms, 10.0);
  EXPECT_GT(work_cpu_ms, 0.0);
#else
  EXPECT_GE(sleep_cpu_ms, 0.0);
  EXPECT_GE(work_cpu_ms, 0.0);
#endif
}

TEST(ThreadUtilsTest, SystemdNotifySendsDatagramsToUnixSocket)
{
  EXPECT_FALSE(sd_notify_state("", "/tmp/nonexistent_sd_notify.sock"));
  EXPECT_FALSE(sd_notify_ready(""));

#if defined(__linux__)
  const std::string sock_path =
    "/tmp/sloc_test_sd_notify_" + std::to_string(::getpid()) + ".sock";
  ::unlink(sock_path.c_str());

  const int srv = ::socket(AF_UNIX, SOCK_DGRAM, 0);
  ASSERT_GE(srv, 0);
  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
  ASSERT_EQ(
    ::bind(srv, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)), 0);

  auto recv_msg = [srv]() -> std::string {
      char buf[64] = {0};
      const ssize_t n = ::recv(srv, buf, sizeof(buf) - 1, 0);
      return (n > 0) ? std::string(buf, static_cast<std::size_t>(n)) : std::string{};
    };

  EXPECT_TRUE(sd_notify_ready(sock_path.c_str()));
  EXPECT_EQ(recv_msg(), "READY=1");

  EXPECT_TRUE(sd_notify_watchdog(sock_path.c_str()));
  EXPECT_EQ(recv_msg(), "WATCHDOG=1");

  EXPECT_TRUE(sd_notify_stopping(sock_path.c_str()));
  EXPECT_EQ(recv_msg(), "STOPPING=1");

  ::close(srv);
  ::unlink(sock_path.c_str());
#endif
}

TEST(ThreadUtilsTest, RealtimeHardeningGracefulHandling)
{
  std::string err;
  EXPECT_FALSE(set_current_thread_sched_fifo(0, &err));
  EXPECT_FALSE(err.empty());

  err.clear();
  EXPECT_FALSE(set_current_thread_sched_fifo(-5, &err));
  EXPECT_FALSE(err.empty());

  // 在无 CAP_IPC_LOCK 的容器或 CI 环境中可能返回 false，但绝不应崩溃且应填充错误原因
  err.clear();
  const bool locked = lock_process_memory(&err);
  if (!locked) {
    EXPECT_FALSE(err.empty());
  }
}
