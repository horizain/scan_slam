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

#pragma once

#include "rclcpp/qos.hpp"
#include "rclcpp/version.h"

namespace sloc
{

inline auto service_qos()
{
#if RCLCPP_VERSION_MAJOR == 16
  // Humble 的 LifecycleNode::create_service 接受 rmw_qos_profile_t。
  return rmw_qos_profile_services_default;
#else
  return rclcpp::ServicesQoS();
#endif
}

}  // namespace sloc
