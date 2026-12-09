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
// ============================================================================
// 编译期版本与构建指纹（SemVer + Git 分支 + 短 commit + 脏状态 + 编译指纹）
//
// 二进制内置可检索标识：
//   strings <binary> | grep scan_slam_build
//   -> @(#)scan_slam_build: version=1.0.0-rc.1 branch=main commit=<git7> ...
// ============================================================================

namespace sloc
{

// 语义版本号（如 "1.0.0-rc.1" 或 "1.0.0"）
const char * semver_string();

// Git 分支名（分离头/Tag 构建时回退为 Tag 或 "detached"，无 Git 为 "nogit"）
const char * git_branch_string();

// Git 短提交号（7 位，非 Git 目录时为 "nogit"）
const char * git_commit_string();

// 若存在本地未提交改动，返回 7 位改动内容短哈希；干净工作区返回 ""
const char * dirty_hash_string();

// 完整版本串（如 "1.0.0-rc.1+main.53f2586" 或 "...dirty.a1b2c3d"）
const char * version_string();

// 构建类型（如 "Release"、"RelWithDebInfo"、"Debug"）
const char * build_type_string();

// 目标架构（如 "x86_64"、"aarch64"）
const char * target_arch_string();

// 编译器标识与版本（如 "GNU-13.3.0"）
const char * compiler_string();

// 确定性构建时间（Git commit ISO-8601 时间或 SOURCE_DATE_EPOCH）
const char * build_date_string();

// 数据/协议格式版本汇总（如 "ssmap:3,slocds:1,sbb:3,sloi:1"）
const char * schema_versions_string();

// 供 strings | grep scan_slam_build 检索的完整嵌入标识串
const char * version_banner();

bool is_dirty_build();

}  // namespace sloc
