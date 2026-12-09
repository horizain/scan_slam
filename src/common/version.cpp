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

#include "scan_slam/common/version.hpp"

#include "scan_slam/version_info.hpp"

#if defined(__GNUC__) || defined(__clang__)
#  if defined(__has_attribute)
#    if __has_attribute(retain)
#      define SLOC_USED_RETAIN __attribute__((used, retain))
#    else
#      define SLOC_USED_RETAIN __attribute__((used))
#    endif
#  else
#    define SLOC_USED_RETAIN __attribute__((used))
#  endif
#else
#  define SLOC_USED_RETAIN
#endif

// 导出 C 链接锚点符号并配合 -Wl,-u,sloc_build_info_anchor，
// 确保即使二进制未显式调用 version_* API，链接器也必定从静态库保留版本横幅。
extern "C" SLOC_USED_RETAIN const char * const sloc_build_info_anchor =
  sloc::detail::kBuildVersionBanner;

namespace sloc
{

const char * semver_string()
{
  return detail::kBuildVersion;
}

const char * git_branch_string()
{
  return detail::kBuildGitBranch;
}

const char * git_commit_string()
{
  return detail::kBuildGitCommit;
}

const char * dirty_hash_string()
{
  return detail::kBuildDirtyHash;
}

const char * version_string()
{
  return detail::kBuildFullVersion;
}

const char * build_type_string()
{
  return detail::kBuildType;
}

const char * target_arch_string()
{
  return detail::kBuildTargetArch;
}

const char * compiler_string()
{
  return detail::kBuildCompiler;
}

const char * build_date_string()
{
  return detail::kBuildDate;
}

const char * schema_versions_string()
{
  return detail::kBuildSchemaVersions;
}

const char * version_banner()
{
  return detail::kBuildVersionBanner;
}

bool is_dirty_build()
{
  return detail::kBuildIsDirty;
}

}  // namespace sloc
