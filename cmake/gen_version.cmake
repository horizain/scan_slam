# Copyright 2026 ruijianding
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

if(NOT DEFINED SLOC_PROJECT_VERSION OR "${SLOC_PROJECT_VERSION}" STREQUAL "")
  set(SLOC_PROJECT_VERSION "0.0.0")
endif()

if(NOT DEFINED SLOC_NUMERIC_VERSION OR "${SLOC_NUMERIC_VERSION}" STREQUAL "")
  string(REGEX REPLACE "^([0-9]+\\.[0-9]+\\.[0-9]+).*$" "\\1"
    SLOC_NUMERIC_VERSION "${SLOC_PROJECT_VERSION}")
endif()

if(NOT DEFINED SLOC_BUILD_TYPE OR "${SLOC_BUILD_TYPE}" STREQUAL "")
  set(SLOC_BUILD_TYPE "Unknown")
endif()

if(NOT DEFINED SLOC_TARGET_ARCH OR "${SLOC_TARGET_ARCH}" STREQUAL "")
  set(SLOC_TARGET_ARCH "unknown")
endif()

if(NOT DEFINED SLOC_COMPILER_ID OR "${SLOC_COMPILER_ID}" STREQUAL "")
  set(SLOC_COMPILER_ID "Unknown")
endif()

if(NOT DEFINED SLOC_COMPILER_VERSION OR "${SLOC_COMPILER_VERSION}" STREQUAL "")
  set(SLOC_COMPILER_VERSION "0")
endif()

if(SLOC_BUILD_ROS)
  set(_ros_flag "1")
else()
  set(_ros_flag "0")
endif()

if(SLOC_HAS_ZLIB)
  set(_zlib_flag "1")
else()
  set(_zlib_flag "0")
endif()

# Verify package.xml <version> matches numeric MAJOR.MINOR.PATCH from VERSION
set(_pkg_xml "${SLOC_SOURCE_DIR}/package.xml")
if(EXISTS "${_pkg_xml}")
  file(READ "${_pkg_xml}" _pkg_xml_text)
  if(_pkg_xml_text MATCHES "<version>([^<]+)</version>")
    string(STRIP "${CMAKE_MATCH_1}" _pkg_ver)
    if(NOT "${_pkg_ver}" STREQUAL "${SLOC_NUMERIC_VERSION}")
      message(FATAL_ERROR
        "Version mismatch: package.xml has '${_pkg_ver}' but VERSION numeric prefix is "
        "'${SLOC_NUMERIC_VERSION}' (full VERSION='${SLOC_PROJECT_VERSION}').")
    endif()
  endif()
endif()

set(SLOC_GIT_COMMIT "nogit")
set(SLOC_GIT_BRANCH "nogit")
set(SLOC_GIT_DIRTY_HASH "")
set(SLOC_BUILD_DATE "unknown")

find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --short=7 HEAD
    WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
    OUTPUT_VARIABLE _git_rev
    RESULT_VARIABLE _git_rev_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_git_rev_rc EQUAL 0 AND NOT "${_git_rev}" STREQUAL "")
    set(SLOC_GIT_COMMIT "${_git_rev}")
  endif()

  # Resolve branch name (supports override, normal branch, CI PR/tag refs, detached tag)
  if(DEFINED SLOC_GIT_BRANCH_OVERRIDE AND NOT "${SLOC_GIT_BRANCH_OVERRIDE}" STREQUAL "")
    set(SLOC_GIT_BRANCH "${SLOC_GIT_BRANCH_OVERRIDE}")
  else()
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" symbolic-ref --short -q HEAD
      WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
      OUTPUT_VARIABLE _git_branch
      RESULT_VARIABLE _git_branch_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_git_branch_rc EQUAL 0 AND NOT "${_git_branch}" STREQUAL "")
      set(SLOC_GIT_BRANCH "${_git_branch}")
    elseif(NOT "$ENV{GITHUB_HEAD_REF}" STREQUAL "")
      set(SLOC_GIT_BRANCH "$ENV{GITHUB_HEAD_REF}")
    elseif(NOT "$ENV{GITHUB_REF_NAME}" STREQUAL "")
      set(SLOC_GIT_BRANCH "$ENV{GITHUB_REF_NAME}")
    elseif(_git_rev_rc EQUAL 0)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" describe --tags --exact-match
        WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
        OUTPUT_VARIABLE _git_tag
        RESULT_VARIABLE _git_tag_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_git_tag_rc EQUAL 0 AND NOT "${_git_tag}" STREQUAL "")
        set(SLOC_GIT_BRANCH "${_git_tag}")
      else()
        set(SLOC_GIT_BRANCH "detached")
      endif()
    endif()
  endif()

  # Deterministic timestamp: commit ISO-8601 timestamp (avoids rebuild churn)
  if(_git_rev_rc EQUAL 0)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" show -s --format=%cI HEAD
      WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
      OUTPUT_VARIABLE _git_date
      RESULT_VARIABLE _git_date_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_git_date_rc EQUAL 0 AND NOT "${_git_date}" STREQUAL "")
      set(SLOC_BUILD_DATE "${_git_date}")
    endif()
  endif()

  execute_process(
    COMMAND "${GIT_EXECUTABLE}" status --porcelain -- .
    WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
    OUTPUT_VARIABLE _git_status
    RESULT_VARIABLE _git_status_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(_git_status_rc EQUAL 0 AND NOT "${_git_status}" STREQUAL "")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" diff HEAD -- .
      WORKING_DIRECTORY "${SLOC_SOURCE_DIR}"
      OUTPUT_VARIABLE _git_diff
      ERROR_QUIET
    )
    string(SHA256 _dirty_sha "${_git_status}\n${_git_diff}")
    string(SUBSTRING "${_dirty_sha}" 0 7 SLOC_GIT_DIRTY_HASH)
  endif()
endif()

if(NOT "$ENV{SOURCE_DATE_EPOCH}" STREQUAL "")
  set(SLOC_BUILD_DATE "epoch-$ENV{SOURCE_DATE_EPOCH}")
endif()

# Sanitize branch for SemVer 2.0 build metadata ([0-9A-Za-z.-]) and key=value tokens
string(REGEX REPLACE "[^0-9A-Za-z._/-]" "-" SLOC_GIT_BRANCH_SAFE "${SLOC_GIT_BRANCH}")
string(REGEX REPLACE "[^0-9A-Za-z.-]" "-" SLOC_GIT_BRANCH_SLUG "${SLOC_GIT_BRANCH}")
string(REGEX REPLACE "-+" "-" SLOC_GIT_BRANCH_SLUG "${SLOC_GIT_BRANCH_SLUG}")
string(REGEX REPLACE "^-|-$" "" SLOC_GIT_BRANCH_SLUG "${SLOC_GIT_BRANCH_SLUG}")
if("${SLOC_GIT_BRANCH_SLUG}" STREQUAL "")
  set(SLOC_GIT_BRANCH_SLUG "unknown")
endif()

if(NOT "${SLOC_GIT_DIRTY_HASH}" STREQUAL "")
  set(SLOC_FULL_VERSION
    "${SLOC_PROJECT_VERSION}+${SLOC_GIT_BRANCH_SLUG}.${SLOC_GIT_COMMIT}.dirty.${SLOC_GIT_DIRTY_HASH}")
  set(SLOC_IS_DIRTY "true")
  set(SLOC_DIRTY_LABEL "dirty.${SLOC_GIT_DIRTY_HASH}")
else()
  set(SLOC_FULL_VERSION "${SLOC_PROJECT_VERSION}+${SLOC_GIT_BRANCH_SLUG}.${SLOC_GIT_COMMIT}")
  set(SLOC_IS_DIRTY "false")
  set(SLOC_DIRTY_LABEL "clean")
endif()

if(SLOC_REQUIRE_CLEAN_GIT)
  if("${SLOC_GIT_COMMIT}" STREQUAL "nogit")
    message(FATAL_ERROR
      "SLOC_REQUIRE_CLEAN_GIT=ON: git metadata is unavailable (commit=nogit).")
  endif()
  if("${SLOC_IS_DIRTY}" STREQUAL "true")
    message(FATAL_ERROR
      "SLOC_REQUIRE_CLEAN_GIT=ON: working tree is dirty (${SLOC_DIRTY_LABEL}). "
      "Commit/stash changes or build with -DSLOC_REQUIRE_CLEAN_GIT=OFF for local testing.")
  endif()
endif()

set(SLOC_COMPILER_STR "${SLOC_COMPILER_ID}-${SLOC_COMPILER_VERSION}")
set(SLOC_SSMAP_VERSION 4)
set(SLOC_SCHEMA_STR "ssmap:${SLOC_SSMAP_VERSION},slocds:1,sbb:3,sloi:1")
set(SLOC_FEATURES_STR "ros=${_ros_flag},zlib=${_zlib_flag}")

string(CONCAT SLOC_BUILD_BANNER
  "@(#)scan_slam_build:"
  " version=${SLOC_PROJECT_VERSION}"
  " branch=${SLOC_GIT_BRANCH_SAFE}"
  " commit=${SLOC_GIT_COMMIT}"
  " dirty=${SLOC_DIRTY_LABEL}"
  " build_type=${SLOC_BUILD_TYPE}"
  " arch=${SLOC_TARGET_ARCH}"
  " compiler=${SLOC_COMPILER_STR}"
  " date=${SLOC_BUILD_DATE}"
  " features=${SLOC_FEATURES_STR}"
  " schema=${SLOC_SCHEMA_STR}"
)

string(CONCAT _new_text
  "#pragma once\n"
  "// Auto-generated by cmake/gen_version.cmake; do not edit.\n"
  "namespace sloc::detail {\n"
  "inline constexpr const char * kBuildVersion = \"${SLOC_PROJECT_VERSION}\";\n"
  "inline constexpr const char * kBuildGitBranch = \"${SLOC_GIT_BRANCH_SAFE}\";\n"
  "inline constexpr const char * kBuildGitCommit = \"${SLOC_GIT_COMMIT}\";\n"
  "inline constexpr const char * kBuildDirtyHash = \"${SLOC_GIT_DIRTY_HASH}\";\n"
  "inline constexpr const char * kBuildFullVersion = \"${SLOC_FULL_VERSION}\";\n"
  "inline constexpr const char * kBuildType = \"${SLOC_BUILD_TYPE}\";\n"
  "inline constexpr const char * kBuildTargetArch = \"${SLOC_TARGET_ARCH}\";\n"
  "inline constexpr const char * kBuildCompiler = \"${SLOC_COMPILER_STR}\";\n"
  "inline constexpr const char * kBuildDate = \"${SLOC_BUILD_DATE}\";\n"
  "inline constexpr unsigned kSsmapVersion = ${SLOC_SSMAP_VERSION}u;\n"
  "inline constexpr const char * kBuildSchemaVersions = \"${SLOC_SCHEMA_STR}\";\n"
  "inline constexpr const char kBuildVersionBanner[] =\n"
  "  \"${SLOC_BUILD_BANNER}\";\n"
  "inline constexpr bool kBuildIsDirty = ${SLOC_IS_DIRTY};\n"
  "}  // namespace sloc::detail\n"
)

set(_write_file TRUE)
if(EXISTS "${SLOC_VERSION_OUTPUT}")
  file(READ "${SLOC_VERSION_OUTPUT}" _old_text)
  if("${_old_text}" STREQUAL "${_new_text}")
    set(_write_file FALSE)
  endif()
endif()

if(_write_file)
  get_filename_component(_out_dir "${SLOC_VERSION_OUTPUT}" DIRECTORY)
  file(MAKE_DIRECTORY "${_out_dir}")
  file(WRITE "${SLOC_VERSION_OUTPUT}" "${_new_text}")
endif()
