cmake_minimum_required(VERSION 3.16)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" SLOC_FULL_SEMVER)
string(STRIP "${SLOC_FULL_SEMVER}" SLOC_FULL_SEMVER)
if(SLOC_FULL_SEMVER MATCHES "^([0-9]+\.[0-9]+\.[0-9]+)(-([0-9A-Za-z.-]+))?$")
  set(SLOC_NUMERIC_VERSION "${CMAKE_MATCH_1}")
else()
  message(FATAL_ERROR "Invalid VERSION format: '${SLOC_FULL_SEMVER}'")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/VERSION"
  "${CMAKE_CURRENT_SOURCE_DIR}/package.xml"
)

project(scan_slam VERSION ${SLOC_NUMERIC_VERSION})

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SLOC_BUILD_ROS "Build ROS 2 lifecycle node and ament integration" ON)

find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

if(SLOC_BUILD_ROS)
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_lifecycle REQUIRED)
  find_package(rclcpp_components REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(nav_msgs REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(diagnostic_msgs REQUIRED)
  find_package(lifecycle_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  find_package(std_srvs REQUIRED)
  find_package(tf2_ros REQUIRED)
  find_package(bondcpp QUIET)
  find_package(nav2_msgs QUIET)
else()
  include(CTest)
endif()

option(SCAN_SLAM_WERROR "Treat compiler warnings as errors (recommended for CI)" OFF)
set(SCAN_SLAM_WARN_FLAGS -Wall -Wextra -Wpedantic)
if(SCAN_SLAM_WERROR)
  # 屏蔽 GCC 13 -O3 下 libstdc++ std::vector::copy 的已知 -Warray-bounds 误报
  list(APPEND SCAN_SLAM_WARN_FLAGS -Werror -Wno-error=array-bounds)
endif()

# ============================================================================
# 构建期自动注入版本号 + Git 分支/短提交号 + 脏状态 + 构建指纹（仅变化时重写）
# ============================================================================
option(SLOC_REQUIRE_CLEAN_GIT
  "Fail build if git tree is dirty or unavailable (enable for release builds)" OFF)
set(SLOC_GIT_BRANCH "" CACHE STRING
  "Optional override for embedded git branch name (e.g. CI release builds)")
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  set(SLOC_HAS_ZLIB_FLAG ON)
  set(SLOC_CONFIG_HAS_ZLIB TRUE)
else()
  set(SLOC_HAS_ZLIB_FLAG OFF)
  set(SLOC_CONFIG_HAS_ZLIB FALSE)
endif()

set(SLOC_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(SLOC_VERSION_HEADER "${SLOC_GEN_DIR}/scan_slam/version_info.hpp")
set(SLOC_GEN_VERSION_ARGS
  "-DSLOC_PROJECT_VERSION=${SLOC_FULL_SEMVER}"
  "-DSLOC_NUMERIC_VERSION=${SLOC_NUMERIC_VERSION}"
  "-DSLOC_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
  "-DSLOC_VERSION_OUTPUT=${SLOC_VERSION_HEADER}"
  "-DSLOC_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
  "-DSLOC_TARGET_ARCH=${CMAKE_SYSTEM_PROCESSOR}"
  "-DSLOC_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
  "-DSLOC_COMPILER_VERSION=${CMAKE_CXX_COMPILER_VERSION}"
  "-DSLOC_BUILD_ROS=${SLOC_BUILD_ROS}"
  "-DSLOC_HAS_ZLIB=${SLOC_HAS_ZLIB_FLAG}"
  "-DSLOC_REQUIRE_CLEAN_GIT=${SLOC_REQUIRE_CLEAN_GIT}"
  "-DSLOC_GIT_BRANCH_OVERRIDE=${SLOC_GIT_BRANCH}"
)
execute_process(
  COMMAND "${CMAKE_COMMAND}" ${SLOC_GEN_VERSION_ARGS}
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gen_version.cmake"
  RESULT_VARIABLE _sloc_gen_ver_rc
)
if(NOT _sloc_gen_ver_rc EQUAL 0)
  message(FATAL_ERROR "Failed to generate scan_slam build version metadata")
endif()
add_custom_target(scan_slam_gen_version ALL
  COMMAND "${CMAKE_COMMAND}" ${SLOC_GEN_VERSION_ARGS}
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/gen_version.cmake"
  COMMENT "Checking scan_slam build version"
)

# ============================================================================
# 算法核心库（无 ROS 依赖，无仿真代码，可独立复用/单测/交叉编译）
# ============================================================================
set(SLOC_COMMON_SRCS
  src/common/logging.cpp
  src/common/map_field.cpp
  src/common/map_io.cpp
  src/common/scan_filter.cpp
  src/common/intensity_layer.cpp
  src/common/learned_descriptor.cpp
  src/common/blackbox_codec.cpp
  src/common/blackbox_recorder.cpp
  src/common/control_ipc.cpp
  src/common/online_calib_monitor.cpp
  src/common/slocds_recorder.cpp
  src/common/version.cpp
)
set(SLOC_MATCHING_SRCS
  src/matching/beam_physics.cpp
  src/matching/global_search.cpp
  src/matching/matchers.cpp
  src/matching/particle_filter.cpp
)
set(SLOC_LOCALIZER_SRCS
  src/localizer/async_global_worker.cpp
  src/localizer/cold_start.cpp
  src/localizer/cold_start_match.cpp
  src/localizer/hypothesis_tracker.cpp
  src/localizer/localizer_core.cpp
  src/localizer/localizer_core_tracking.cpp
  src/localizer/tracking_support.cpp
  src/localizer/submap_atlas.cpp
  src/localizer/localizer_pipeline.cpp
  src/localizer/localizer_pipeline_map.cpp
  src/localizer/localizer_pipeline_ipc.cpp
  src/localizer/pose_persistence.cpp
  src/localizer/semantic_zone.cpp
)
set(SLOC_MAPPER_SRCS
  src/mapper/async_loop_worker.cpp
  src/mapper/bev_feature_index.cpp
  src/mapper/intensity_loop_index.cpp
  src/mapper/continuous_time_spline.cpp
  src/mapper/local_fixed_lag_smoother.cpp
  src/mapper/mapper_core.cpp
  src/mapper/mapper_core_loop.cpp
  src/mapper/mapper_core_map.cpp
  src/mapper/mapper_pipeline.cpp
  src/mapper/mapper_session_io.cpp
  src/mapper/pose_graph_2d.cpp
  src/mapper/pose_graph_2d_gnc.cpp
  src/mapper/sparse_tsdf_2d.cpp
  src/mapper/submap_grid.cpp
  src/mapper/submap_grid_matching.cpp
  src/mapper/submap_grid_export.cpp
)

# TSDF 加权均值的末位会影响永久层晋升。仅在该文件保留乘、加两次舍入，
# 避免 ARM64 默认融合乘加与非 FMA 构建产生不同的栅格和后续扫描匹配结果。
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  set_property(SOURCE src/mapper/sparse_tsdf_2d.cpp APPEND PROPERTY
    COMPILE_OPTIONS -ffp-contract=off)
endif()

set(SLOC_GOVERNOR_SRCS
  src/governor/cgroup_controller.cpp
  src/governor/cpu_topology.cpp
  src/governor/governor.cpp
  src/governor/pipeline_ops_helper.cpp
  src/governor/policy_engine.cpp
  src/governor/proc_monitor.cpp
)

add_library(scan_slam_core STATIC
  ${SLOC_COMMON_SRCS}
  ${SLOC_GOVERNOR_SRCS}
  ${SLOC_MATCHING_SRCS}
  ${SLOC_LOCALIZER_SRCS}
  ${SLOC_MAPPER_SRCS}
)
add_dependencies(scan_slam_core scan_slam_gen_version)
# 公共头文件使用 std::numbers 和 C++20 迭代器概念，向下游传播语言要求。
target_compile_features(scan_slam_core PUBLIC cxx_std_20)
target_include_directories(scan_slam_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${SLOC_GEN_DIR}
)
target_link_libraries(scan_slam_core PUBLIC Eigen3::Eigen Threads::Threads)
if(ZLIB_FOUND)
  target_link_libraries(scan_slam_core PRIVATE ZLIB::ZLIB)
  target_compile_definitions(scan_slam_core PRIVATE SLOC_HAS_ZLIB=1)
endif()
if(NOT MSVC)
  # 强制链接器从静态库中保留 version.cpp.o，确保每个二进制均可通过 strings 检索版本横幅
  target_link_options(scan_slam_core INTERFACE -Wl,-u,sloc_build_info_anchor)
endif()
set_property(TARGET scan_slam_core PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_options(scan_slam_core PRIVATE ${SCAN_SLAM_WARN_FLAGS})

# ============================================================================
# 仿真世界辅助库（仅仿真节点、地图导出工具、基准测试与单测链接）
# ============================================================================
add_library(scan_slam_sim_lib STATIC
  src/common/sim_world.cpp
)
target_link_libraries(scan_slam_sim_lib PUBLIC scan_slam_core)
set_property(TARGET scan_slam_sim_lib PROPERTY POSITION_INDEPENDENT_CODE ON)
target_compile_options(scan_slam_sim_lib PRIVATE ${SCAN_SLAM_WARN_FLAGS})

# ============================================================================
# 基准测试与离线工具（ROS 无关）
# ============================================================================
add_executable(scan_slam_benchmark test/benchmark.cpp)
target_link_libraries(scan_slam_benchmark PRIVATE
  scan_slam_core
  scan_slam_sim_lib
)
target_compile_options(scan_slam_benchmark PRIVATE ${SCAN_SLAM_WARN_FLAGS})

add_executable(scan_mapper_benchmark test/benchmark_mapper.cpp)
target_link_libraries(scan_mapper_benchmark PRIVATE
  scan_slam_core
  scan_slam_sim_lib
)
target_compile_options(scan_mapper_benchmark PRIVATE ${SCAN_SLAM_WARN_FLAGS})

add_executable(scan_mapper_dataset_eval src/mapper/dataset_eval.cpp)
target_link_libraries(scan_mapper_dataset_eval PRIVATE
  scan_slam_core
)
target_compile_options(scan_mapper_dataset_eval PRIVATE ${SCAN_SLAM_WARN_FLAGS})

add_executable(scan_localizer_dataset_eval src/localizer/dataset_eval.cpp)
target_link_libraries(scan_localizer_dataset_eval PRIVATE
  scan_slam_core
)
target_compile_options(scan_localizer_dataset_eval PRIVATE ${SCAN_SLAM_WARN_FLAGS})

add_executable(scan_ssmap_tool src/mapper/ssmap_tool.cpp)
target_link_libraries(scan_ssmap_tool PRIVATE
  scan_slam_core
)
target_compile_options(scan_ssmap_tool PRIVATE ${SCAN_SLAM_WARN_FLAGS})

add_executable(sim_map_export src/common/sim_map_export.cpp)
target_link_libraries(sim_map_export PRIVATE
  scan_slam_core
  scan_slam_sim_lib
)
target_compile_options(sim_map_export PRIVATE ${SCAN_SLAM_WARN_FLAGS})

# ============================================================================
# ROS 2 组件节点与仿真源（SLOC_BUILD_ROS=ON 时启用）
# ============================================================================
if(SLOC_BUILD_ROS)
  add_library(localizer_node_component SHARED
    src/ros/localizer_node.cpp
    src/ros/localizer_node_params.cpp
  )
  ament_target_dependencies(localizer_node_component PUBLIC
    rclcpp
    rclcpp_lifecycle
    rclcpp_components
    sensor_msgs
    nav_msgs
    geometry_msgs
    diagnostic_msgs
    lifecycle_msgs
    std_msgs
    std_srvs
    tf2_ros
  )
  if(bondcpp_FOUND)
    ament_target_dependencies(localizer_node_component PUBLIC bondcpp)
    target_compile_definitions(localizer_node_component PRIVATE SLOC_HAS_BOND=1)
  endif()
  if(nav2_msgs_FOUND)
    ament_target_dependencies(localizer_node_component PUBLIC nav2_msgs)
    target_compile_definitions(localizer_node_component PRIVATE SLOC_HAS_NAV2_MSGS=1)
  endif()
  target_link_libraries(localizer_node_component PUBLIC scan_slam_core)
  target_compile_options(localizer_node_component PRIVATE ${SCAN_SLAM_WARN_FLAGS})
  rclcpp_components_register_node(localizer_node_component
    PLUGIN "sloc::LocalizerNode"
    EXECUTABLE scan_localizer_node
  )

  add_library(mapper_node_component SHARED
    src/ros/mapper_node.cpp
  )
  ament_target_dependencies(mapper_node_component PUBLIC
    rclcpp
    rclcpp_lifecycle
    rclcpp_components
    sensor_msgs
    nav_msgs
    geometry_msgs
    diagnostic_msgs
    lifecycle_msgs
    std_msgs
    std_srvs
    tf2_ros
  )
  if(bondcpp_FOUND)
    ament_target_dependencies(mapper_node_component PUBLIC bondcpp)
    target_compile_definitions(mapper_node_component PRIVATE SLOC_HAS_BOND=1)
  endif()
  target_link_libraries(mapper_node_component PUBLIC scan_slam_core)
  target_compile_options(mapper_node_component PRIVATE ${SCAN_SLAM_WARN_FLAGS})
  rclcpp_components_register_node(mapper_node_component
    PLUGIN "sloc::MapperNode"
    EXECUTABLE scan_mapper_node
  )

  add_executable(scan_slam_sim src/ros/localizer_sim.cpp)
  ament_target_dependencies(scan_slam_sim PUBLIC
    rclcpp
    geometry_msgs
    sensor_msgs
    nav_msgs
    tf2_ros
  )
  target_link_libraries(scan_slam_sim PRIVATE
    scan_slam_core
    scan_slam_sim_lib
  )
  target_compile_options(scan_slam_sim PRIVATE ${SCAN_SLAM_WARN_FLAGS})

  install(TARGETS scan_slam_core
    EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
  install(TARGETS localizer_node_component mapper_node_component
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
  install(TARGETS scan_slam_benchmark scan_mapper_benchmark scan_slam_sim sim_map_export
    DESTINATION lib/${PROJECT_NAME}
  )
  install(PROGRAMS tools/inspect_blackbox.py tools/analyze_map_zones.py
    tools/run_acceptance_drill.py
    tools/calibrate_extrinsics_and_odom.py
    DESTINATION lib/${PROJECT_NAME}
  )
  install(DIRECTORY include/
    DESTINATION include
  )
  install(DIRECTORY launch config
    DESTINATION share/${PROJECT_NAME}
  )
else()
  include(CMakePackageConfigHelpers)
  install(TARGETS scan_slam_core
    EXPORT scan_slamTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
  )
  install(EXPORT scan_slamTargets
    FILE scan_slamTargets.cmake
    NAMESPACE scan_slam::
    DESTINATION lib/cmake/${PROJECT_NAME}
  )
  configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scan_slamConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/scan_slamConfig.cmake
    INSTALL_DESTINATION lib/cmake/${PROJECT_NAME}
  )
  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/scan_slamConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )
  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/scan_slamConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/scan_slamConfigVersion.cmake
    DESTINATION lib/cmake/${PROJECT_NAME}
  )
  install(PROGRAMS tools/inspect_blackbox.py tools/analyze_map_zones.py
    tools/run_acceptance_drill.py
    tools/calibrate_extrinsics_and_odom.py
    DESTINATION bin
  )
  install(DIRECTORY include/
    DESTINATION include
  )
endif()

# ============================================================================
# 单元测试（统一宏同时支持 ament_add_gtest 与独立 CTest）
# ============================================================================
function(sloc_add_gtest target_name src_file)
  if(SLOC_BUILD_ROS)
    ament_add_gtest(${target_name} ${src_file})
    if(TARGET ${target_name})
      # ament_add_gtest internally uses plain target_link_libraries
      target_link_libraries(${target_name} ${ARGN})
      target_compile_options(${target_name} PRIVATE ${SCAN_SLAM_WARN_FLAGS})
    endif()
  else()
    add_executable(${target_name} ${src_file})
    target_link_libraries(${target_name} PRIVATE ${ARGN} GTest::gtest GTest::gtest_main)
    target_compile_options(${target_name} PRIVATE ${SCAN_SLAM_WARN_FLAGS})
    add_test(NAME ${target_name} COMMAND ${target_name} --gtest_brief=1)
  endif()
endfunction()

if(BUILD_TESTING)
  add_executable(rk_relocalization_replay test/rk_relocalization_replay.cpp)
  target_link_libraries(rk_relocalization_replay PRIVATE scan_slam_core scan_slam_sim_lib)
  target_compile_options(rk_relocalization_replay PRIVATE ${SCAN_SLAM_WARN_FLAGS})

  if(SLOC_BUILD_ROS)
    find_package(ament_lint_auto REQUIRED)
    # Exclude uncrustify (fragile on C++20 continuation indentation);
    # use repo .clang-format + tools/check_lint.sh and keep cpplint/flake8/etc.
    list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_uncrustify)
    set(ament_cmake_cpplint_MAX_LINE_LENGTH 120)
    ament_lint_auto_find_test_dependencies()
    find_package(ament_cmake_gtest REQUIRED)
  else()
    find_package(GTest REQUIRED)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND AND NOT CMAKE_CROSSCOMPILING)
      add_test(NAME test_rk_relocalization
        COMMAND ${CMAKE_COMMAND} -E env
          "SCAN_SLAM_RK_REPLAY_BIN=$<TARGET_FILE:rk_relocalization_replay>"
          "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test/test_rk_relocalization.py")
      # Include the optional four-batch, real-time cold-start sweep.
      set_tests_properties(test_rk_relocalization PROPERTIES TIMEOUT 6300)
      add_test(NAME test_mapper_revisit
        COMMAND ${CMAKE_COMMAND} -E env
          "SCAN_SLAM_DATASET_EVAL_BIN=$<TARGET_FILE:scan_mapper_dataset_eval>"
          "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test/test_mapper_revisit.py")
      set_tests_properties(test_mapper_revisit PROPERTIES TIMEOUT 2100)
    endif()
  endif()

  sloc_add_gtest(test_odom_sync_buffer test/test_odom_sync_buffer.cpp scan_slam_core)
  sloc_add_gtest(test_se2 test/test_se2.cpp scan_slam_core)
  sloc_add_gtest(test_replay_pacer test/test_replay_pacer.cpp scan_slam_core)
  sloc_add_gtest(test_thread_utils test/test_thread_utils.cpp scan_slam_core)
  sloc_add_gtest(test_map_io test/test_map_io.cpp scan_slam_core)
  sloc_add_gtest(test_map_field test/test_map_field.cpp scan_slam_core)
  sloc_add_gtest(test_blackbox_recorder test/test_blackbox_recorder.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_matchers test/test_matchers.cpp scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_particle_filter test/test_particle_filter.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_localizer_core test/test_localizer_core.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_sim_world test/test_sim_world.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_benchmark_regression test/test_benchmark_regression.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_generalization_matrix test/test_generalization_matrix.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_cold_start test/test_cold_start.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_async_global_worker test/test_async_global_worker.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_pose_persistence_and_scan_filter
    test/test_pose_persistence_and_scan_filter.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_semantic_zone
    test/test_semantic_zone.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_localizer_pipeline
    test/test_localizer_pipeline.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_online_calib_monitor
    test/test_online_calib_monitor.cpp
    scan_slam_core)
  sloc_add_gtest(test_submap_grid
    test/test_submap_grid.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_sparse_tsdf_2d
    test/test_sparse_tsdf_2d.cpp
    scan_slam_core
  )
  sloc_add_gtest(test_learned_descriptor
    test/test_learned_descriptor.cpp
    scan_slam_core
  )
  sloc_add_gtest(test_pose_graph_2d
    test/test_pose_graph_2d.cpp
    scan_slam_core)
  sloc_add_gtest(test_mapper_core
    test/test_mapper_core.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_local_fixed_lag_smoother
    test/test_local_fixed_lag_smoother.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_mapper_pipeline
    test/test_mapper_pipeline.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_control_ipc
    test/test_control_ipc.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_resource_governor
    test/test_resource_governor.cpp
    scan_slam_core)
  if(TEST test_resource_governor)
    set_tests_properties(test_resource_governor PROPERTIES TIMEOUT 120)
  endif()
  sloc_add_gtest(test_mapper_regression
    test/test_mapper_regression.cpp
    scan_slam_core scan_slam_sim_lib)
  sloc_add_gtest(test_gate_regressions
    test/test_gate_regressions.cpp
    scan_slam_core scan_slam_sim_lib)

  if(SLOC_BUILD_ROS)
    sloc_add_gtest(test_localizer_node test/test_localizer_node.cpp
      localizer_node_component scan_slam_sim_lib)
    sloc_add_gtest(test_mapper_node test/test_mapper_node.cpp
      mapper_node_component scan_slam_sim_lib)
  endif()
endif()

if(SLOC_BUILD_ROS)
  ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
  ament_export_dependencies(Eigen3 Threads)
  if(ZLIB_FOUND)
    ament_export_dependencies(ZLIB)
  endif()
  ament_package()
endif()
