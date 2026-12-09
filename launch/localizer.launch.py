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

"""Production launch file for scan_localizer with layered config profiles."""

import os

from ament_index_python.packages import get_package_share_directory
import launch
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def _resolve_profile_files(share_dir, profile_name):
    """Resolve builtin profile name or explicit YAML path to overlay files."""
    if not profile_name:
        return []
    prod_yaml = os.path.join(share_dir, 'config', 'localizer_prod.yaml')
    profiles_dir = os.path.join(share_dir, 'config', 'profiles')
    if profile_name == 'prod':
        return [prod_yaml]
    if profile_name == 'lite':
        return [prod_yaml, os.path.join(profiles_dir, 'lite_localizer.yaml')]
    if profile_name == 'pro':
        return [prod_yaml, os.path.join(profiles_dir, 'pro_localizer.yaml')]
    if profile_name == 'rk3399':
        return [prod_yaml, os.path.join(profiles_dir, 'rk3399.yaml')]
    if profile_name == 'dual_lidar_agv':
        return [prod_yaml, os.path.join(profiles_dir, 'dual_lidar_agv.yaml')]
    return [profile_name]


def _launch_setup(context, *args, **kwargs):
    """Build layered parameter list and instantiate composable or standalone node."""
    del args, kwargs
    share_dir = get_package_share_directory('scan_slam')
    default_base = os.path.join(share_dir, 'config', 'localizer.yaml')

    namespace = LaunchConfiguration('namespace').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    autostart = LaunchConfiguration('autostart').perform(context).lower() == 'true'
    use_composition = (
        LaunchConfiguration('use_composition').perform(context).lower() == 'true'
    )
    params_file = LaunchConfiguration('params_file').perform(context) or default_base
    profile = LaunchConfiguration('profile').perform(context).strip()
    override_file = LaunchConfiguration('override_params_file').perform(context).strip()

    # Layered parameters: base -> profile delta(s) -> site override -> runtime args
    param_layers = [params_file]
    param_layers.extend(_resolve_profile_files(share_dir, profile))
    if override_file:
        param_layers.append(override_file)
    param_layers.append({
        'use_sim_time': use_sim_time,
        'autostart': autostart,
    })

    if use_composition:
        composable_localizer = ComposableNode(
            package='scan_slam',
            plugin='sloc::LocalizerNode',
            name='scan_localizer',
            namespace=namespace,
            parameters=param_layers,
            extra_arguments=[{'use_intra_process_comms': True}],
        )
        return [
            ComposableNodeContainer(
                name='localization_container',
                namespace=namespace,
                package='rclcpp_components',
                executable='component_container_mt',
                composable_node_descriptions=[composable_localizer],
                output='screen',
            )
        ]

    return [
        Node(
            package='scan_slam',
            executable='scan_localizer_node',
            name='scan_localizer',
            namespace=namespace,
            parameters=param_layers,
            output='screen',
        )
    ]


def generate_launch_description():
    """Generate launch description for production or Nav2 lifecycle deployment."""
    declare_args = [
        DeclareLaunchArgument(
            'namespace', default_value='',
            description='Top-level ROS 2 namespace for scan_localizer'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Use simulation / rosbag clock if true'),
        DeclareLaunchArgument(
            'autostart', default_value='false',
            description='Auto configure+activate node (false for Nav2 lifecycle_manager)'),
        DeclareLaunchArgument(
            'use_composition', default_value='true',
            description='Run inside component_container_mt with intra-process comms'),
        DeclareLaunchArgument(
            'params_file', default_value='',
            description='Base YAML parameter file (defaults to config/localizer.yaml)'),
        DeclareLaunchArgument(
            'profile', default_value='',
            description='Optional delta profile: '
                        'lite, pro, prod, rk3399, dual_lidar_agv, or YAML path'),
        DeclareLaunchArgument(
            'override_params_file', default_value='',
            description='Optional site/robot delta YAML overlaid on top of base and profile'),
    ]
    return launch.LaunchDescription(
        declare_args + [OpaqueFunction(function=_launch_setup)]
    )
