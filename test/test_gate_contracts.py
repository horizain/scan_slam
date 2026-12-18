#!/usr/bin/env python3
# Copyright 2026 horizain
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

"""Static contract gates catching parameter drift, TF/IPC/kernfs/FS omissions."""

from pathlib import Path
import re
import shutil
import subprocess
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

_DECLARE_RE = re.compile(
    r'declare_parameter\s*(?:<[^;()]+>)?\s*\(\s*"([^"]+)"',
    re.MULTILINE,
)
_STRING_LITERAL_RE = re.compile(r'"([a-z][a-z0-9_]*)"')
# Parameters intentionally read in the constructor before on_configure().
_CTOR_READ_ALLOWLIST = {'autostart'}


def _extract_function_body(text: str, signature_prefix: str) -> str:
    idx = text.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f'Function signature not found: {signature_prefix}')
    brace_start = text.find('{', idx)
    if brace_start < 0:
        raise AssertionError(f'Opening brace not found for: {signature_prefix}')
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return text[brace_start:pos + 1]
    raise AssertionError(f'Unclosed brace for: {signature_prefix}')


class GateContractsTest(unittest.TestCase):
    """Enforce cross-cutting C++/ROS/Linux contracts that compilers and unit mocks miss."""

    @unittest.skipUnless(shutil.which('dpkg'), 'Debian package manager required')
    def test_debian_prerelease_upgrade_order(self):
        """Verify actual dpkg ordering without building or installing a package."""
        def version(semver):
            return subprocess.check_output(
                ['sh', str(REPO_ROOT / 'packaging/build_deb.sh'), semver, '--print-deb-version'],
                text=True).strip()

        versions = [version(v) for v in ('1.0.0-rc.1', '1.0.0-rc.2', '1.0.0')]
        self.assertEqual(versions[-1], '1.0.0')
        for older, newer in zip(versions, versions[1:]):
            subprocess.run(['dpkg', '--compare-versions', older, 'lt', newer], check=True)

    def test_localizer_declared_params_are_read_at_configure(self):
        params_cpp = (
            REPO_ROOT / 'src' / 'ros' / 'localizer_node_params.cpp'
        ).read_text(encoding='utf-8')
        declare_body = _extract_function_body(
            params_cpp, 'void LocalizerNode::declareParameters()'
        )
        read_body = _extract_function_body(
            params_cpp, 'bool LocalizerNode::readAndValidateParameters('
        )
        declared = set(_DECLARE_RE.findall(declare_body))
        self.assertGreater(len(declared), 40)
        read_names = set(_STRING_LITERAL_RE.findall(read_body))
        unread = sorted(declared - read_names - _CTOR_READ_ALLOWLIST)
        self.assertEqual(
            unread,
            [],
            f'Declared in declareParameters() but never read in '
            f'readAndValidateParameters(): {unread}',
        )

    def test_localizer_declared_params_handled_or_readonly(self):
        params_cpp = (
            REPO_ROOT / 'src' / 'ros' / 'localizer_node_params.cpp'
        ).read_text(encoding='utf-8')
        declare_body = _extract_function_body(
            params_cpp, 'void LocalizerNode::declareParameters()'
        )
        readonly_body = _extract_function_body(
            params_cpp, 'bool isReadOnlyAfterConfigure('
        )
        onset_body = _extract_function_body(
            params_cpp, 'LocalizerNode::onSetParameters('
        )
        declared = set(_DECLARE_RE.findall(declare_body))
        handled = (
            set(_STRING_LITERAL_RE.findall(readonly_body))
            | set(_STRING_LITERAL_RE.findall(onset_body))
        )
        unhandled = sorted(declared - handled)
        self.assertEqual(
            unhandled,
            [],
            f'Declared params neither marked read-only nor handled in '
            f'onSetParameters() (silently accepted with no effect): {unhandled}',
        )

    def test_tf2_buffer_registers_create_timer_interface(self):
        ros_dir = REPO_ROOT / 'src' / 'ros'
        missing = []
        for cpp in sorted(ros_dir.glob('*.cpp')):
            text = cpp.read_text(encoding='utf-8')
            uses_buffer = 'tf2_ros::Buffer' in text
            uses_timeout = 'lookupTransform(' in text and 'durationFromSec' in text
            if uses_buffer and uses_timeout:
                has_timer_iface = (
                    'setCreateTimerInterface' in text
                    and 'CreateTimerROS' in text
                )
                if not has_timer_iface:
                    missing.append(cpp.name)
        self.assertEqual(
            missing,
            [],
            f'ROS nodes using tf2_ros::Buffer with lookupTransform timeouts '
            f'must register tf2_ros::CreateTimerROS via setCreateTimerInterface(): '
            f'{missing}',
        )

    def test_cgroup_controller_v2_kernfs_contract(self):
        cg_cpp = (
            REPO_ROOT / 'src' / 'governor' / 'cgroup_controller.cpp'
        ).read_text(encoding='utf-8')
        self.assertNotIn(
            '.rrg_probe',
            cg_cpp,
            'Linux cgroup2 kernfs forbids creating arbitrary regular files '
            'like .rrg_probe; probing that way permanently disables cgroups on real kernels.',
        )
        self.assertIn(
            'cgroup.subtree_control',
            cg_cpp,
            'CgroupController must enable controllers in cgroup.subtree_control '
            'before configuring child cgroup limits.',
        )

    def test_localizer_secondary_scan_requires_tf(self):
        loc_cpp = (
            REPO_ROOT / 'src' / 'ros' / 'localizer_node.cpp'
        ).read_text(encoding='utf-8')
        parse_body = _extract_function_body(
            loc_cpp, 'bool LocalizerNode::parseLaserScan('
        )
        self.assertIn(
            'require_tf',
            loc_cpp[loc_cpp.find('bool LocalizerNode::parseLaserScan('):
                    loc_cpp.find('bool LocalizerNode::parseLaserScan(') + 300]
            + parse_body,
            'LocalizerNode::parseLaserScan must support require_tf so secondary LiDARs '
            'never silently fall back to primary 2D extrinsics on TF failure.',
        )

    def test_control_ipc_nonblocking_accept_and_exception_guard(self):
        ipc_cpp = (
            REPO_ROOT / 'src' / 'common' / 'control_ipc.cpp'
        ).read_text(encoding='utf-8')
        self.assertIn(
            'SOCK_NONBLOCK',
            ipc_cpp,
            'ControlIpcServer listen socket must use SOCK_NONBLOCK to prevent '
            'blocking accept() from deadlocking stop().',
        )
        serve_body = _extract_function_body(
            ipc_cpp, 'void ControlIpcServer::serve_loop()'
        )
        self.assertIn(
            'catch',
            serve_body,
            'ControlIpcServer::serve_loop() must catch exceptions around handler_(req) '
            'to prevent std::terminate() on background IPC thread.',
        )

    def test_blackbox_quota_uses_non_throwing_fs_apis(self):
        bb_cpp = (
            REPO_ROOT / 'src' / 'common' / 'blackbox_recorder.cpp'
        ).read_text(encoding='utf-8')
        quota_body = _extract_function_body(
            bb_cpp, 'void BlackboxRecorder::enforce_disk_quota('
        )
        self.assertNotIn(
            'is_regular_file()',
            quota_body,
            'enforce_disk_quota() runs on a background thread and must use '
            'non-throwing entry.is_regular_file(ec) instead of throwing is_regular_file().',
        )


if __name__ == '__main__':
    unittest.main()
