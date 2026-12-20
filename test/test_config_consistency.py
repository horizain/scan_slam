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

"""Verify YAML parameter files stay in sync with C++ ROS 2 declare_parameter calls."""

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Matches declare_parameter<...>("name", ...) including nested template types like
# std::vector<std::string> and multi-line calls.
_DECLARE_RE = re.compile(
    r'declare_parameter\s*(?:<[^;()]+>)?\s*\(\s*"([^"]+)"',
    re.MULTILINE,
)

# Matches top-level keys under ros__parameters (2 to 6 spaces indentation).
_YAML_KEY_RE = re.compile(r'^(\s{2,6})([A-Za-z0-9_]+)\s*:(.*)$')


def extract_declared_params(cpp_path):
    """Extract all declared ROS parameter names from a C++ source file."""
    text = Path(cpp_path).read_text(encoding='utf-8')
    return set(_DECLARE_RE.findall(text))


def extract_yaml_params(yaml_path):
    """Extract top-level ros__parameters keys and raw value strings from a YAML file."""
    params = {}
    in_params = False
    base_indent = None
    for lineno, raw in enumerate(
        Path(yaml_path).read_text(encoding='utf-8').splitlines(), 1
    ):
        stripped = raw.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if stripped == 'ros__parameters:':
            in_params = True
            base_indent = None
            continue
        if not in_params:
            continue
        m = _YAML_KEY_RE.match(raw)
        if m:
            indent = len(m.group(1))
            if base_indent is None:
                base_indent = indent
            if indent == base_indent:
                key = m.group(2)
                val = m.group(3).split('#', 1)[0].strip()
                params[key] = (lineno, val)
    return params


class ConfigConsistencyTest(unittest.TestCase):
    """Guard against silent ROS 2 parameter typos or undeclared YAML keys."""

    @classmethod
    def setUpClass(cls):
        """Parse declared parameter sets from LocalizerNode and MapperNode."""
        shared_params = extract_declared_params(
            REPO_ROOT / 'include/scan_slam/ros/ros_node_utils.hpp'
        )
        cls.localizer_params = (
            extract_declared_params(REPO_ROOT / 'src/ros/localizer_node_params.cpp')
            | shared_params
        )
        cls.mapper_params = (
            extract_declared_params(REPO_ROOT / 'src/ros/mapper_node.cpp')
            | shared_params
        )
        cls.all_params = cls.localizer_params | cls.mapper_params

    def test_declared_parameter_counts_non_trivial(self):
        """Sanity-check that regex extraction captures both nodes' parameter tables."""
        self.assertGreaterEqual(len(self.localizer_params), 90)
        self.assertGreaterEqual(len(self.mapper_params), 80)

    def test_localizer_yamls_match_declared_params(self):
        """Every key in config/localizer*.yaml must be declared in LocalizerNode."""
        for yp in sorted((REPO_ROOT / 'config').glob('localizer*.yaml')):
            yparams = extract_yaml_params(yp)
            self.assertGreater(len(yparams), 0, f'{yp.name} parsed 0 keys')
            undeclared = sorted(set(yparams) - self.localizer_params)
            self.assertEqual(
                undeclared, [],
                f'{yp.relative_to(REPO_ROOT)} has undeclared localizer params: {undeclared}',
            )

    def test_mapper_yamls_match_declared_params(self):
        """Every key in config/mapper*.yaml must be declared in MapperNode."""
        for yp in sorted((REPO_ROOT / 'config').glob('mapper*.yaml')):
            yparams = extract_yaml_params(yp)
            self.assertGreater(len(yparams), 0, f'{yp.name} parsed 0 keys')
            undeclared = sorted(set(yparams) - self.mapper_params)
            self.assertEqual(
                undeclared, [],
                f'{yp.relative_to(REPO_ROOT)} has undeclared mapper params: {undeclared}',
            )

    def test_profile_yamls_match_declared_params(self):
        """Every key in config/profiles/*.yaml must exist in LocalizerNode or MapperNode."""
        profiles_dir = REPO_ROOT / 'config' / 'profiles'
        for yp in sorted(profiles_dir.glob('*.yaml')):
            yparams = extract_yaml_params(yp)
            self.assertGreater(len(yparams), 0, f'{yp.name} parsed 0 keys')
            undeclared = sorted(set(yparams) - self.all_params)
            self.assertEqual(
                undeclared, [],
                f'{yp.relative_to(REPO_ROOT)} has undeclared profile params: {undeclared}',
            )

    def test_no_duplicate_keys_within_yaml(self):
        """Detect accidental duplicate keys in any config YAML file."""
        for yp in sorted((REPO_ROOT / 'config').rglob('*.yaml')):
            seen = {}
            in_params = False
            base_indent = None
            dups = []
            for lineno, raw in enumerate(yp.read_text(encoding='utf-8').splitlines(), 1):
                stripped = raw.strip()
                if not stripped or stripped.startswith('#'):
                    continue
                if stripped == 'ros__parameters:':
                    in_params = True
                    base_indent = None
                    continue
                if not in_params:
                    continue
                m = _YAML_KEY_RE.match(raw)
                if m:
                    indent = len(m.group(1))
                    if base_indent is None:
                        base_indent = indent
                    if indent == base_indent:
                        key = m.group(2)
                        if key in seen:
                            dups.append((key, seen[key], lineno))
                        seen[key] = lineno
            self.assertEqual(
                dups, [],
                f'{yp.relative_to(REPO_ROOT)} has duplicate keys: {dups}',
            )


if __name__ == '__main__':
    unittest.main()
