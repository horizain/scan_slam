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

"""Verify directed acyclic include dependencies across scan_slam layers."""

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent

_INCLUDE_RE = re.compile(r'#include\s*["<]scan_slam/([^/]+)/([^">]+)[">]')

# Allowed outgoing layer dependencies per docs/architecture.md.
# Compatibility forwarding headers live in their legacy directories but forward
# strictly downward to canonical headers in common/ or map/, so they also obey
# these rules without exceptions.
ALLOWED_DEPS = {
    'common': {'common'},
    'governor': {'common', 'governor'},
    'matching': {'common', 'matching'},
    'map': {'common', 'matching', 'map'},
    'localizer': {'common', 'governor', 'matching', 'map', 'localizer'},
    'mapper': {'common', 'governor', 'matching', 'map', 'mapper'},
    'ros': {'common', 'governor', 'matching', 'map', 'localizer', 'mapper', 'ros'},
}


class ArchitectureDependencyTest(unittest.TestCase):
    """Enforce one-way include boundaries between core and ROS layers."""

    def test_layer_include_boundaries(self):
        """Fail if any header or source violates ALLOWED_DEPS."""
        violations = []
        for root_rel in ('include/scan_slam', 'src'):
            root_dir = REPO_ROOT / root_rel
            if not root_dir.is_dir():
                continue
            for path in sorted(root_dir.rglob('*')):
                if path.suffix not in ('.hpp', '.h', '.cpp'):
                    continue
                rel_parts = path.relative_to(root_dir).parts
                if len(rel_parts) < 2:
                    continue
                src_layer = rel_parts[0]
                if src_layer not in ALLOWED_DEPS:
                    continue
                allowed = ALLOWED_DEPS[src_layer]
                text = path.read_text(encoding='utf-8')
                for lineno, line in enumerate(text.splitlines(), start=1):
                    match = _INCLUDE_RE.search(line)
                    if not match:
                        continue
                    dst_layer, dst_file = match.group(1), match.group(2)
                    if dst_layer not in allowed:
                        rel_path = path.relative_to(REPO_ROOT)
                        violations.append(
                            f'{rel_path}:{lineno}: {src_layer} -> {dst_layer} '
                            f'(#include "scan_slam/{dst_layer}/{dst_file}")'
                        )
        self.assertEqual(
            violations,
            [],
            'Architecture layer dependency violations found:\n' + '\n'.join(violations),
        )


if __name__ == '__main__':
    unittest.main()
