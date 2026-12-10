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

"""Unit tests for scan_slam_ctl.py support-bundle packaging."""

import json
import os
import sys
import tarfile
import tempfile
import time
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'tools'))

import scan_slam_ctl  # noqa: E402


class SupportBundleTest(unittest.TestCase):
    """Verify support-bundle collects manifest and recent blackbox files cleanly."""

    def test_create_support_bundle_with_blackboxes(self):
        """Create a support bundle with mock .slocbb files and inspect archive contents."""
        with tempfile.TemporaryDirectory() as tmp:
            bb_dir = os.path.join(tmp, 'bb')
            os.makedirs(bb_dir, exist_ok=True)
            for idx in range(4):
                fp = os.path.join(bb_dir, f'case_{idx}.slocbb')
                with open(fp, 'wb') as fh:
                    fh.write(f'SLOCBB_{idx}'.encode('ascii'))
                os.utime(fp, (time.time() - (10 - idx), time.time() - (10 - idx)))

            out_tgz = os.path.join(tmp, 'bundle.tar.gz')
            res = scan_slam_ctl.create_support_bundle(
                out_path=out_tgz,
                sock_path=os.path.join(tmp, 'missing.sock'),
                blackbox_dir=bb_dir,
                max_blackbox=2,
                journal_lines=0,
                include_dmesg=False,
            )
            self.assertTrue(res['ok'])
            self.assertTrue(os.path.isfile(out_tgz))
            self.assertGreater(res['size_bytes'], 0)

            with tarfile.open(out_tgz, 'r:gz') as tar:
                names = tar.getnames()
                manifest_names = [n for n in names if n.endswith('/manifest.json')]
                self.assertEqual(len(manifest_names), 1)
                manifest = json.loads(tar.extractfile(manifest_names[0]).read().decode('utf-8'))
                self.assertTrue(manifest['ok'])
                bb_archived = sorted(
                    os.path.basename(n) for n in names if n.endswith('.slocbb')
                )
                self.assertEqual(bb_archived, ['case_2.slocbb', 'case_3.slocbb'])


if __name__ == '__main__':
    unittest.main()
