#!/usr/bin/env python3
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

"""Unit tests for tools/eval_localizer_gt.py."""

import json
import math
from pathlib import Path
import tempfile
import unittest

from tools import eval_localizer_gt as elg


class TestEvalLocalizerGt(unittest.TestCase):
    """Verify ATE, RPE, false-lock detection, and CI gate enforcement."""

    def test_clean_tracking_passes_ci_gate(self):
        """Clean trajectory within 2 cm error passes strict CI gate."""
        with tempfile.TemporaryDirectory() as tmp:
            est_csv = Path(tmp) / 'est.csv'
            gt_tum = Path(tmp) / 'gt.txt'
            rep_json = Path(tmp) / 'rep.json'
            rep_md = Path(tmp) / 'rep.md'

            est_lines = ['frame,stamp_s,x,y,theta,state']
            gt_lines = []
            for i in range(20):
                t = 100.0 + i * 0.1
                x = 1.0 + i * 0.2
                y = 2.0
                th = 0.1
                est_lines.append(
                    f'{i},{t:.3f},{x + 0.015:.4f},{y - 0.01:.4f},{th + 0.005:.4f},TRACKING'
                )
                gt_lines.append(
                    f'{t:.3f} {x:.4f} {y:.4f} 0.0 0.0 0.0 '
                    f'{math.sin(0.5 * th):.6f} {math.cos(0.5 * th):.6f}'
                )
            est_csv.write_text('\n'.join(est_lines) + '\n', encoding='utf-8')
            gt_tum.write_text('\n'.join(gt_lines) + '\n', encoding='utf-8')

            rc = elg.main([
                '--est-csv', str(est_csv),
                '--gt', str(gt_tum),
                '--report-json', str(rep_json),
                '--report-md', str(rep_md),
                '--ci-gate',
                '--max-ate-p95', '0.05',
                '--max-yaw-p95-deg', '1.0',
                '--max-false-locks', '0',
                '--min-tracking-ratio', '0.99',
            ])
            self.assertEqual(rc, 0)
            data = json.loads(rep_json.read_text(encoding='utf-8'))
            self.assertEqual(data['false_locks'], 0)
            self.assertLess(data['ate_trans_m']['p95'], 0.03)
            self.assertIn('False Locks', rep_md.read_text(encoding='utf-8'))

    def test_false_lock_trips_ci_gate(self):
        """A single TRACKING frame 5 m off reference must trip false-lock CI gate."""
        with tempfile.TemporaryDirectory() as tmp:
            est_csv = Path(tmp) / 'est.csv'
            gt_csv = Path(tmp) / 'gt.csv'
            est_csv.write_text(
                'frame,stamp_s,x,y,theta,state\n'
                '0,1.0,1.0,2.0,0.0,TRACKING\n'
                '1,1.1,6.5,2.0,0.0,TRACKING\n',
                encoding='utf-8',
            )
            gt_csv.write_text(
                'stamp_s,x,y,theta\n'
                '1.0,1.0,2.0,0.0\n'
                '1.1,1.1,2.0,0.0\n',
                encoding='utf-8',
            )
            rc = elg.main([
                '--est-csv', str(est_csv),
                '--gt', str(gt_csv),
                '--ci-gate',
                '--max-false-locks', '0',
            ])
            self.assertEqual(rc, 1)


if __name__ == '__main__':
    unittest.main()
