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

"""End-to-end tests for scan_mapper_dataset_eval and tools/eval_public_datasets.py."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from tools import eval_public_datasets as epd


def _ray_box_distance(x, y, ang, w, h):
    """Exact ray intersection distance from (x, y) inside rectangle [0, w] x [0, h]."""
    dx = math.cos(ang)
    dy = math.sin(ang)
    best = 30.0
    if abs(dx) > 1e-9:
        for bx in (0.0, w):
            t = (bx - x) / dx
            if t > 0.05:
                iy = y + t * dy
                if 0.0 <= iy <= h:
                    best = min(best, t)
    if abs(dy) > 1e-9:
        for by in (0.0, h):
            t = (by - y) / dy
            if t > 0.05:
                ix = x + t * dx
                if 0.0 <= ix <= w:
                    best = min(best, t)
    return best


def _write_synthetic_clf_fixture(tmp_dir):
    """Generate a deterministic Carmen .clf + .relations + TUM GT rectangular room fixture."""
    clf_path = Path(tmp_dir) / 'synth_room.clf'
    rel_path = Path(tmp_dir) / 'synth_room.relations'
    gt_path = Path(tmp_dir) / 'synth_room_gt.txt'

    w, h = 12.0, 10.0
    poses = []
    # 沿房间内部走一个闭合 L 型往返轨迹（共 40 帧）
    for i in range(20):
        poses.append((2.0 + 0.35 * i, 2.5, 0.0))
    for i in range(20):
        poses.append((8.65, 2.5 + 0.25 * i, math.pi / 2.0))

    n_beams = 180
    ang_inc = math.pi / n_beams
    clf_lines = []
    gt_lines = []
    for idx, (x, y, th) in enumerate(poses):
        stamp = 1000.0 + idx * 0.2
        ranges = []
        for b in range(n_beams):
            a = th - 0.5 * math.pi + b * ang_inc
            ranges.append(f'{_ray_box_distance(x, y, a, w, h):.4f}')
        r_str = ' '.join(ranges)
        clf_lines.append(
            f'FLASER {n_beams} {r_str} {x:.4f} {y:.4f} {th:.4f} '
            f'{x:.4f} {y:.4f} {th:.4f} {stamp:.4f} host {stamp:.4f}'
        )
        gt_lines.append(
            f'{stamp:.4f} {x:.4f} {y:.4f} 0.0 0.0 0.0 '
            f'{math.sin(0.5 * th):.6f} {math.cos(0.5 * th):.6f}'
        )

    # 构造 2 条真实相对位姿关系
    rel_lines = []
    for i1, i2 in ((0, 15), (15, 35)):
        x1, y1, th1 = poses[i1]
        x2, y2, th2 = poses[i2]
        dx_w = x2 - x1
        dy_w = y2 - y1
        c1, s1 = math.cos(th1), math.sin(th1)
        dx = c1 * dx_w + s1 * dy_w
        dy = -s1 * dx_w + c1 * dy_w
        dth = math.atan2(math.sin(th2 - th1), math.cos(th2 - th1))
        rel_lines.append(
            f'{1000.0 + i1 * 0.2:.4f} {1000.0 + i2 * 0.2:.4f} '
            f'{dx:.5f} {dy:.5f} 0.0 0.0 0.0 {dth:.5f}'
        )

    clf_path.write_text('\n'.join(clf_lines) + '\n', encoding='utf-8')
    rel_path.write_text('\n'.join(rel_lines) + '\n', encoding='utf-8')
    gt_path.write_text('\n'.join(gt_lines) + '\n', encoding='utf-8')
    return clf_path, rel_path, gt_path


class TestEvalPublicDatasets(unittest.TestCase):
    """Verify offline C++ evaluator and Python GOAT comparator end-to-end."""

    def test_gate_requires_real_measurements(self):
        """Reject absent, unaligned, insufficient and non-finite ground truth metrics."""
        limits = {'max_rel_trans_mean_m': 0.08}
        for rels in (None, {}, {'total': 1, 'evaluated': 0, 'trans_mean_m': 0.0},
                     {'total': 100, 'evaluated': 1, 'trans_mean_m': 0.0},
                     {'total': 1, 'evaluated': 1, 'trans_mean_m': float('nan')},
                     {'total': 1, 'evaluated': 1, 'trans_mean_m': float('inf')}):
            with self.subTest(rels=rels):
                self.assertTrue(epd.evaluate_ci_gate({'relations': rels}, limits))
        for ate in (None, {'total': 1, 'matched': 1, 'rmse_m': 0.0},
                    {'total': 4, 'matched': 2, 'rmse_m': 0.0}):
            with self.subTest(ate=ate):
                self.assertTrue(epd.evaluate_ci_gate({'ate': ate}, {'max_ate_rmse_m': 0.1}))

    def test_cli_rejects_missing_and_unmatched_gt(self):
        """A requested bound must never pass on missing or zero-overlap references."""
        evaluator = os.environ.get('SCAN_SLAM_DATASET_EVAL_BIN')
        if not evaluator:
            self.skipTest('SCAN_SLAM_DATASET_EVAL_BIN not set')
        with tempfile.TemporaryDirectory() as tmp:
            clf, rel, gt = _write_synthetic_clf_fixture(tmp)
            rel.write_text('1 2 1 0 0 0 0 0\n')
            gt.write_text('1 0 0 0 0 0 0 1\n')
            common = ['--eval-bin', evaluator, '--input', str(clf), '--ci-gate']
            for flag, name, path in [('--max-rel-trans', '--relations', rel),
                                     ('--max-ate-rmse', '--gt-tum', gt)]:
                args = common + [flag, '0.01']
                self.assertEqual(epd.main(args), 4)
                self.assertEqual(epd.main(args + [name, str(path)]), 4)

    def test_synthetic_clf_relations_and_ate_ci_gate(self):
        """Run full CLI pipeline on synthetic Carmen .clf + .relations + TUM GT."""
        eval_bin = os.environ.get('SCAN_SLAM_DATASET_EVAL_BIN', '')
        if not eval_bin:
            self.skipTest('SCAN_SLAM_DATASET_EVAL_BIN not set')

        with tempfile.TemporaryDirectory() as tmp:
            clf_path, rel_path, gt_path = _write_synthetic_clf_fixture(tmp)
            rep_md = Path(tmp) / 'report.md'
            rep_json = Path(tmp) / 'report.json'
            rc = epd.main([
                '--eval-bin', eval_bin,
                '--input', str(clf_path),
                '--relations', str(rel_path),
                '--gt-tum', str(gt_path),
                '--profile', 'pro',
                '--report-md', str(rep_md),
                '--report-json', str(rep_json),
                '--ci-gate',
                '--max-ate-rmse', '0.15',
                '--max-rel-trans', '0.15',
            ])
            self.assertEqual(rc, 0)
            data = json.loads(rep_json.read_text(encoding='utf-8'))
            self.assertEqual(len(data['entries']), 1)
            res = data['entries'][0]['result']
            self.assertEqual(res['frames'], 40)
            self.assertEqual(res['relations']['evaluated'], 2)
            self.assertLess(res['relations']['trans_mean_m'], 0.10)
            self.assertLess(res['ate']['rmse_m'], 0.10)
            self.assertIn('scan_slam', rep_md.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
