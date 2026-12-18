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

"""Check the optimized mapper trajectory against the pinned 6671-scan recording."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COUNT = 6671
RADIUS = 0.15
SHA256 = '476aa1457fe81cfe68fbd8c31e223b8c7fa51093a428cca355fdd425e1334521'


def load_scans(path):
    """Read XY endpoints and wheel poses from the SHA-verified SLOCRAW1 fixture."""
    import numpy as np
    from tools import inspect_recording as raw

    scans, poses, times = [], [], []
    with path.open('rb') as stream:
        stream.seek(raw.FILE_HEADER_SIZE)
        while header := stream.read(raw.REC_HEADER_SIZE):
            kind, flags, _, size = struct.unpack(raw.REC_HEADER_FMT, header)
            payload = stream.read(size)
            stream.seek(raw.CRC_SIZE, 1)
            if kind != raw.REC_RAW_SCAN:
                continue
            if not flags & raw.FLAG_HAVE_ODOM:
                raise ValueError('Missing scan odometry')
            stamp, x, y, yaw, count = struct.unpack_from('<ddddI', payload)
            points = np.frombuffer(payload, '<f4', 2 * count, offset=36).reshape(-1, 2)
            scans.append(points[(points ** 2).sum(axis=1) > 0.01])
            times.append(stamp)
            poses.append((x, y, yaw))
    return np.asarray(times), np.asarray(poses), scans


def wheel_pairs(times, poses):
    """Select the same revisit pairs independently of the estimated trajectory."""
    import numpy as np
    from scipy.spatial.distance import cdist

    ids = np.arange(0, len(times), 10)
    xy = poses[ids, :2]
    distances = cdist(xy, xy)
    distances[np.abs(times[ids, None] - times[None, ids]) < 60] = np.inf
    nearest = distances.argmin(axis=1)
    return [(ids[i], ids[j]) for i, j in enumerate(nearest)
            if i < j and distances[i, j] <= 1.0 and nearest[j] == i]


def occupied(folder):
    import numpy as np
    from tools.analyze_map_zones import load_ros_map

    grid = load_ros_map(str(folder / 'map.yaml'))
    cells = np.frombuffer(grid.cells, dtype=np.uint8).reshape(grid.height, grid.width)
    y, x = np.nonzero(cells == 100)
    if not len(x) or grid.resolution != 0.05:
        raise ValueError('Missing occupied cells or unexpected resolution')
    centers = (np.column_stack((x, y)) + 0.5) * grid.resolution
    return centers + [grid.origin_x, grid.origin_y]


def compare_runs(first, second):
    """Use fixed world coordinates and timestamps, without post-alignment."""
    import numpy as np
    from scipy.spatial import cKDTree

    def agreement(a, b):
        distances = cKDTree(a).query(b)[0]
        return float(np.mean(distances <= 0.05 + 1e-9))

    traj_a, walls_a = first
    traj_b, walls_b = second
    distance = np.linalg.norm(traj_a[:, 1:3] - traj_b[:, 1:3], axis=1)
    yaw_a = np.arctan2(traj_a[:, 6], traj_a[:, 7])
    yaw_b = np.arctan2(traj_b[:, 6], traj_b[:, 7])
    angle = np.abs(np.angle(np.exp(2j * (yaw_a - yaw_b))))
    return {
        'wall_agreement': min(agreement(walls_a, walls_b), agreement(walls_b, walls_a)),
        'trajectory_rms': float(np.sqrt(np.mean(distance ** 2))),
        'trajectory_peak': float(np.max(distance)),
        'yaw_peak': float(np.max(angle)),
    }


def check_consistency(metrics):
    # A high mean overlap alone can hide a displaced corridor or a single jump.
    if not metrics['wall_agreement'] >= 0.98:
        raise ValueError('Wall mismatch across schedules')
    if not (metrics['trajectory_rms'] <= 0.02 and metrics['trajectory_peak'] <= RADIUS
            and metrics['yaw_peak'] <= 0.05):
        raise ValueError('Trajectory mismatch across schedules')


def support(scans, trajectory, pairs, folder):
    """Measure raw endpoint support without using the mapper's match score."""
    import numpy as np
    from scipy.spatial import cKDTree

    walls = cKDTree(occupied(folder))

    def project(i):
        yaw = 2 * math.atan2(trajectory[i, 6], trajectory[i, 7])
        c, s = math.cos(yaw), math.sin(yaw)
        return scans[i] @ np.array([[c, s], [-s, c]]) + trajectory[i, 1:3]

    def hits(tree, points):
        return np.count_nonzero(tree.query(points, distance_upper_bound=RADIUS + 1e-9)[0]
                                <= RADIUS)

    counts = np.array([(hits(walls, project(i)), len(scan)) for i, scan in enumerate(scans)])

    def ratio(rows):
        matched, total = rows.sum(axis=0)
        return float(matched) / total

    matched, total = 0, 0
    for i, j in pairs:
        a, b = project(i), project(j)
        matched += hits(cKDTree(a), b) + hits(cKDTree(b), a)
        total += len(a) + len(b)
    return {
        'full': ratio(counts),
        'corridor': ratio(counts[3990:4522]),
        'tail': ratio(counts[6000:]),
        'revisit': matched / total,
    }


def check_quality(metrics):
    # Keep separate floors: good corridor scans must not mask a broken last revisit.
    floors = {'full': 0.84, 'corridor': 0.92, 'tail': 0.80, 'revisit': 0.68}
    failed = [f'{key}={metrics[key]:.4f} < {floor}' for key, floor in floors.items()
              if not metrics[key] >= floor]
    if failed:
        raise ValueError(', '.join(failed))


class TestMapperGate(unittest.TestCase):

    def test_consistency_gate_checks_local_jumps_and_wall_coverage(self):
        good = {'wall_agreement': 0.999, 'trajectory_rms': 0.001,
                'trajectory_peak': 0.015, 'yaw_peak': 0.02}
        check_consistency(good)
        for key in good:
            value = 0.8 if key == 'wall_agreement' else 0.2
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_consistency({**good, key: value})

    def test_each_segment_has_its_own_floor(self):
        good = {'full': 0.88, 'corridor': 0.93, 'tail': 0.82, 'revisit': 0.69}
        check_quality(good)
        for key in good:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_quality({**good, key: 0.45})


@unittest.skipUnless(os.getenv('SCAN_SLAM_RK_REPLAY_DIR'), 'External RK recording not configured')
class TestMapperRecording(unittest.TestCase):

    def test_revisit(self):
        import numpy as np

        fixture = Path(os.environ['SCAN_SLAM_RK_REPLAY_DIR']).resolve() / 'merged.slocraw'
        digest = hashlib.sha256()
        with fixture.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        self.assertEqual(digest.hexdigest(), SHA256)
        exe = Path(os.getenv('SCAN_SLAM_DATASET_EVAL_BIN', 'build/scan_mapper_dataset_eval'))
        times, poses, scans = load_scans(fixture)
        self.assertEqual(len(times), COUNT)
        pairs = wheel_pairs(times, poses)
        self.assertEqual(len(pairs), 48)

        def replay(folder, period):
            folder.mkdir()
            subprocess.run([exe.resolve(), '--input', fixture, '--profile', 'pro', '--realtime',
                            '--map-publish-period-s', period, '--map-out', 'map',
                            '--traj-out', 'trajectory.tum', '--json-out', 'summary.json',
                            '--algo-csv', 'frames.csv'], cwd=folder, timeout=900, check=True)
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['frames'], COUNT)
            self.assertEqual(summary['worker_dropped'], 0)
            self.assertEqual(summary['dropped_late_scans'], 0)
            self.assertEqual(summary['mode'], 'async')
            self.assertEqual(summary['playback_rate'], 1)
            self.assertTrue(summary['realtime_sim'])
            traj = np.loadtxt(folder / 'trajectory.tum')
            self.assertEqual(traj.shape, (COUNT, 8))
            self.assertTrue(np.isfinite(traj).all())
            np.testing.assert_allclose(traj[:, 0], times, rtol=0, atol=1e-6)
            # Across the loop after keyframe 858 the wheels travel < 6 cm
            # per scan. Reusing the insertion-time anchor caused a spurious
            # 17-19 cm step in the optimized export at varying delivery times.
            steps = np.linalg.norm(np.diff(traj[4429:4435, 1:3], axis=0), axis=1)
            self.assertLess(float(steps.max()), 0.12)
            with (folder / 'frames.csv').open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), COUNT)
            online = np.array([[float(r['pose_x']), float(r['pose_y'])] for r in rows])
            # A false local loop used to move the robot by >2 m in one scan at frame 6190.
            step = np.linalg.norm(np.diff(online[6000:], axis=0), axis=1)
            self.assertLess(float(step.max()), 0.50)
            metrics = support(scans, traj, pairs, folder)
            print('Mapper replay', period, metrics, 'max tail step', float(step.max()))
            check_quality(metrics)
            return traj, occupied(folder)

        with tempfile.TemporaryDirectory() as tmp:
            # Keep the 1x input clock and change only the asynchronous map
            # publication cadence to vary the overlap with loop processing.
            first = replay(Path(tmp) / 'normal', '1')
            second = replay(Path(tmp) / 'frequent', '0.25')
            metrics = compare_runs(first, second)
            print('Mapper consistency', metrics)
            check_consistency(metrics)


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    unittest.main()
