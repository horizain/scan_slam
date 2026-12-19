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

"""Guard real 1x replays using independent gyro and wheel heading checks."""

import csv
import hashlib
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import unittest


FIXTURE = {
    'merged.slocraw': '476aa1457fe81cfe68fbd8c31e223b8c7fa51093a428cca355fdd425e1334521',
    'map.yaml': '94453bbc4e2ef1413e2a90489738aa4d32ab71161d960ff7a435c880887f9861',
    'map.pgm': 'c4f3ff49f514cb2f1e69098418f8c2d0e197a3dd5052d9ea8b8c1723a2cfecc3',
}
COLD = (1330, 3458, 3591, 3857, 3990, 4123, 4389, 4655, 4788)
COLD_CORRIDOR = (3857, 3990, 4123, 4389)
SHIFTED = (1330, 3857, 3927, 3990, 4005, 4069, 4123, 4192, 4233, 4256, 4274,
           4315, 4333, 4356, 4389, 4438, 4479)
LOSSES = (4509, 4520, 4521, 4522, 4533, 4545)
STRIDE = 133
COUNT = 6671
HARD = range(3325, 4921)
CORRIDOR = (3990, 4123, 4256, 4389)
REQUESTS = tuple(range(0, COUNT - STRIDE // 2, STRIDE))


def sweep_starts():
    """Return the request order, including all nine standard starts."""
    ids = sorted(set(range(0, COUNT - STRIDE + 1, STRIDE)) |
                 set(range(13, COUNT - STRIDE + 1, 59)) |
                 set(range(3331, 4801, 41)) | set(range(3705, 4655, 12)))
    first = ids.index(4123)
    return ids[first:] + ids[:first]


def angle(delta):
    return abs(math.remainder(delta, math.tau))


def read_trace(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return [{k: v if k == 'state' else float(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]


def check_pose(row, before):
    """Reject contradictions only when both traces disagree with the reported pose."""
    turned = row['yaw'] - before['yaw']
    if (before['a'] < 0.2 and angle(turned - row['gyro'] + before['gyro']) > 2.8 and
            angle(turned - row['oyaw'] + before['oyaw']) > 2.8):
        raise ValueError(f"Reversed against wheel and gyro at {row['idx']}")
    if row['a'] > 1 and angle(row['yaw'] - row['oyaw']) > 1:
        raise ValueError(f"Heading disagreement at {row['idx']}")
    # Mapping and wheel frames start together in this specific recording.
    # Recorded mapper output alone can differ from the optimized map by 2.8 m.
    if row['d'] > 5 and math.hypot(row['x'] - row['ox'], row['y'] - row['oy']) > 5:
        raise ValueError(f"Position disagreement at {row['idx']}")


def accepted(row):
    # A match can update the pose while recovery is still DEGRADED.
    return row['ok'] == 1


def tracking(row):
    return accepted(row) and row['state'] == 'T'


def longest_gap(rows):
    """Measure uninterrupted gaps across requests, including both ends of the trace."""
    start = None
    longest = 0
    for row in rows:
        if not tracking(row) and start is None:
            start = row['t']
        if start is not None:
            longest = max(longest, row['t'] - start)
            if tracking(row):
                start = None
    return longest


def check_corridor(row, previous):
    """Check both wheel drift and changes of map-to-odom between accepted poses."""
    if (math.hypot(row['x'] - row['ox'], row['y'] - row['oy']) > 2 or
            angle(row['yaw'] - row['oyaw']) > 0.25):
        raise ValueError(f"Corridor offset at {row['idx']}")
    if previous is None:
        return
    theta = previous['yaw'] - previous['oyaw']
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = row['ox'] - previous['ox'], row['oy'] - previous['oy']
    x = previous['x'] + c * dx - s * dy
    y = previous['y'] + s * dx + c * dy
    turn = row['yaw'] - previous['yaw']
    if (math.hypot(row['x'] - x, row['y'] - y) > 1 or
            angle(turn - row['oyaw'] + previous['oyaw']) > 0.2 or
            angle(turn - row['gyro'] + previous['gyro']) > 0.2):
        raise ValueError(f"Corridor discontinuity at {row['idx']}")


class MotionChecks:
    """Keep continuity across accepted poses and across confirmed tracking frames."""

    def __init__(self):
        self.previous = self.last_tracking = None

    def check(self, row, before, corridor=True):
        if not accepted(row):
            return
        check_pose(row, before)
        if corridor:
            check_corridor(row, self.previous)
        if tracking(row):
            # An intermediate degraded pose must not mask a jump between two T frames.
            if (corridor and self.last_tracking is not None and
                    self.last_tracking is not self.previous):
                check_corridor(row, self.last_tracking)
            self.last_tracking = row
        self.previous = row


def compare_continuous(rows, continuous, starts=COLD, length=STRIDE):
    """Compare all mutually accepted poses, counting only shared tracking as overlap."""
    for i, start in enumerate(starts):
        overlap = 0
        for row in rows[i * length:(i + 1) * length]:
            reference = continuous[int(row['idx'])]
            if not (accepted(row) and accepted(reference)):
                continue
            if tracking(row) and tracking(reference):
                overlap += 1
            if (math.hypot(row['x'] - reference['x'], row['y'] - reference['y']) > 1 or
                    angle(row['yaw'] - reference['yaw']) > 0.2):
                raise ValueError(f"Cold and continuous tracks diverge at {row['idx']}")
        if not overlap and (start in COLD_CORRIDOR or starts == LOSSES):
            raise ValueError(f'No common tracking at {start}')


def check_corridor_windows(rows, follow=False):
    """Check all accepted poses, including any loss after the initial confirmation."""
    length = 2 * STRIDE if follow else STRIDE
    starts = COLD_CORRIDOR if follow else LOSSES
    if len(rows) != len(starts) * length:
        raise ValueError('Incomplete corridor trace')
    summary = {}
    for j, start in enumerate(starts):
        window = rows[j * length:(j + 1) * length]
        if ([r['idx'] for r in window] != list(range(start, start + length)) or
                [r['req'] for r in window] != [1] + [0] * (length - 1)):
            raise ValueError(f'Invalid corridor request or frames at {start}')
        motion = MotionChecks()
        streak = best = 0
        for i, row in enumerate(window):
            if not all(math.isfinite(v) for k, v in row.items() if k != 'state'):
                raise ValueError('Nonfinite output')
            motion.check(row, window[0])
            if tracking(row):
                streak += 1
                if i < STRIDE:
                    best = max(best, streak)
            else:
                streak = 0
        if best < 3:
            raise ValueError(f'Late or transient fix at {start}')
        summary[start] = sum(map(tracking, window[STRIDE:] if follow else window))
        if start == 4389:
            # The old lock dropped at 4507 and did not return until 4544.
            turn = [r for r in window if 4490 <= r['idx'] <= 4544]
            if any(r['state'] != 'T' for r in turn) or sum(map(tracking, turn)) < 50:
                raise ValueError('Tracking lost around 4500')
    return summary


def measure(rows, cold, hard=False, independent_starts=None, hard_runs=None):
    """Count every scheduled request, including denied and unresolved requests."""
    starts = COLD if cold else REQUESTS
    if independent_starts is not None:
        if not cold or hard:
            raise ValueError('Custom windows require independent cold starts')
        starts = independent_starts
    expected = ([i for j in starts for i in range(j, j + STRIDE)] if cold
                else list(range(COUNT)))
    if hard:
        starts = range(HARD.start, HARD.stop, STRIDE)
        expected = list(HARD)
    if [r['idx'] for r in rows] != expected:
        raise ValueError('Missing, duplicate or out-of-order frames')
    if [r['idx'] for r in rows if r['req']] != list(starts):
        raise ValueError('Unexpected request schedule')
    for r in rows:
        if not all(math.isfinite(v) for k, v in r.items() if k != 'state'):
            raise ValueError('Nonfinite output')
    windows = {r['idx']: i for i, r in enumerate(rows) if r['req']}
    latencies, aligned, missed = [], [], []
    stable = []
    motion = MotionChecks()
    for i, start in enumerate(starts):
        pos = windows[start]
        end = windows[starts[i + 1]] if i + 1 < len(starts) else len(rows)
        origin = rows[pos]
        before = rows[pos - 1] if pos and not cold else origin
        if cold:
            motion = MotionChecks()
        corridor = cold or CORRIDOR[0] <= start <= CORRIDOR[-1] + STRIDE
        locked = []
        streak = 0
        confirmed = None
        for row in rows[pos:end]:
            motion.check(row, before, corridor)
            if not tracking(row):
                streak = 0
                continue
            locked.append(row)
            streak += 1
            if streak == 3 and confirmed is None:
                confirmed = row
        # A shifted start in a featureless corridor may safely abstain. Positive
        # controls must still recover with the wheel origin reset.
        # A missing first fix at 3325 must not improve the hard-segment P95.
        required = hard or (not cold and start in CORRIDOR) or (
            independent_starts is not None and start in COLD)
        if required and (origin['req'] != 1 or confirmed is None):
            raise ValueError(f'No sustained recovery at {start}')
        if origin['req'] != 1 or not locked:
            missed.append(start)
            continue
        lock = locked[0]
        latency = (lock['t'] - origin['t']) * 1000 + lock['end_lag_ms'] - origin['start_lag_ms']
        latencies.append(latency)
        if confirmed is not None:
            stable.append((confirmed['t'] - origin['t']) * 1000 +
                          confirmed['end_lag_ms'] - origin['start_lag_ms'])
        if lock['d'] < 0.30 and lock['a'] < 0.20:
            aligned.append(latency)
    if not aligned:
        raise ValueError('No reference-aligned locks')
    if hard and hard_runs is not None:
        hard_runs.append((latencies, stable))

    def q(data):
        if len(data) == 1:
            return data * 99
        return statistics.quantiles(data, n=100, method='inclusive')

    return {
        'recovered': len(latencies),
        'stable': len(stable),
        'stable_p95_ms': q(stable)[94] if stable else None,
        'longest_gap_s': None if cold else longest_gap(rows),
        'aligned': len(aligned),
        'missed': missed,
        'p95_ms': q(latencies)[94],
        'aligned_p95_ms': q(aligned)[94],
        'p99_scan_ms': q([r['scan_ms'] for r in rows])[98],
        'late': sum(0 < r['next_ms'] < r['end_lag_ms'] for r in rows),
    }


def check_hard_tail(runs):
    """Catch a recurring slow start hidden by each 12-sample P95."""
    if len(runs) != 3 or any(len(values) != len(HARD) // STRIDE
                             for run in runs for values in run):
        raise ValueError('Expected three complete hard runs')
    # Three 1x RK3588 runs of #170 gave 9.102 s and 9.262 s respectively.
    for i, limit_ms in enumerate((9100, 9260)):
        values = [v for run in runs for v in run[i]]
        if statistics.quantiles(values, n=100, method='inclusive')[94] >= limit_ms:
            raise ValueError('Pooled hard recovery P95 exceeded baseline')


class TestReplayChecks(unittest.TestCase):

    def test_pooled_hard_tail_catches_a_recurring_slow_start(self):
        fast = ([3000] * 12, [3200] * 12)
        slow = ([9700] + [2000] * 11, [9900] + [2200] * 11)
        self.assertLess(statistics.quantiles(slow[0], n=100, method='inclusive')[94], 7890)
        check_hard_tail([fast, fast, slow])
        with self.assertRaisesRegex(ValueError, 'Pooled'):
            check_hard_tail([slow] * 3)
        with self.assertRaisesRegex(ValueError, 'Pooled'):
            check_hard_tail([(fast[0], slow[1])] * 3)
        with self.assertRaisesRegex(ValueError, 'complete'):
            check_hard_tail([fast, fast, (fast[0], fast[1][1:])])

    def test_degraded_pose_after_loss_is_checked_but_not_counted(self):
        full = [{'state': 'T', 'ok': 1, 'x': 0, 'y': 0, 'yaw': 0}] * COUNT
        for follow, starts in ((True, COLD_CORRIDOR), (False, LOSSES)):
            length = 2 * STRIDE if follow else STRIDE
            rows = [{'idx': i, 'req': int(i == start), 'state': 'T', 'ok': 1,
                     'x': 0, 'y': 0, 'yaw': 0, 'ox': 0, 'oy': 0, 'oyaw': 0,
                     'gyro': 0, 'a': 0, 'd': 0}
                    for start in starts for i in range(start, start + length)]
            # Put the loss in the part of each window used for the frame count.
            j = length - STRIDE + 10
            for row in rows[j - 5:j]:
                row.update(ok=0, x=10, d=10)
            rows[j - 1]['state'] = rows[j]['state'] = 'D'
            with self.subTest(follow=follow):
                self.assertEqual(check_corridor_windows(rows, follow)[starts[0]], STRIDE - 6)
                compare_continuous(rows, full, starts, length)
                rows[j].update(x=10, d=10)
                with self.assertRaisesRegex(ValueError, 'Position disagreement'):
                    check_corridor_windows(rows, follow)
                with self.assertRaisesRegex(ValueError, 'diverge'):
                    compare_continuous(rows, full, starts, length)

    def test_degraded_reference_is_checked_but_cannot_establish_common_tracking(self):
        start = COLD_CORRIDOR[0]
        pose = {'state': 'T', 'ok': 1, 'x': 0, 'y': 0, 'yaw': 0}
        full = [pose] * COUNT
        full[start + 1] = dict(pose, state='D')
        rows = [dict(pose, idx=start, state='D'), dict(pose, idx=start + 1)]
        with self.assertRaisesRegex(ValueError, 'No common tracking'):
            compare_continuous(rows, full, (start,), 2)
        full[start + 1]['yaw'] = 0.3
        with self.assertRaisesRegex(ValueError, 'diverge'):
            compare_continuous(rows, full, (start,), 2)

    def test_degraded_frames_neither_confirm_recovery_nor_mask_jumps(self):
        start = COLD_CORRIDOR[0]
        rows = [{'idx': start + i, 'req': int(i == 0),
                 'state': 'D' if i in (0, 3) else 'T', 'ok': 1, 't': i / 10,
                 'a': 0, 'd': 0, 'x': 0, 'y': 0, 'ox': 0, 'oy': 0, 'yaw': 0,
                 'gyro': 0, 'oyaw': 0, 'start_lag_ms': 0, 'end_lag_ms': 5,
                 'scan_ms': 5, 'next_ms': 100}
                for i in range(STRIDE)]
        stats = measure(rows, cold=True, independent_starts=(start,))
        self.assertAlmostEqual(stats['p95_ms'], 105)
        self.assertAlmostEqual(stats['stable_p95_ms'], 605)
        rows[3]['x'] = 0.75
        for x in (-0.75, 1.5):  # Jump from the degraded pose or from the previous T.
            rows[4]['x'] = x
            with self.subTest(x=x), self.assertRaisesRegex(
                    ValueError, f'discontinuity at {start + 4}'):
                measure(rows, cold=True, independent_starts=(start,))

    def test_follow_rejects_retriggers_and_mid_window_loss(self):
        rows = [{'idx': i, 'req': int(i == start), 'state': 'T', 'ok': 1,
                 'x': 0, 'y': 0, 'yaw': 0, 'ox': 0, 'oy': 0, 'oyaw': 0,
                 'gyro': 0, 'a': 0, 'd': 0}
                for start in COLD_CORRIDOR for i in range(start, start + 2 * STRIDE)]
        counts = check_corridor_windows(rows, follow=True)
        self.assertEqual(counts, dict.fromkeys(COLD_CORRIDOR, STRIDE))
        rows[STRIDE]['req'] = 1
        with self.assertRaisesRegex(ValueError, 'request'):
            check_corridor_windows(rows, follow=True)
        rows[STRIDE]['req'] = 0
        rows[-2 * STRIDE + 4507 - 4389].update(ok=0, state='D')
        with self.assertRaisesRegex(ValueError, '4500'):
            check_corridor_windows(rows, follow=True)

    def test_losses_require_all_starts_and_overlapping_tracks(self):
        rows = [{'idx': i, 'req': int(i == start), 'state': 'T', 'ok': 1,
                 'x': 0, 'y': 0, 'yaw': 0, 'ox': 0, 'oy': 0, 'oyaw': 0,
                 'gyro': 0, 'a': 0, 'd': 2.8}
                for start in LOSSES for i in range(start, start + STRIDE)]
        self.assertTrue(set(LOSSES).issubset(sweep_starts()))
        self.assertEqual(check_corridor_windows(rows), dict.fromkeys(LOSSES, STRIDE))
        with self.assertRaisesRegex(ValueError, 'No common tracking'):
            compare_continuous(rows, [{'ok': 0}] * COUNT, LOSSES)
        for row in rows[-STRIDE + 2:]:
            row['ok'] = 0
        with self.assertRaisesRegex(ValueError, 'transient'):
            check_corridor_windows(rows)

    def test_sweep_covers_all_standard_starts_once(self):
        ids = sweep_starts()
        self.assertEqual(len(ids), 271)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(set(COLD).issubset(ids))
        self.assertTrue(all(0 <= i <= COUNT - STRIDE for i in ids))

    def test_physical_contradictions(self):
        ref = {
            'idx': 0, 'a': 0, 'd': 0, 'x': 0, 'y': 0,
            'ox': 0, 'oy': 0, 'yaw': 0, 'oyaw': 0, 'gyro': 0,
        }
        check_pose(dict(ref, d=2.8, yaw=3.1, oyaw=3.1, gyro=3.1), ref)
        with self.assertRaisesRegex(ValueError, 'Reversed'):
            check_pose(dict(ref, a=3.1, yaw=3.1), ref)
        with self.assertRaisesRegex(ValueError, 'Position'):
            check_pose(dict(ref, x=11, d=11), ref)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            measure([], cold=True)

    def test_unresolved_requests_remain_in_denominator(self):
        rows = [
            {
                'idx': i, 'req': int(i in COLD), 'state': 'G', 'ok': 0, 't': i / 10,
                'a': 0, 'd': 0, 'x': 0, 'y': 0, 'ox': 0, 'oy': 0,
                'yaw': 0, 'gyro': 0, 'oyaw': 0, 'start_lag_ms': 0,
                'end_lag_ms': 15, 'scan_ms': 15, 'next_ms': 100,
            }
            for start in COLD for i in range(start, start + STRIDE)
        ]
        with self.assertRaisesRegex(ValueError, 'No reference'):
            measure(rows, cold=True)
        rows[0].update(req=-1, state='T', ok=1)
        for start in (STRIDE, 2 * STRIDE):
            rows[start + 1].update(state='T', ok=1)
        self.assertEqual(measure(rows, cold=True)['recovered'], 2)
        rows[STRIDE + 2].update(state='T', ok=1, a=3.13, yaw=3.13)
        with self.assertRaisesRegex(ValueError, 'Reversed'):
            measure(rows, cold=True)

    def test_corridor_requires_consecutive_frames_and_valid_request(self):
        rows = [
            {
                'idx': i, 'req': int(i % STRIDE == 0), 'state': 'T', 'ok': 1, 't': i / 10,
                'a': 0, 'd': 0, 'x': 0, 'y': 0, 'ox': 0, 'oy': 0, 'yaw': 0, 'gyro': 0,
                'oyaw': 0, 'start_lag_ms': 0, 'end_lag_ms': 15, 'scan_ms': 15, 'next_ms': 100,
            }
            for i in HARD
        ]
        stats = measure(rows, cold=False, hard=True)
        self.assertEqual(stats['stable'], 12)
        self.assertAlmostEqual(stats['stable_p95_ms'], 215)
        for start in range(HARD.start, HARD.stop, STRIDE):
            j = start - HARD.start
            rows[j]['req'] = -1
            with self.assertRaisesRegex(ValueError, str(start)):
                measure(rows, cold=False, hard=True)
            rows[j]['req'] = 1
            for r in rows[j:j + STRIDE]:
                r['ok'] = int(r['idx'] % 3 != 0)
            with self.assertRaisesRegex(ValueError, str(start)):
                measure(rows, cold=False, hard=True)
            for r in rows[j:j + STRIDE]:
                r['ok'] = 1
        j = CORRIDOR[-1] - HARD.start
        rows[j + 10]['x'] = 1.5
        with self.assertRaisesRegex(ValueError, 'discontinuity'):
            measure(rows, cold=False, hard=True)
        rows[j + 10]['x'] = 3
        with self.assertRaisesRegex(ValueError, 'offset'):
            measure(rows, cold=False, hard=True)

    def test_independent_windows_do_not_hide_short_or_wrong_locks(self):
        rows = [
            {
                'idx': i, 'req': int(i == start), 'state': 'T', 'ok': 1, 't': i / 10,
                'a': 0, 'd': 0, 'x': 0, 'y': 0, 'ox': 0, 'oy': 0, 'yaw': 0, 'gyro': 0,
                'oyaw': 0, 'start_lag_ms': 0, 'end_lag_ms': 5, 'scan_ms': 5, 'next_ms': 100,
            }
            for start in SHIFTED for i in range(start, start + STRIDE)
        ]
        target = SHIFTED.index(3990) * STRIDE
        for row in rows[target + 1:target + STRIDE]:
            row['ok'] = 0
        with self.assertRaisesRegex(ValueError, 'sustained'):
            measure(rows, cold=True, independent_starts=SHIFTED)
        rows[target + 1]['ok'] = rows[target + 2]['ok'] = 1
        j = SHIFTED.index(4256) * STRIDE
        for row in rows[j:j + STRIDE]:
            row['ok'] = 0
        stats = measure(rows, cold=True, independent_starts=SHIFTED)
        self.assertEqual(stats['missed'], [4256])
        rows[j].update(ok=1, x=2.6)
        with self.assertRaisesRegex(ValueError, 'offset'):
            measure(rows, cold=True, independent_starts=SHIFTED)
        # Across independent restarts an abrupt change in the wheel offset
        # need not indicate a jump. Within one window the same change must fail.
        for row in rows[j:j + STRIDE]:
            row.update(ok=1, x=1.5)
        stats = measure(rows, cold=True, independent_starts=SHIFTED)
        self.assertEqual(stats['stable'], len(SHIFTED))
        rows[j + 1]['x'] = 0
        with self.assertRaisesRegex(ValueError, 'discontinuity'):
            measure(rows, cold=True, independent_starts=SHIFTED)

    def test_cold_track_cannot_slide_along_a_parallel_wall(self):
        starts = (3990, 4005)
        continuous = [{'state': 'T', 'ok': 1, 'x': 0, 'y': 0, 'yaw': 0} for _ in range(COUNT)]
        rows = [dict(continuous[i], idx=i)
                for start in starts for i in range(start, start + STRIDE)]
        compare_continuous(rows, continuous, starts)
        # Steady longitudinal drift can pass wheel and frame-to-frame checks.
        for i, row in enumerate(rows[STRIDE:]):
            row['x'] = 1.15 * i / STRIDE
        with self.assertRaisesRegex(ValueError, 'diverge'):
            compare_continuous(rows, continuous, starts)
        for row in rows[:STRIDE]:
            row['ok'] = 0
        with self.assertRaisesRegex(ValueError, 'No common tracking at 3990'):
            compare_continuous(rows, continuous, starts)

    def test_gap_includes_unresolved_tail_and_crosses_requests(self):
        rows = [{'t': t, 'state': 'T', 'ok': int(t in (2, 7)), 'req': int(t == 5)}
                for t in range(15)]
        rows[11].update(state='D', ok=1)
        self.assertEqual(longest_gap(rows[:3]), 2)
        self.assertEqual(longest_gap(rows[:8]), 4)
        self.assertEqual(longest_gap(rows), 6)


@unittest.skipUnless(os.getenv('SCAN_SLAM_RK_REPLAY_DIR'), 'External RK recording not configured')
class TestRecording(unittest.TestCase):

    def test_relocalization(self):
        root = Path(os.environ['SCAN_SLAM_RK_REPLAY_DIR'])
        for name, expected in FIXTURE.items():
            sha = hashlib.sha256()
            with (root / name).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    sha.update(block)
            self.assertEqual(sha.hexdigest(), expected, name)
        exe = os.getenv('SCAN_SLAM_RK_REPLAY_BIN', 'build/rk_relocalization_replay')
        subprocess.run([exe, root / 'merged.slocraw', root / 'map.yaml', 'aliases'],
                       check=True, timeout=60)
        with tempfile.TemporaryDirectory() as tmp:
            extended = os.getenv('SCAN_SLAM_RK_SWEEP') == '1'
            hard_runs = []
            hard_modes = ('hard',) * (3 if extended else 1)
            for mode in hard_modes + ('cold', 'shifted', 'follow', 'losses', 'full'):
                path = Path(tmp) / (mode + '.csv')
                with path.open('w', encoding='utf-8') as stream:
                    subprocess.run([exe, root / 'merged.slocraw', root / 'map.yaml', mode],
                                   stdout=stream, check=True, timeout=900)
                rows = read_trace(path)
                if mode in ('follow', 'losses'):
                    counts = check_corridor_windows(rows, follow=mode == 'follow')
                    print(mode, counts)
                    if mode == 'follow':
                        for start, count in counts.items():
                            self.assertGreaterEqual(count, 120 if start == 4389 else 33)
                    continue
                stats = measure(rows, cold=mode in ('cold', 'shifted'), hard=mode == 'hard',
                                independent_starts=SHIFTED if mode == 'shifted' else None,
                                hard_runs=hard_runs)
                print(mode, stats)
                if mode == 'cold':
                    self.assertEqual(stats['missed'], [])
                    self.assertEqual(stats['stable'], len(COLD))
                    continue
                if mode == 'shifted':
                    self.assertTrue(set(COLD_CORRIDOR).isdisjoint(stats['missed']))
                    continue
                self.assertLess(stats['longest_gap_s'], 58.55)
                if mode == 'hard':
                    self.assertEqual(stats['stable'], len(HARD) // STRIDE)
                    self.assertLess(stats['p95_ms'], 7890)
                    if extended and len(hard_runs) == 3:
                        check_hard_tail(hard_runs)
                    continue
                compare_continuous(read_trace(Path(tmp) / 'follow.csv'), rows,
                                   COLD_CORRIDOR, 2 * STRIDE)
                compare_continuous(read_trace(Path(tmp) / 'losses.csv'), rows, LOSSES)
                compare_continuous(read_trace(Path(tmp) / 'cold.csv'), rows)
                compare_continuous(read_trace(Path(tmp) / 'shifted.csv'), rows, SHIFTED)
                self.assertGreaterEqual(stats['aligned'], 33)
                self.assertGreaterEqual(stats['stable'], 46)
                self.assertTrue({3591, 3857, 6118}.isdisjoint(stats['missed']))
                self.assertLess(stats['p95_ms'], 10577)
                self.assertLess(stats['aligned_p95_ms'], 6808)
                self.assertLess(stats['p99_scan_ms'], 192.57)
                self.assertLess(stats['late'], 782)
                if extended:
                    self.check_sweep(exe, root, Path(tmp), rows)

    def check_sweep(self, exe, root, folder, continuous):
        rows = []
        for i in range(4):
            path = folder / f'sweep{i}.csv'
            with path.open('w', encoding='utf-8') as stream:
                subprocess.run([exe, root / 'merged.slocraw', root / 'map.yaml', f'sweep{i}'],
                               stdout=stream, check=True, timeout=1100)
            rows.extend(read_trace(path))
        starts = sweep_starts()
        stats = measure(rows, cold=True, independent_starts=starts)
        compare_continuous(rows, continuous, starts)
        print('sweep', stats)
        self.assertTrue(set(COLD).isdisjoint(stats['missed']))
        self.assertGreaterEqual(stats['stable'], 163)


if __name__ == '__main__':
    unittest.main()
