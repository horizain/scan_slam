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

"""Replay independent Athena2 cold starts against C3 and the partial SDP map."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import tempfile


RECORDING = 'repaired_smooth.slocraw'
RAW = 'mapper_20261221_184554_574_0000.slocraw'
RAW_SHA256 = 'eaab9553cfa69b14e38fc1a6175b14a3450f61c17abd33f5d7e832d8142ebfbb'
SDP = 'sdp_explore.pgm'
FIXTURE = {
    RECORDING: '035c132ec73daabee941afc4cdba0416c6a460e5482114012ace75c242b5297e',
    SDP: '51f7650af8448c18976f817f56824d8699f03d2fbab1f979b501f361fd6b3ffc',
}
SAME = (0, 830, 1060, 1490, 1750, 2008, 2390, 2740, 3090, 3300, 3770, 4100,
        4600, 4950, 5420, 5810, 6200, 6600, 6930, 7150, 7580, 7950, 8200, 8462)
CROSS = (0, 920, 1250, 1660, 2008, 2200, 2600, 3200, 4800, 5400,
         *range(6830, 7431, 25), 7450, 7600, 7820, 8200, 8462)
WINDOW = 120
MOVING = (6855, 6905, 6930, 6955, 6870, 6880, 6893, 6941)
MOVING_WINDOW = 720
FOLLOW = 100
ASYNC_OPTIONS = ['--realtime', '--async', '--ieskf', '--global-budget-ms', '250',
                 '--global-timeout-scans', '50', '--recover-confirm-frames', '2']


def prepare(build, data, tmp, raw=False):
    """Check fixture identity and regenerate the optimized mapper reference."""
    files = {data / name: expected for name, expected in FIXTURE.items()}
    if raw:
        files[data.parent / 'slocraw' / RAW] = RAW_SHA256
    for name, expected in files.items():
        digest = hashlib.sha256()
        with name.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Unexpected Athena2 fixture: {name}')
    (tmp / 'sdp.yaml').write_text(
        f'image: {data / SDP}\nresolution: 0.05\n'
        'origin: [-17.549997329711914, -11.799995422363281, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n', encoding='utf-8')
    trajectory = tmp / 'c3.tum'
    subprocess.run([build / 'scan_mapper_dataset_eval', '--input', data / RECORDING,
                    '--profile', 'pro', '--sync', '--final-reproject', '--map-out', tmp / 'c3',
                    '--traj-out', trajectory], check=True, timeout=600, stdout=subprocess.DEVNULL)
    return load_reference(trajectory)


def load_reference(trajectory):
    """Load C3 poses and apply the fixed map registration to get SDP poses."""
    # Rigid registration of overlapping occupied cells, independent of the
    # localizer results. The mapper trajectory is a proxy, not surveyed GT.
    dx, dy, angle = -13.323821956, 5.886089433, -1.556595968
    c, s = math.cos(angle), math.sin(angle)
    refs = {'c3': [], 'sdp': []}
    for line in trajectory.read_text(encoding='utf-8').splitlines():
        t, x, y, _, _, _, qz, qw = map(float, line.split())
        yaw = 2 * math.atan2(qz, qw)
        refs['c3'].append((t, x, y, yaw))
        refs['sdp'].append((t, dx + c * x - s * y, dy + s * x + c * y, yaw + angle))
    if len(refs['c3']) != 8974:
        raise ValueError('Unexpected mapper reference length')
    return refs


def evaluate(rows, reference, realtime=False, require_follow=True):
    """Check every tracking frame, including the first, even after a later recovery."""
    expected = MOVING_WINDOW if realtime else WINDOW
    if len(rows) != expected or len(reference) != expected:
        raise ValueError('Incomplete replay window')
    first = None
    max_distance = 0.
    max_angle = 0.
    interrupted = False
    for i, (row, (stamp, x, y, yaw)) in enumerate(zip(rows, reference)):
        if not math.isclose(float(row['stamp_s']), stamp, rel_tol=0, abs_tol=1e-5):
            raise ValueError('Misaligned scan timestamps')
        if row['state'] != 'TRACKING':
            if first is not None and i <= first + FOLLOW:
                interrupted = True
            continue
        distance = math.hypot(float(row['pose_x']) - x, float(row['pose_y']) - y)
        angle = abs(math.remainder(float(row['pose_theta']) - yaw, 2 * math.pi))
        max_distance = max(max_distance, distance)
        max_angle = max(max_angle, math.degrees(angle))
        if not (distance <= .5 and angle <= math.radians(15)):
            return 'alias', f'frame +{i}, {distance:.2f} m, {math.degrees(angle):.1f} deg', None
        if first is None:
            first = i
    if first is None:
        return 'miss', '-', None
    if realtime and require_follow and (interrupted or first + FOLLOW >= len(rows)):
        return 'miss', f'fewer than {FOLLOW} consecutive follow-up frames', None
    elapsed = reference[first][0] - reference[0][0]
    detail = (f'frame +{first}, {elapsed:.3f} s, '
              f'max {max_distance:.3f} m / {max_angle:.2f} deg')
    return 'ok', detail, elapsed


def main():
    """Run synchronous checks or paced asynchronous cold starts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('datasets/eval_ab'))
    parser.add_argument('--jobs', type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--realtime', action='store_true',
                      help='Run the eight moving starts with the asynchronous worker at 1x')
    mode.add_argument('--async-short', action='store_true',
                      help='Replay all 64 short windows at 1x with the asynchronous worker')
    parser.add_argument('--raw-odom', action='store_true',
                        help='Replay the original wheel odometry against the same reference')
    args = parser.parse_args()
    if args.raw_odom and not args.realtime:
        parser.error('--raw-odom requires --realtime')
    if args.realtime:
        window = MOVING_WINDOW
        options = ASYNC_OPTIONS
        suites = [('sdp', MOVING, len(MOVING))]
    elif args.async_short:
        window = WINDOW
        options = ASYNC_OPTIONS
        suites = [('sdp', CROSS, 13), ('c3', SAME, 21)]
    else:
        window = WINDOW
        options = ['--sync', '--global-budget-ms', '0']
        suites = [('sdp', CROSS, 12), ('c3', SAME, 23)]
    build, data = args.build_dir.resolve(), args.data_dir.resolve()
    recording = data.parent / 'slocraw' / RAW if args.raw_odom else data / RECORDING
    failed = False
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(args.jobs) as pool:
        tmp = Path(work)
        refs = prepare(build, data, tmp, args.raw_odom)

        def run(case):
            name, start = case
            trace = tmp / f'{name}-{start}.csv'
            subprocess.run([
                build / 'scan_localizer_dataset_eval', '--input', recording,
                '--map', tmp / f'{name}.yaml', '--global-init', *options,
                '--start-frame', str(start), '--max-frames', str(window),
                '--algo-csv', trace,
            ], check=True, timeout=600, stdout=subprocess.DEVNULL)
            with trace.open(encoding='utf-8') as stream:
                return evaluate(list(csv.DictReader(stream)), refs[name][start:start + window],
                                args.realtime)

        for name, starts, minimum in suites:
            times = []
            results = pool.map(run, [(name, start) for start in starts])
            counts = {'ok': 0, 'miss': 0, 'alias': 0}
            for start, (status, detail, elapsed) in zip(starts, results):
                if elapsed is not None:
                    times.append(elapsed)
                print(name, start, status, detail, flush=True)
                counts[status] += 1
            print(name, counts, flush=True)
            if times and args.realtime:
                print(f'first tracking (s) mean={statistics.mean(times):.3f} '
                      f'median={statistics.median(times):.3f} max={max(times):.3f}')
            if counts['alias'] or counts['ok'] < minimum:
                failed = True
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
