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

"""Measure first fix and censored starts on paced Athena2 Linux replays."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

import replay_athena_relocalization as replay

# Seven quiet windows and one stop with about 3.5 cm residual wheel motion.
STILL = (0, 90, 180, 270, 360, 450, 540, 8810)
# Overlapping views of one braking event, with different worker arrival phases.
STOP = tuple(range(8810, 8818))
# Self-expiry protects the host even if the parent is killed mid-replay.
LOAD = ('import time\nend = time.monotonic() + 155\n'
        'while time.monotonic() < end: sum(range(2500))')


def run_round(binary, recording, map_file, starts, window, cpus, workers, directory, number):
    """Pin each replay and its competitors to the same logical CPU."""
    def run(case):
        cpu, start = case
        trace = directory / f'{number}-{start}.csv'
        with trace.with_suffix('.log').open('w', encoding='utf-8') as log:
            subprocess.run([
                'taskset', '-c', str(cpu), binary, '--input', recording,
                '--map', map_file, '--global-init', *replay.ASYNC_OPTIONS,
                '--start-frame', str(start), '--max-frames', str(window),
                '--algo-csv', trace, '--log-stderr',
            ], stdout=log, stderr=log, check=True, timeout=150)

    competitors = []
    try:
        for cpu in cpus:
            for _ in range(workers):
                competitors.append(subprocess.Popen(
                    ['taskset', '-c', str(cpu), sys.executable, '-c', LOAD],
                    stdin=subprocess.DEVNULL))
        with ThreadPoolExecutor(len(cpus)) as pool:
            list(pool.map(run, zip(cpus, starts)))
        if any(proc.poll() is not None for proc in competitors):
            raise RuntimeError('A load worker stopped early')
    finally:
        for proc in competitors:
            proc.terminate()
        for proc in competitors:
            proc.wait()


def summarize(directory, reference, moving, rounds, starts=None, require_all=False):
    """Report misses separately from the distribution of correct first fixes."""
    window = replay.MOVING_WINDOW if moving else replay.WINDOW
    if starts is None:
        starts = sorted(replay.MOVING) if moving else STILL
    cpu, wall, lag, fallback = [], [], [], []
    jobs, tracking = [], []
    pre_cpu, first_cpu = [], []
    pre_wall, first_wall, post_wall = [], [], []
    dropped = worker_dropped = 0
    counts = {'ok': 0, 'miss': 0, 'alias': 0}
    times = []
    follow = 0
    interrupted = 0
    for number in range(1, rounds + 1):
        for start in starts:
            trace = directory / f'{number}-{start}.csv'
            with trace.open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            status, detail, elapsed = replay.evaluate(
                rows, reference[start:start + window], realtime=moving, require_follow=False)
            print(number, start, status, detail)
            log = trace.with_suffix('.log')
            if log.exists():
                text = log.read_text(encoding='utf-8')
                jobs.extend(float(v) for v in re.findall(
                    r'\[CPU_GLOBAL\].*? cpu_ms=([\d.eE+-]+)', text))
                dropped += sum(int(n) for n in re.findall(r'dropped_late=(\d+)', text))
                worker_dropped += sum(int(n) for n in re.findall(r'worker_dropped=(\d+)', text))
            first = next((i for i, row in enumerate(rows) if row['state'] == 'TRACKING'),
                         len(rows))
            previous = 0
            for i, row in enumerate(rows):
                cpu.append(float(row['match_cpu_ms']))
                if i < first:
                    pre_cpu.append(cpu[-1])
                elif i == first:
                    first_cpu.append(cpu[-1])
                if 'scan_wall_ms' in row:
                    wall.append(float(row['scan_wall_ms']))
                    phase = pre_wall if i < first else first_wall if i == first else post_wall
                    phase.append(wall[-1])
                    lag.append(float(row['record_lag_ms']))
                    current = int(row['ieskf_fallback_frames'])
                    if current > previous:
                        fallback.append(cpu[-1])
                    previous = current
            counts[status] += 1
            if elapsed is None:
                continue
            times.append(elapsed)
            rest = rows[first + 1:]
            tracking.extend(float(row['match_cpu_ms']) for row in rest
                            if row['state'] == 'TRACKING')
            interrupted += any(r['state'] != 'TRACKING' for r in rest)
            follow += len(rest) >= replay.FOLLOW and all(
                r['state'] == 'TRACKING' for r in rest[:replay.FOLLOW])
    print(counts, f'interrupted={interrupted} follow_{replay.FOLLOW}={follow}')
    if times:
        p95 = sorted(times)[math.ceil(.95 * len(times)) - 1]
        print(f'correct fixes only (s) median={statistics.median(times):.3f} '
              f'p95={p95:.3f} max={max(times):.3f}')
    if jobs:
        # Includes jobs that completed as the process was shutting down.
        print(f'global jobs={len(jobs)} worker CPU/window (ms)='
              f'{sum(jobs) / sum(counts.values()):.3f} '
              f'match+worker CPU/frame (ms)={(sum(cpu) + sum(jobs)) / len(cpu):.3f}')
    for label, values in [('match CPU', cpu), ('CPU before lock', pre_cpu),
                          ('CPU at lock', first_cpu), ('tracking CPU after lock', tracking),
                          ('fallback CPU', fallback),
                          ('scan wall', wall), ('arrival lag', lag),
                          ('wall before lock', pre_wall), ('wall at lock', first_wall),
                          ('wall after lock', post_wall)]:
        if values:
            ordered = sorted(values)
            p95 = ordered[math.ceil(.95 * len(ordered)) - 1]
            p99 = ordered[math.ceil(.99 * len(ordered)) - 1]
            print(f'{label} (ms) n={len(values)} mean={statistics.mean(values):.3f} '
                  f'p95={p95:.3f} p99={p99:.3f} max={ordered[-1]:.3f}')
    if lag:
        print(f'lag over 5 ms={sum(v > 5.0 for v in lag)} '
              f'wall over 100 ms before/at/after lock='
              f'{[sum(v > 100.0 for v in group) for group in (pre_wall, first_wall, post_wall)]}')
    print(f'dropped_late={dropped} worker_dropped={worker_dropped}')
    return int(bool(counts['alias'] or interrupted or dropped or worker_dropped or
                    (require_all and counts['miss'])))


def main():
    """Compare binaries with identical reference maps, affinity and replay settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, required=True)
    parser.add_argument('--binary', type=Path, help='Optional alternate localizer executable')
    parser.add_argument('--baseline-binary', type=Path,
                        help='Alternate the order of baseline and candidate in each round')
    parser.add_argument('--require-all', action='store_true',
                        help='Also fail on an unrecovered candidate window')
    parser.add_argument('--data-dir', type=Path, default=Path('datasets/eval_ab'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--case', required=True, choices=('still', 'still-sdp', 'stop', 'moving'))
    parser.add_argument('--raw-odom', action='store_true', help='Use recorded wheel odometry')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--load-workers', type=int, default=0, help='Competitors per replay CPU')
    args = parser.parse_args()
    if args.rounds < 1 or args.load_workers < 0:
        parser.error('Expected rounds >= 1 and load-workers >= 0')
    moving = args.case == 'moving'
    starts = sorted(replay.MOVING) if moving else STILL
    if args.case == 'stop':
        starts = STOP
    window = replay.MOVING_WINDOW if moving else replay.WINDOW
    name = 'c3' if args.case in ('still', 'stop') else 'sdp'
    allowed = sorted(os.sched_getaffinity(0))
    cpus = allowed[int(not moving)::2] if len(allowed) >= 2 * len(starts) else allowed
    cpus = cpus[:len(starts)]
    if len(cpus) < len(starts):
        parser.error(f'This parallel profile needs {len(starts)} logical CPUs')
    build, data = args.build_dir.resolve(), args.data_dir.resolve()
    recording = data.parent / 'slocraw' / replay.RAW if args.raw_odom else data / replay.RECORDING
    binary = (args.binary or build / 'scan_localizer_dataset_eval').resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        refs = replay.prepare(build, data, tmp, args.raw_odom)
        runs = [('candidate', binary, args.output_dir)]
        if args.baseline_binary:
            runs = [('baseline', args.baseline_binary.resolve(), args.output_dir / 'baseline'),
                    ('candidate', binary, args.output_dir / 'candidate')]
            for _, _, directory in runs:
                directory.mkdir()
        for number in range(1, args.rounds + 1):
            print(f'round={number} cpus={cpus} workers_per_cpu={args.load_workers}', flush=True)
            for label, executable, directory in (runs if number % 2 else reversed(runs)):
                print(label, executable, flush=True)
                run_round(executable, recording, tmp / f'{name}.yaml', starts, window, cpus,
                          args.load_workers, directory, number)
        failed = 0
        for label, _, directory in runs:
            print(label)
            failed |= summarize(directory, refs[name], moving, args.rounds, starts,
                                args.require_all and label == 'candidate')
        return failed


if __name__ == '__main__':
    raise SystemExit(main())
