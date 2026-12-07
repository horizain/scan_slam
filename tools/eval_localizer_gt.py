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

"""Offline localizer GT evaluator: ATE, RPE, tracking ratio, and false-lock CI gate."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def wrap_angle(rad):
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def percentile(values, q):
    """Compute linear-interpolated percentile q in [0, 100]."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (q / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def rmse(values):
    """Compute root-mean-square error of a non-empty list."""
    if not values:
        return 0.0
    return math.sqrt(sum(v * v for v in values) / len(values))


def _pick_column(fieldnames, candidates, label, path):
    """Pick the first present column name from candidates or raise ValueError."""
    cols = set(fieldnames or [])
    for name in candidates:
        if name in cols:
            return name
    raise ValueError(
        f'missing required {label} column (expected one of {candidates}) in {path}'
    )


def load_localizer_csv(path):
    """Load scan_localizer_dataset_eval output CSV rows."""
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        x_col = _pick_column(reader.fieldnames, ('x', 'pose_x'), 'x', path)
        y_col = _pick_column(reader.fieldnames, ('y', 'pose_y'), 'y', path)
        th_col = _pick_column(reader.fieldnames, ('theta', 'pose_theta'), 'theta', path)
        cols = set(reader.fieldnames or [])
        t_col = next(
            (c for c in ('stamp_s', 'stamp', 'time_s', 'timestamp') if c in cols), None
        )
        for idx, row in enumerate(reader):
            stamp = float(row[t_col]) if t_col is not None else float(idx)
            x = float(row[x_col])
            y = float(row[y_col])
            theta = float(row[th_col])
            state = row.get('state', 'TRACKING').strip().upper()
            rows.append({
                'frame': int(row.get('frame', idx)),
                'stamp_s': stamp,
                'x': x,
                'y': y,
                'theta': theta,
                'state': state,
            })
    return rows


def load_ground_truth(path):
    """Load ground-truth poses from TUM text or CSV file."""
    p = Path(path)
    text_lines = [
        ln.strip() for ln in p.read_text(encoding='utf-8').splitlines()
        if ln.strip() and not ln.strip().startswith('#')
    ]
    if not text_lines:
        return []
    if ',' in text_lines[0]:
        poses = []
        with open(p, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            x_col = _pick_column(reader.fieldnames, ('x', 'gt_x', 'pose_x'), 'x', path)
            y_col = _pick_column(reader.fieldnames, ('y', 'gt_y', 'pose_y'), 'y', path)
            th_col = _pick_column(
                reader.fieldnames, ('theta', 'gt_theta', 'pose_theta'), 'theta', path
            )
            cols = set(reader.fieldnames or [])
            t_col = next(
                (c for c in ('stamp_s', 'stamp', 'time_s', 'timestamp') if c in cols), None
            )
            for idx, row in enumerate(reader):
                stamp = float(row[t_col]) if t_col is not None else float(idx)
                poses.append((
                    stamp,
                    float(row[x_col]),
                    float(row[y_col]),
                    float(row[th_col]),
                ))
        return poses
    poses = []
    for ln in text_lines:
        parts = ln.split()
        if len(parts) < 8:
            continue
        t = float(parts[0])
        x = float(parts[1])
        y = float(parts[2])
        qz = float(parts[6])
        qw = float(parts[7])
        yaw = 2.0 * math.atan2(qz, qw)
        poses.append((t, x, y, wrap_angle(yaw)))
    return poses


def match_gt_by_stamp(stamp_s, gt_poses, max_dt_s):
    """Find nearest ground-truth pose within max_dt_s via binary search."""
    lo, hi = 0, len(gt_poses) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if gt_poses[mid][0] < stamp_s:
            lo = mid + 1
        else:
            hi = mid
    best = None
    best_dt = max_dt_s + 1.0
    for cand_idx in (lo - 1, lo, lo + 1):
        if 0 <= cand_idx < len(gt_poses):
            dt = abs(gt_poses[cand_idx][0] - stamp_s)
            if dt <= max_dt_s and dt < best_dt:
                best_dt = dt
                best = gt_poses[cand_idx]
    return best


def evaluate_localizer(
    est_rows,
    gt_poses,
    max_dt_s=0.05,
    false_lock_trans_m=0.50,
    false_lock_yaw_deg=15.0,
):
    """Evaluate ATE, RPE, tracking ratio, and false-lock metrics."""
    gt_sorted = sorted(gt_poses, key=lambda item: item[0])
    state_counts = {}
    ate_trans = []
    ate_yaw_deg = []
    rpe_trans = []
    rpe_yaw_deg = []
    false_locks = 0
    tracking_matched = 0
    prev_pair = None

    for row in est_rows:
        st = row['state']
        state_counts[st] = state_counts.get(st, 0) + 1
        gt = match_gt_by_stamp(row['stamp_s'], gt_sorted, max_dt_s)
        if gt is None:
            prev_pair = None
            continue
        if st != 'TRACKING':
            prev_pair = None
            continue
        tracking_matched += 1
        dx = row['x'] - gt[1]
        dy = row['y'] - gt[2]
        terr = math.hypot(dx, dy)
        yerr = abs(math.degrees(wrap_angle(row['theta'] - gt[3])))
        ate_trans.append(terr)
        ate_yaw_deg.append(yerr)
        if terr > false_lock_trans_m or yerr > false_lock_yaw_deg:
            false_locks += 1
        if prev_pair is not None:
            pe, pg = prev_pair
            de_x = row['x'] - pe['x']
            de_y = row['y'] - pe['y']
            dg_x = gt[1] - pg[1]
            dg_y = gt[2] - pg[2]
            rpe_trans.append(math.hypot(de_x - dg_x, de_y - dg_y))
            d_est_th = wrap_angle(row['theta'] - pe['theta'])
            d_gt_th = wrap_angle(gt[3] - pg[3])
            rpe_yaw_deg.append(abs(math.degrees(wrap_angle(d_est_th - d_gt_th))))
        prev_pair = (row, gt)

    total = len(est_rows)
    tracking_total = state_counts.get('TRACKING', 0)
    unmatched_tracking = max(0, tracking_total - tracking_matched)
    tracking_ratio = (tracking_total / total) if total > 0 else 0.0
    tracking_matched_ratio = (
        (tracking_matched / tracking_total) if tracking_total > 0 else 0.0
    )
    false_lock_rate = (false_locks / tracking_matched) if tracking_matched > 0 else 0.0
    return {
        'total_frames': total,
        'tracking_total': tracking_total,
        'tracking_matched': tracking_matched,
        'unmatched_tracking': unmatched_tracking,
        'tracking_matched_ratio': tracking_matched_ratio,
        'tracking_ratio': tracking_ratio,
        'state_counts': state_counts,
        'false_locks': false_locks,
        'false_lock_rate': false_lock_rate,
        'ate_trans_m': {
            'rmse': rmse(ate_trans),
            'mean': (sum(ate_trans) / len(ate_trans)) if ate_trans else 0.0,
            'p95': percentile(ate_trans, 95.0),
            'max': max(ate_trans) if ate_trans else 0.0,
        },
        'ate_yaw_deg': {
            'rmse': rmse(ate_yaw_deg),
            'p95': percentile(ate_yaw_deg, 95.0),
            'max': max(ate_yaw_deg) if ate_yaw_deg else 0.0,
        },
        'rpe_trans_m': {
            'rmse': rmse(rpe_trans),
            'p95': percentile(rpe_trans, 95.0),
        },
        'rpe_yaw_deg': {
            'rmse': rmse(rpe_yaw_deg),
            'p95': percentile(rpe_yaw_deg, 95.0),
        },
    }


def format_markdown(metrics):
    """Format evaluation metrics as a compact Markdown summary table."""
    lines = [
        '# Localizer GT Evaluation Report',
        '',
        '| Metric | Value |',
        '| :--- | :---: |',
        f"| Total Frames | {metrics['total_frames']} |",
        f"| TRACKING Ratio | {metrics['tracking_ratio'] * 100.0:.2f}% |",
        f"| Matched TRACKING Ratio | {metrics['tracking_matched_ratio'] * 100.0:.2f}% "
        f"({metrics['tracking_matched']}/{metrics['tracking_total']}) |",
        f"| False Locks | {metrics['false_locks']} "
        f"({metrics['false_lock_rate'] * 100.0:.3f}%) |",
        '| ATE Trans RMSE / P95 / Max (m) | '
        f"{metrics['ate_trans_m']['rmse']:.4f} / "
        f"{metrics['ate_trans_m']['p95']:.4f} / "
        f"{metrics['ate_trans_m']['max']:.4f} |",
        '| ATE Yaw RMSE / P95 / Max (deg) | '
        f"{metrics['ate_yaw_deg']['rmse']:.3f} / "
        f"{metrics['ate_yaw_deg']['p95']:.3f} / "
        f"{metrics['ate_yaw_deg']['max']:.3f} |",
        '| RPE Trans RMSE / P95 (m) | '
        f"{metrics['rpe_trans_m']['rmse']:.4f} / "
        f"{metrics['rpe_trans_m']['p95']:.4f} |",
    ]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    """CLI entry point for offline localizer GT evaluation."""
    parser = argparse.ArgumentParser(description='Evaluate localizer CSV against GT trajectory.')
    parser.add_argument('--est-csv', required=True, help='Localizer output CSV file')
    parser.add_argument('--gt', required=True, help='Ground-truth trajectory (TUM or CSV)')
    parser.add_argument('--max-dt', type=float, default=0.05, help='Max stamp association dt (s)')
    parser.add_argument('--false-lock-trans', type=float, default=0.50)
    parser.add_argument('--false-lock-yaw-deg', type=float, default=15.0)
    parser.add_argument('--report-json', default='')
    parser.add_argument('--report-md', default='')
    parser.add_argument('--ci-gate', action='store_true')
    parser.add_argument('--max-ate-p95', type=float, default=0.10)
    parser.add_argument('--max-yaw-p95-deg', type=float, default=2.0)
    parser.add_argument('--max-false-locks', type=int, default=0)
    parser.add_argument('--min-tracking-ratio', type=float, default=0.95)
    parser.add_argument('--min-matched-tracking-ratio', type=float, default=0.95)
    args = parser.parse_args(argv)

    est_rows = load_localizer_csv(args.est_csv)
    gt_poses = load_ground_truth(args.gt)
    metrics = evaluate_localizer(
        est_rows,
        gt_poses,
        max_dt_s=args.max_dt,
        false_lock_trans_m=args.false_lock_trans,
        false_lock_yaw_deg=args.false_lock_yaw_deg,
    )
    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(metrics, indent=2) + '\n', encoding='utf-8'
        )
    if args.report_md:
        Path(args.report_md).write_text(format_markdown(metrics), encoding='utf-8')

    if args.ci_gate:
        failures = []
        if metrics['tracking_matched'] == 0:
            failures.append('zero matched TRACKING frames')
        if metrics['false_locks'] > args.max_false_locks:
            failures.append(
                f"false_locks={metrics['false_locks']} > {args.max_false_locks}"
            )
        if metrics['ate_trans_m']['p95'] > args.max_ate_p95:
            failures.append(
                f"ate_p95={metrics['ate_trans_m']['p95']:.4f} > {args.max_ate_p95}"
            )
        if metrics['ate_yaw_deg']['p95'] > args.max_yaw_p95_deg:
            failures.append(
                f"yaw_p95={metrics['ate_yaw_deg']['p95']:.3f} > {args.max_yaw_p95_deg}"
            )
        if metrics['tracking_ratio'] < args.min_tracking_ratio:
            failures.append(
                f"tracking_ratio={metrics['tracking_ratio']:.4f} < {args.min_tracking_ratio}"
            )
        if metrics['tracking_matched_ratio'] < args.min_matched_tracking_ratio:
            failures.append(
                f"matched_tracking_ratio={metrics['tracking_matched_ratio']:.4f} "
                f'< {args.min_matched_tracking_ratio}'
            )
        if failures:
            sys.stderr.write('CI GATE FAILED: ' + '; '.join(failures) + '\n')
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
