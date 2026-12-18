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

"""Unified offline public-dataset 2D SLAM benchmark runner and GOAT comparator."""

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

# 公开经典 2D SLAM 数据集注册表（Freiburg / RADISH Carmen .clf + Kümmerle .relations 金标准）
# GOAT 参考基线来自 Kümmerle et al. (Autonomous Robots 2009) 与 Cartographer / Karto 公开实测论文。
PUBLIC_DATASETS = {
    'intel': {
        'name': 'Intel Research Lab',
        'log_urls': [
            'https://raw.githubusercontent.com/OpenSLAM-org/openslam_gmapping/master/data/'
            'intel.clf',
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/intel.clf',
        ],
        'rel_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/intel.relations',
        ],
        'goat_ref': {
            'Karto / SLAM Toolbox': '0.031 ± 0.026 m / 0.50 ± 1.2°',
            'GMapping': '0.031 ± 0.026 m / 1.3 ± 4.7°',
            'Cartographer (paper)': '~0.02–0.04 m / <0.6°',
        },
        'ci_gate': {'max_rel_trans_mean_m': 0.08, 'max_rel_rot_mean_deg': 2.0},
    },
    'mit_csail': {
        'name': 'MIT CSAIL Building',
        'log_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/mit-csail.clf',
        ],
        'rel_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/mit-csail.relations',
        ],
        'goat_ref': {
            'Karto / SLAM Toolbox': '0.049 ± 0.049 m / 0.50 ± 0.5°',
            'GMapping': '0.049 ± 0.049 m / 0.60 ± 0.8°',
        },
        'ci_gate': {'max_rel_trans_mean_m': 0.10, 'max_rel_rot_mean_deg': 2.0},
    },
    'aces': {
        'name': 'UT Austin ACES Building',
        'log_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/aces.clf',
        ],
        'rel_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/aces.relations',
        ],
        'goat_ref': {
            'Karto / SLAM Toolbox': '0.060 ± 0.049 m / 1.1 ± 1.7°',
            'GMapping': '0.044 ± 0.044 m / 1.2 ± 1.7°',
        },
        'ci_gate': {'max_rel_trans_mean_m': 0.12, 'max_rel_rot_mean_deg': 2.5},
    },
    'fr079': {
        'name': 'Freiburg Building 079',
        'log_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/fr079.clf',
        ],
        'rel_urls': [
            'http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/fr079.relations',
        ],
        'goat_ref': {
            'Karto / SLAM Toolbox': '0.056 ± 0.042 m / 0.60 ± 0.6°',
            'GMapping': '0.061 ± 0.044 m / 0.60 ± 0.6°',
        },
        'ci_gate': {'max_rel_trans_mean_m': 0.12, 'max_rel_rot_mean_deg': 2.0},
    },
}

USER_AGENT = (
    'Mozilla/5.0 (compatible; Google-Agent; '
    '+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)'
)


def download_first_available(urls, dest_path, timeout_s=30):
    """Download first reachable URL to dest_path, transparently decompressing .gz if needed."""
    dest = Path(dest_path)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            if url.endswith('.gz') or (len(raw) >= 2 and raw[:2] == b'\x1f\x8b'):
                raw = gzip.decompress(raw)
            tmp = dest.with_suffix(dest.suffix + '.tmp')
            tmp.write_bytes(raw)
            shutil.move(str(tmp), str(dest))
            return True
        except Exception as exc:
            last_err = f'{url}: {exc}'
    print(f'[WARN] Failed to download {dest.name}: {last_err}', file=sys.stderr)
    return False


def run_single_eval(
    eval_bin,
    input_path,
    relations_path=None,
    gt_tum_path=None,
    profile='pro',
    sync_mode=True,
    no_odom=False,
    max_range=30.0,
    map_out=None,
    traj_out=None,
    max_frames=0,
):
    """Invoke scan_mapper_dataset_eval and return parsed JSON metrics."""
    cmd = [
        str(eval_bin),
        '--input', str(input_path),
        '--profile', str(profile),
        '--max-range', str(max_range),
    ]
    if sync_mode:
        cmd.append('--sync')
    if no_odom:
        cmd.append('--no-odom')
    if relations_path and Path(relations_path).exists():
        cmd.extend(['--relations', str(relations_path)])
    if gt_tum_path and Path(gt_tum_path).exists():
        cmd.extend(['--gt-tum', str(gt_tum_path)])
    if map_out:
        cmd.extend(['--map-out', str(map_out)])
    if traj_out:
        cmd.extend(['--traj-out', str(traj_out)])
    if max_frames > 0:
        cmd.extend(['--max-frames', str(max_frames)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f'scan_mapper_dataset_eval exited {proc.returncode}: {proc.stderr.strip()}'
        )
    return json.loads(proc.stdout)


def evaluate_ci_gate(result, gate_cfg, min_coverage=0.95):
    """Require enough finite ground truth measurements for each requested limit."""
    failures = []
    for section, count_key, minimum, limits in (
        ('relations', 'evaluated', 1, [('max_rel_trans_mean_m', 'trans_mean_m'),
                                       ('max_rel_rot_mean_deg', 'rot_mean_deg')]),
        ('ate', 'matched', 2, [('max_ate_rmse_m', 'rmse_m')]),
    ):
        required = [(key, field) for key, field in limits if key in gate_cfg]
        if not required:
            continue
        stats = result.get(section)
        if not isinstance(stats, dict):
            failures.append(f'{section}: missing ground truth measurements')
            continue
        count, total = stats.get(count_key), stats.get('total')
        if (not isinstance(count, int) or not isinstance(total, int)
                or not minimum <= count <= total or count < min_coverage * total):
            failures.append(f'{section}: insufficient matches ({count}/{total})')
            continue
        for key, field in required:
            value, limit = stats.get(field), gate_cfg[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                failures.append(f'{section}: invalid {field}')
            elif value > limit:
                failures.append(f'{section}: {field} {value:.4f} > {limit}')
    return failures


def format_markdown_report(entries):
    """Render a concise Markdown comparison table against published GOAT baselines."""
    lines = [
        '# scan_slam 公开真实数据集建图横比报告',
        '',
        '| 数据集 | 档位 / 模式 | 帧数 / 闭环 | 关系平移误差 (Mean±Std) | '
        '关系旋转误差 (Mean±Std) | 单帧 p50 / p99 | 峰值 RSS | GOAT 公开基线 |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |',
    ]
    for item in entries:
        r = item['result']
        rels = r.get('relations')
        ate = r.get('ate')
        if rels and rels.get('evaluated', 0) > 0:
            t_str = f"{rels['trans_mean_m']:.4f} ± {rels['trans_std_m']:.4f} m"
            r_str = f"{rels['rot_mean_deg']:.2f} ± {rels['rot_std_deg']:.2f}°"
        elif ate and ate.get('matched', 0) >= 2:
            t_str = f"ATE RMSE {ate['rmse_m']:.4f} m"
            r_str = '—'
        else:
            t_str = '—'
            r_str = '—'
        goat_str = '; '.join(
            f'{k}: {v}' for k, v in item.get('goat_ref', {}).items()
        ) or '—'
        lines.append(
            f"| {item['name']} | `{r['profile']}` / `{r['mode']}` | "
            f"{r['frames']} / {r['loops']} | **{t_str}** | **{r_str}** | "
            f"{r['ms_med']:.2f} / {r['ms_p99']:.2f} ms | {r['rss_mb']:.1f} MB | {goat_str} |"
        )
    return '\n'.join(lines) + '\n'


def resolve_eval_binary(explicit_bin):
    """Find scan_mapper_dataset_eval binary from CLI arg, env var, or common build paths."""
    candidates = [
        explicit_bin,
        os.environ.get('SCAN_SLAM_DATASET_EVAL_BIN', ''),
        str(Path(__file__).resolve().parent.parent / 'build' / 'scan_mapper_dataset_eval'),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    raise FileNotFoundError(
        'scan_mapper_dataset_eval binary not found; pass --eval-bin or set '
        'SCAN_SLAM_DATASET_EVAL_BIN'
    )


def main(argv=None):
    """CLI entry point for offline public dataset evaluation."""
    parser = argparse.ArgumentParser(
        description='Run scan_slam offline dataset mapping evaluation & GOAT comparison.'
    )
    parser.add_argument('--eval-bin', default='', help='Path to scan_mapper_dataset_eval')
    parser.add_argument(
        '--datasets', default='intel',
        help='Comma-separated registry keys (intel,mit_csail,aces,fr079)'
    )
    parser.add_argument('--input', default='', help='Custom local .clf/.slocds dataset file')
    parser.add_argument('--relations', default='', help='Custom local .relations file')
    parser.add_argument('--gt-tum', default='', help='Custom local TUM GT trajectory file')
    parser.add_argument('--profile', default='pro', choices=['lite', 'pro', 'max'])
    parser.add_argument('--async-mode', action='store_true', help='Use async pipeline instead')
    parser.add_argument('--no-odom', action='store_true', help='Disable wheel odometry input')
    parser.add_argument('--cache-dir', default='/tmp/scan_slam_datasets')
    parser.add_argument('--report-md', default='', help='Optional output Markdown path')
    parser.add_argument('--report-json', default='', help='Optional output JSON path')
    parser.add_argument('--ci-gate', action='store_true', help='Fail non-zero if gate violated')
    parser.add_argument('--max-ate-rmse', type=float, default=0.0)
    parser.add_argument('--max-rel-trans', type=float, default=0.0)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--min-coverage', type=float, default=0.95,
                        help='Required fraction of reference pairs or GT poses matched')
    args = parser.parse_args(argv)
    if not 0.0 < args.min_coverage <= 1.0:
        parser.error('--min-coverage must be in (0, 1]')
    if not all(math.isfinite(x) and x >= 0 for x in (args.max_ate_rmse, args.max_rel_trans)):
        parser.error('error limits must be finite and nonnegative')
    limits = {}
    if args.max_ate_rmse > 0.0:
        limits['max_ate_rmse_m'] = args.max_ate_rmse
    if args.max_rel_trans > 0.0:
        limits['max_rel_trans_mean_m'] = args.max_rel_trans

    eval_bin = resolve_eval_binary(args.eval_bin)
    entries = []
    all_failures = []

    if args.input:
        res = run_single_eval(
            eval_bin=eval_bin,
            input_path=args.input,
            relations_path=args.relations or None,
            gt_tum_path=args.gt_tum or None,
            profile=args.profile,
            sync_mode=not args.async_mode,
            no_odom=args.no_odom,
            max_frames=args.max_frames,
        )
        fails = evaluate_ci_gate(res, limits, args.min_coverage)
        if args.ci_gate and not limits:
            fails.append('custom input needs --max-rel-trans or --max-ate-rmse')
        all_failures.extend(f'custom: {f}' for f in fails)
        entries.append({'id': 'custom', 'name': Path(args.input).name, 'result': res})
    else:
        cache_dir = Path(args.cache_dir)
        for key in [k.strip() for k in args.datasets.split(',') if k.strip()]:
            if key not in PUBLIC_DATASETS:
                print(f'[ERROR] Unknown dataset key: {key}', file=sys.stderr)
                return 2
            meta = PUBLIC_DATASETS[key]
            log_path = cache_dir / f'{key}.clf'
            rel_path = cache_dir / f'{key}.relations'
            if not download_first_available(meta['log_urls'], log_path):
                return 3
            download_first_available(meta['rel_urls'], rel_path)
            res = run_single_eval(
                eval_bin=eval_bin,
                input_path=log_path,
                relations_path=rel_path if rel_path.exists() else None,
                profile=args.profile,
                sync_mode=not args.async_mode,
                no_odom=args.no_odom,
                max_frames=args.max_frames,
            )
            gate_cfg = dict(meta.get('ci_gate', {}))
            for metric, limit in limits.items():
                gate_cfg[metric] = min(limit, gate_cfg.get(metric, limit))
            fails = evaluate_ci_gate(res, gate_cfg, args.min_coverage)
            all_failures.extend(f'{key}: {f}' for f in fails)
            entries.append({
                'id': key,
                'name': meta['name'],
                'goat_ref': meta.get('goat_ref', {}),
                'result': res,
            })

    if not entries:
        parser.error('provide at least one dataset')
    md = format_markdown_report(entries)
    print(md)
    if args.report_md:
        Path(args.report_md).write_text(md, encoding='utf-8')
    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps({'entries': entries, 'failures': all_failures}, indent=2),
            encoding='utf-8',
        )
    if args.ci_gate and all_failures:
        print('CI GATE FAILED:\n  - ' + '\n  - '.join(all_failures), file=sys.stderr)
        return 4
    return 0


if __name__ == '__main__':
    sys.exit(main())
