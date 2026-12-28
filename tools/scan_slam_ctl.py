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

"""scan_slam sidecar UDS control CLI and zero-dependency curses TUI."""

import argparse
from collections import deque
from datetime import datetime
import glob
import io
import json
import locale
import math
import os
import platform
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time

try:
    import curses
except ImportError:  # pragma: no cover - platform dependent
    curses = None


DEFAULT_LOCALIZER_SOCK = '/tmp/scan_slam_localizer.sock'
DEFAULT_MAPPER_SOCK = '/tmp/scan_slam_mapper.sock'

LOCALIZER_CANDIDATE_SOCKS = (
    '/tmp/scan_slam_localizer.sock',
    '/opt/scan-slam/control/localizer.sock',
    '/run/scan_slam/localizer.sock',
)

MAPPER_CANDIDATE_SOCKS = (
    '/tmp/scan_slam_mapper.sock',
    '/opt/scan-slam/control/mapper.sock',
    '/run/scan_slam/mapper.sock',
)

LOCALIZER_STATE_NAMES = {
    0: 'UNINIT',
    1: 'TRACKING',
    2: 'DEGRADED',
    3: 'LOST',
    4: 'RELOCALIZING',
}

FAULT_FILTER_MODES = ('ALL', 'WARN+', 'ERROR+')
SPARK_CHARS_UTF8 = '▁▂▃▄▅▆▇█'
SPARK_CHARS_ASCII = '._-:=+*#'

ANSI_RESET = '\033[0m'
ANSI_BOLD = '\033[1m'
ANSI_DIM = '\033[2m'
ANSI_RED = '\033[31m'
ANSI_GREEN = '\033[32m'
ANSI_YELLOW = '\033[33m'
ANSI_CYAN = '\033[36m'


def _supports_utf8():
    """Return True if the terminal encoding supports UTF-8 box/block glyphs."""
    enc = getattr(sys.stdout, 'encoding', None) or locale.getpreferredencoding(False) or ''
    return 'utf' in enc.lower()


def _supports_ansi(stream=None):
    """Return True if ANSI color escapes should be emitted to the stream."""
    if os.environ.get('NO_COLOR'):
        return False
    target = sys.stdout if stream is None else stream
    return bool(getattr(target, 'isatty', lambda: False)())


def render_bar(ratio, width=12, utf8=True):
    """Render a compact progress/gauge bar for ratio in [0.0, 1.0]."""
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    fill_ch = '█' if utf8 else '#'
    empty_ch = '░' if utf8 else '-'
    return fill_ch * filled + empty_ch * (width - filled)


def render_sparkline(values, width=20, utf8=True):
    """Render a compact sparkline for a sequence of non-negative numbers."""
    pts = [max(0.0, float(v)) for v in values][-width:]
    if not pts:
        return '-'
    chars = SPARK_CHARS_UTF8 if utf8 else SPARK_CHARS_ASCII
    hi = max(pts)
    if hi <= 1e-9:
        return chars[0] * len(pts)
    n_levels = len(chars) - 1
    return ''.join(chars[min(n_levels, int(round((v / hi) * n_levels)))] for v in pts)


def is_unix_socket(path):
    """Return True if path exists and is a Unix domain socket."""
    if not path:
        return False
    try:
        st = os.stat(path)
        return stat.S_ISSOCK(st.st_mode)
    except OSError:
        return False


def infer_role_from_path(sock_path):
    """Infer node role ('mapper', 'localizer', or 'unknown') from socket path."""
    name = os.path.basename(sock_path or '').lower()
    if 'mapper' in name:
        return 'mapper'
    if 'localizer' in name:
        return 'localizer'
    return 'unknown'


def infer_role_from_status(status_resp, sock_path=''):
    """Infer node role from a status JSON response with socket-path fallback."""
    if isinstance(status_resp, dict) and status_resp.get('ok'):
        if 'num_keyframes' in status_resp or 'num_finished_submaps' in status_resp:
            return 'mapper'
        if 'fine_on' in status_resp or 'active_zones' in status_resp:
            return 'localizer'
    return infer_role_from_path(sock_path)


def discover_sockets(extra_dirs=None):
    """Discover existing scan_slam UDS control sockets as (role, path) tuples."""
    seen = set()
    found = []

    def _add(role, path):
        """Register a socket candidate if it exists."""
        if not path or path in seen:
            return
        if is_unix_socket(path):
            seen.add(path)
            found.append((role, path))

    _add('localizer', os.environ.get('SLOC_LOCALIZER_CONTROL_SOCKET', ''))
    _add('mapper', os.environ.get('SLOC_MAPPER_CONTROL_SOCKET', ''))
    env_generic = os.environ.get('SLOC_CONTROL_SOCKET', '')
    if env_generic:
        _add(infer_role_from_path(env_generic), env_generic)

    control_dir = os.environ.get('CYBER_SDP_SLAM_CONTROL_DIR')
    if control_dir:
        for role in ('mapper', 'localizer'):
            _add(role, os.path.join(control_dir, role + '.sock'))

    for path in LOCALIZER_CANDIDATE_SOCKS:
        _add('localizer', path)
    for path in MAPPER_CANDIDATE_SOCKS:
        _add('mapper', path)

    scan_patterns = [
        '/tmp/scan_slam_*.sock',
        '/opt/scan-slam/control/*.sock',
        '/run/scan_slam/*.sock',
    ]
    if extra_dirs:
        for directory in extra_dirs:
            scan_patterns.append(os.path.join(directory, '*.sock'))

    for pattern in scan_patterns:
        for path in sorted(glob.glob(pattern)):
            # The node control endpoint is not a pipeline telemetry source.
            if os.path.basename(path) != 'mapping.sock':
                _add(infer_role_from_path(path), path)

    return found


def resolve_socket(sock_arg=None, target='auto', discovered=None):
    """Resolve target UDS socket path using explicit flag, target role, or auto-discovery."""
    if sock_arg:
        return sock_arg

    items = discover_sockets() if discovered is None else list(discovered)
    if target == 'mapper':
        for role, path in items:
            if role == 'mapper':
                return path
        return os.environ.get('SLOC_MAPPER_CONTROL_SOCKET') or DEFAULT_MAPPER_SOCK

    if target == 'localizer':
        for role, path in items:
            if role == 'localizer':
                return path
        return os.environ.get('SLOC_LOCALIZER_CONTROL_SOCKET') or DEFAULT_LOCALIZER_SOCK

    if items:
        return items[0][1]
    return os.environ.get('SLOC_CONTROL_SOCKET') or DEFAULT_LOCALIZER_SOCK


def default_output_path(kind, role='node', now=None):
    """Generate a timestamped default output path for save/record commands."""
    ts = (now or datetime.now()).strftime('%Y%m%d_%H%M%S')
    if kind == 'map':
        return f'/tmp/scan_slam_map_{ts}'
    if kind == 'session':
        return f'/tmp/scan_slam_session_{ts}.ssmap'
    if kind == 'record':
        tag = role if role in ('mapper', 'localizer') else 'node'
        return f'/tmp/scan_slam_{tag}_{ts}.slocraw'
    if kind == 'patch':
        return f'/tmp/scan_slam_patch_{ts}'
    return f'/tmp/scan_slam_{kind}_{ts}'


def parse_scalar_value(raw):
    """Parse a CLI shorthand value into bool, int, float, or str."""
    text = raw.strip()
    low = text.lower()
    if low == 'true':
        return True
    if low == 'false':
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        val = float(text)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return text


def parse_kv_params(items):
    """Parse key=value pairs (or a single JSON object string) into a dict."""
    if not items:
        raise ValueError('expected at least one key=value pair or JSON object')
    if len(items) == 1 and items[0].strip().startswith('{'):
        parsed = json.loads(items[0])
        if not isinstance(parsed, dict):
            raise ValueError('JSON parameter payload must be an object')
        return parsed

    params = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'invalid parameter "{item}", expected key=value')
        key, val = item.split('=', 1)
        key = key.strip()
        if not key:
            raise ValueError(f'empty parameter key in "{item}"')
        params[key] = parse_scalar_value(val)
    return params


def send_uds_command(sock_path, payload, timeout_s=5.0):
    """Send a single-line JSON command over Unix Domain Socket and parse JSON response."""
    raw = (json.dumps(payload, separators=(',', ':')) + '\n').encode('utf-8')
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            s.connect(sock_path)
            s.sendall(raw)
            chunks = []
            while True:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
                if b'\n' in data:
                    break
    except OSError as exc:
        return {'ok': False, 'error': f'socket error ({sock_path}): {exc}'}

    text = b''.join(chunks).decode('utf-8', errors='replace').strip()
    if not text:
        return {'ok': False, 'error': 'empty response'}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {'ok': False, 'error': 'invalid json response', 'raw': text}


def _parse_roi(roi_str):
    """Parse ROI string min_x,max_x,min_y,max_y into four floats."""
    parts = [float(v.strip()) for v in roi_str.split(',')]
    if len(parts) != 4:
        raise ValueError('ROI must be "min_x,max_x,min_y,max_y"')
    return parts[0], parts[1], parts[2], parts[3]


def build_command_payload(args, role='node'):
    """Build UDS JSON request payload from parsed CLI arguments."""
    action = args.action
    if action == 'status':
        return {'cmd': 'status'}
    if action == 'set-param':
        payload = json.loads(args.params_json)
        payload['cmd'] = 'set_param'
        return payload
    if action == 'set':
        payload = parse_kv_params(args.pairs)
        payload['cmd'] = 'set_param'
        return payload
    if action == 'export-patch':
        x0, x1, y0, y1 = _parse_roi(args.roi)
        out_path = args.out or default_output_path('patch', role=role)
        return {
            'cmd': 'export_patch',
            'min_x': x0,
            'max_x': x1,
            'min_y': y0,
            'max_y': y1,
            'res': args.res,
            'margin': args.margin,
            'out': out_path,
        }
    if action == 'register-patch':
        return {
            'cmd': 'register_patch',
            'zone': args.zone,
            'yaml': args.yaml,
            'sigma': args.sigma,
        }
    if action == 'clear-patches':
        return {'cmd': 'clear_patches'}
    if action == 'relocalize':
        return {'cmd': 'relocalize'}
    if action == 'save-map':
        out_path = args.out or default_output_path('map', role=role)
        payload = {'cmd': 'save_map', 'out': out_path}
        if getattr(args, 'align', False):
            payload['auto_align'] = True
        return payload
    if action == 'save-session':
        out_path = args.out or default_output_path('session', role=role)
        return {'cmd': 'save_session', 'out': out_path}
    if action == 'record-start':
        out_path = args.out or default_output_path('record', role=role)
        return {
            'cmd': 'record_start',
            'out': out_path,
            'max_mb': args.max_mb,
            'max_files': args.max_files,
        }
    if action == 'record-stop':
        return {'cmd': 'record_stop'}
    if action == 'faults':
        return {'cmd': 'faults'}
    if action == 'sys-procs':
        return {'cmd': 'sys_procs', 'refresh': bool(args.refresh)}
    if action == 'blackbox-trigger':
        return {'cmd': 'blackbox_trigger', 'detail': args.detail}
    return json.loads(args.raw_json)


def format_overview_lines(status_resp, role):
    """Format status JSON into concise display lines for TUI and plain menu."""
    if not isinstance(status_resp, dict) or not status_resp.get('ok'):
        err = (status_resp or {}).get('error', 'no response')
        return [f'Status: OFFLINE ({err})']

    lines = []
    pose = status_resp.get('pose')
    if isinstance(pose, list) and len(pose) >= 3:
        deg = math.degrees(float(pose[2]))
        lines.append(
            f'Pose       : x={pose[0]:.3f} m  y={pose[1]:.3f} m  '
            f'yaw={pose[2]:.3f} rad ({deg:.1f} deg)')

    if role == 'mapper':
        kf = status_resp.get('num_keyframes', 0)
        sm = status_resp.get('num_finished_submaps', 0)
        lc = status_resp.get('num_loop_closures', 0)
        glc = status_resp.get('num_global_loop_closures', 0)
        lines.append(
            f'Mapping    : keyframes={kf}  submaps={sm}  loops={lc} (global={glc})')
        lines.append(
            f'Timing     : match={status_resp.get("match_cpu_ms", 0.0):.2f} ms  '
            f'loop={status_resp.get("loop_cpu_ms", 0.0):.2f} ms  '
            f'dropped={status_resp.get("worker_dropped", 0)}')
    else:
        st_code = status_resp.get('state', -1)
        st_name = LOCALIZER_STATE_NAMES.get(st_code, str(st_code))
        fine_on = 'ON' if status_resp.get('fine_on') else 'OFF'
        zones = status_resp.get('active_zones') or '-'
        patch_z = status_resp.get('active_patch_zone') or '-'
        lines.append(
            f'Localizer  : state={st_name}  fine={fine_on}  '
            f'zones={zones}  patch={patch_z}')
        lines.append(
            f'Timing     : match={status_resp.get("match_cpu_ms", 0.0):.2f} ms  '
            f'global={status_resp.get("global_cpu_ms", 0.0):.2f} ms  '
            f'dropped={status_resp.get("worker_dropped", 0)}  '
            f'gyro_bias={status_resp.get("gyro_bias", 0.0):.4f}')

    rec_on = 'REC' if status_resp.get('recording') else 'IDLE'
    lines.append(
        f'Recording  : {rec_on}  scans={status_resp.get("recorded_scans", 0)}  '
        f'results={status_resp.get("recorded_results", 0)}  '
        f'dropped={status_resp.get("recorder_dropped", 0)}')
    lines.append(
        f'Diagnostics: total_faults={status_resp.get("total_faults", 0)}  '
        f'blackbox_dumps={status_resp.get("blackbox_dumps", 0)}')

    if status_resp.get('governor_enabled'):
        lines.append(
            f'Governor   : state={status_resp.get("governor_state", "?")}  '
            f'cpu={status_resp.get("system_cpu_pct", 0.0):.1f}%  '
            f'temp={status_resp.get("max_temp_c", 0.0):.1f}C  '
            f'shed={status_resp.get("shed_level", 0)}')
        lines.append(
            f'Resources  : mem_avail={status_resp.get("mem_avail_mb", 0.0):.0f} MB  '
            f'disk_free={status_resp.get("disk_free_mb", 0.0):.0f} MB  '
            f'load1m={status_resp.get("loadavg_1m", 0.0):.2f}  '
            f'iowait={status_resp.get("iowait_pct", 0.0):.1f}%')
        lines.append(
            f'Pressure   : psi_cpu={status_resp.get("psi_cpu10", 0.0):.1f}  '
            f'psi_mem={status_resp.get("psi_mem10", 0.0):.1f}  '
            f'psi_io={status_resp.get("psi_io10", 0.0):.1f}  '
            f'jitter={status_resp.get("jitter_ms", 0.0):.2f} ms')
    else:
        lines.append('Governor   : disabled')
    return lines


def _fault_matches_filter(sev, severity_filter):
    """Return True if severity passes the active filter ('ALL', 'WARN+', 'ERROR+')."""
    if severity_filter == 'ERROR+':
        return sev in ('ERROR', 'CRITICAL', 'FATAL')
    if severity_filter == 'WARN+':
        return sev in ('WARN', 'WARNING', 'ERROR', 'CRITICAL', 'FATAL')
    return True


def format_fault_lines(faults_resp, limit=15, severity_filter='ALL', scroll_offset=0):
    """Format faults JSON into display rows as (severity, text) tuples."""
    if not isinstance(faults_resp, dict) or not faults_resp.get('ok'):
        err = (faults_resp or {}).get('error', 'no response')
        return [('ERROR', f'Faults unavailable: {err}')]

    total = faults_resp.get('total_faults', 0)
    raw_items = faults_resp.get('faults', [])
    filtered = [
        item for item in reversed(raw_items)
        if _fault_matches_filter(str(item.get('severity', 'INFO')).upper(), severity_filter)
    ]
    n_filt = len(filtered)
    max_offset = max(0, n_filt - max(1, limit))
    offset = max(0, min(int(scroll_offset), max_offset))
    page = filtered[offset:offset + max(1, limit)]

    filter_tag = f'  filter={severity_filter}' if severity_filter != 'ALL' else ''
    scroll_tag = f'  [{offset + 1}-{offset + len(page)}/{n_filt}]' if n_filt > 0 else ''
    header = (
        f'Total faults: {total}  (showing latest {len(page)}'
        f'{filter_tag}{scroll_tag})'
    )
    rows = [('HEADER', header)]
    if not page:
        msg = (
            'No recent fault events.' if severity_filter == 'ALL'
            else f'No fault events matching {severity_filter}.'
        )
        rows.append(('INFO', msg))
        return rows

    for item in page:
        sev = str(item.get('severity', 'INFO')).upper()
        stamp = float(item.get('stamp_s', 0.0))
        code = item.get('code', '?')
        v1 = item.get('v1', 0.0)
        v2 = item.get('v2', 0.0)
        detail = item.get('detail', '')
        line = f'[{sev:<5}] t={stamp:9.2f}s  {code}  v1={v1:.2f} v2={v2:.2f}'
        if detail:
            line += f'  {detail}'
        rows.append((sev, line))
    return rows


def format_sys_procs_lines(procs_resp, limit=6, utf8=True):
    """Format sys_procs JSON into concise display lines with optional CPU bars."""
    if not isinstance(procs_resp, dict) or not procs_resp.get('ok'):
        err = (procs_resp or {}).get('error', 'no response')
        return [f'Sys-Procs unavailable: {err}']
    if not procs_resp.get('governor_enabled'):
        return ['Resource Governor is disabled on this node.']

    lines = []
    h = procs_resp.get('health', {})
    reason = procs_resp.get('trigger_reason', '-')
    lines.append(
        f'Snapshot: reason={reason}  cpu={h.get("system_cpu_pct", 0.0):.1f}%  '
        f'temp={h.get("max_temp_c", 0.0):.1f}C  '
        f'mem_avail={h.get("mem_avail_mb", 0.0):.0f} MB  '
        f'swap={h.get("swap_used_mb", 0.0):.0f} MB')

    top_cpu = procs_resp.get('top_cpu', [])[:limit]
    lines.append('Top CPU processes:')
    if not top_cpu:
        lines.append('  (none)')
    else:
        for p in top_cpu:
            cpu_pct = float(p.get('cpu_pct', 0.0))
            bar = render_bar(min(1.0, cpu_pct / 100.0), width=8, utf8=utf8)
            lines.append(
                f'  PID {p.get("pid", 0):<6} [{bar}] cpu={cpu_pct:5.1f}%  '
                f'rss={p.get("rss_mb", 0.0):6.1f} MB  [{p.get("state", "?")}]  '
                f'{p.get("comm", "")}')

    top_mem = procs_resp.get('top_mem', [])[:limit]
    lines.append('Top Memory processes:')
    if not top_mem:
        lines.append('  (none)')
    else:
        for p in top_mem:
            lines.append(
                f'  PID {p.get("pid", 0):<6} rss={p.get("rss_mb", 0.0):6.1f} MB  '
                f'cpu={p.get("cpu_pct", 0.0):5.1f}%  [{p.get("state", "?")}]  '
                f'{p.get("comm", "")}')
    return lines


def format_nodes_table(sockets, timeout_s=1.0):
    """Probe discovered sockets and return a list of node status dicts."""
    rows = []
    for role, path in sockets:
        resp = send_uds_command(path, {'cmd': 'status'}, timeout_s=timeout_s)
        online = bool(resp.get('ok'))
        live_role = infer_role_from_status(resp, path) if online else role
        rows.append({
            'role': live_role,
            'socket': path,
            'online': online,
            'recording': bool(resp.get('recording', False)) if online else False,
            'faults': int(resp.get('total_faults', 0)) if online else 0,
            'error': '' if online else str(resp.get('error', 'unreachable')),
        })
    return rows


def format_pretty_response(action, resp, role='node', color=False, utf8=True):
    """Format one-shot CLI response into clean human-readable text."""
    def _c(text, code):
        """Wrap text in ANSI code when color is enabled."""
        return f'{code}{text}{ANSI_RESET}' if color else text

    if action == 'status':
        ok = bool(isinstance(resp, dict) and resp.get('ok'))
        badge = _c('ONLINE', ANSI_GREEN + ANSI_BOLD) if ok else _c('OFFLINE', ANSI_RED + ANSI_BOLD)
        header = f'scan_slam [{role.upper()}] {badge}'
        sep = ('─' if utf8 else '-') * 62
        out = [header, sep]
        for line in format_overview_lines(resp, role):
            if 'REC' in line and line.startswith('Recording'):
                out.append(_c(line, ANSI_GREEN + ANSI_BOLD))
            elif 'OFFLINE' in line:
                out.append(_c(line, ANSI_RED + ANSI_BOLD))
            else:
                out.append(line)
        if ok and resp.get('governor_enabled'):
            cpu = float(resp.get('system_cpu_pct', 0.0))
            temp = float(resp.get('max_temp_c', 0.0))
            cpu_bar = render_bar(cpu / 100.0, width=16, utf8=utf8)
            tmp_bar = render_bar(temp / 100.0, width=16, utf8=utf8)
            out.append(f'CPU Gauge  : [{cpu_bar}] {cpu:5.1f}%')
            out.append(f'Temp Gauge : [{tmp_bar}] {temp:5.1f}C')
        return '\n'.join(out)

    if action == 'faults':
        out = []
        for sev, text in format_fault_lines(resp, limit=20):
            if sev in ('ERROR', 'CRITICAL', 'FATAL'):
                out.append(_c(text, ANSI_RED + ANSI_BOLD))
            elif sev in ('WARN', 'WARNING'):
                out.append(_c(text, ANSI_YELLOW))
            elif sev == 'HEADER':
                out.append(_c(text, ANSI_CYAN + ANSI_BOLD))
            else:
                out.append(text)
        return '\n'.join(out)

    if action == 'sys-procs':
        return '\n'.join(format_sys_procs_lines(resp, limit=8, utf8=utf8))

    ok = bool(isinstance(resp, dict) and resp.get('ok'))
    tag = _c('OK', ANSI_GREEN + ANSI_BOLD) if ok else _c('FAIL', ANSI_RED + ANSI_BOLD)
    body = json.dumps(resp, indent=2, ensure_ascii=False)
    return f'[{tag}] {action}\n{body}'


def _safe_addstr(win, y, x, text, attr=0):
    """Write text clipped to window boundaries without raising curses.error."""
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x >= max_x:
        return
    avail = max_x - x - 1
    if avail <= 0:
        return
    clipped = text[:avail]
    try:
        win.addstr(y, x, clipped, attr)
    except curses.error:
        pass


def _draw_box(win, y, x, h, w, title='', attr=0, utf8=True):
    """Draw a lightweight bordered panel with an optional title."""
    if h < 3 or w < 6:
        return
    tl, tr, bl, br, hz, vt = (
        ('┌', '┐', '└', '┘', '─', '│') if utf8 else ('+', '+', '+', '+', '-', '|')
    )
    top = tl + hz * (w - 2) + tr
    bot = bl + hz * (w - 2) + br
    _safe_addstr(win, y, x, top, attr)
    if title:
        label = f' {title} '
        _safe_addstr(win, y, x + 2, label[:max(0, w - 4)], attr | curses.A_BOLD)
    for row in range(y + 1, y + h - 1):
        _safe_addstr(win, row, x, vt, attr)
        _safe_addstr(win, row, x + w - 1, vt, attr)
    _safe_addstr(win, y + h - 1, x, bot, attr)


def _prompt_curses_input(stdscr, prompt, default_val=''):
    """Prompt for a single line of text at the bottom of the curses screen."""
    max_y, max_x = stdscr.getmaxyx()
    hint = f'{prompt} [{default_val}]: ' if default_val else f'{prompt}: '
    _safe_addstr(stdscr, max_y - 1, 0, ' ' * max(0, max_x - 1), curses.A_REVERSE)
    _safe_addstr(stdscr, max_y - 1, 0, hint, curses.A_REVERSE)
    stdscr.refresh()

    curses.echo()
    curses.curs_set(1)
    stdscr.nodelay(False)
    try:
        start_x = min(len(hint), max(0, max_x - 2))
        raw = stdscr.getstr(max_y - 1, start_x, max(1, max_x - start_x - 1))
        text = raw.decode('utf-8', errors='replace').strip()
    except (curses.error, KeyboardInterrupt):
        text = ''
    finally:
        curses.noecho()
        curses.curs_set(0)
        stdscr.nodelay(True)
    return text if text else default_val


class _TuiState:
    """Mutable state container for the curses TUI loop."""

    def __init__(self, sockets, active_idx, timeout_s, refresh_s):
        """Initialize TUI polling, trend history, and navigation state."""
        self.sockets = sockets
        self.active_idx = active_idx
        self.timeout_s = timeout_s
        self.refresh_s = refresh_s
        self.tab = 1
        self.last_poll = 0.0
        self.paused = False
        self.show_help = False
        self.fault_filter_idx = 0
        self.fault_scroll = 0
        self.status_resp = {}
        self.faults_resp = {}
        self.procs_resp = {}
        self.role = infer_role_from_path(self.current_sock)
        self.message = 'Ready. Press 1-3 tabs, Space pause, +/- rate, ? help, q quit.'
        self.message_level = 'info'
        self.match_ms_hist = deque(maxlen=32)
        self.worker_ms_hist = deque(maxlen=32)
        self.cpu_pct_hist = deque(maxlen=32)

    @property
    def current_sock(self):
        """Return currently selected socket path."""
        return self.sockets[self.active_idx][1]

    @property
    def fault_filter(self):
        """Return active fault severity filter label."""
        return FAULT_FILTER_MODES[self.fault_filter_idx]

    def set_toast(self, text, level='info'):
        """Update bottom status toast message with timestamp and severity."""
        ts = datetime.now().strftime('%H:%M:%S')
        self.message = f'[{ts}] {text}'
        self.message_level = level

    def cycle_fault_filter(self):
        """Cycle fault severity filter across ALL -> WARN+ -> ERROR+."""
        self.fault_filter_idx = (self.fault_filter_idx + 1) % len(FAULT_FILTER_MODES)
        self.fault_scroll = 0
        self.set_toast(f'Fault filter -> {self.fault_filter}')

    def adjust_refresh(self, delta):
        """Adjust refresh interval clamped to [0.2, 5.0] seconds."""
        self.refresh_s = round(max(0.2, min(5.0, self.refresh_s + delta)), 1)
        self.set_toast(f'Refresh interval -> {self.refresh_s:.1f}s')

    def poll(self, force_procs_refresh=False):
        """Poll active tab endpoints from current UDS socket and update sparklines."""
        sock = self.current_sock
        self.status_resp = send_uds_command(sock, {'cmd': 'status'}, timeout_s=self.timeout_s)
        self.role = infer_role_from_status(self.status_resp, sock)
        if self.status_resp.get('ok'):
            self.match_ms_hist.append(float(self.status_resp.get('match_cpu_ms', 0.0)))
            w_key = 'loop_cpu_ms' if self.role == 'mapper' else 'global_cpu_ms'
            self.worker_ms_hist.append(float(self.status_resp.get(w_key, 0.0)))
            if self.status_resp.get('governor_enabled'):
                self.cpu_pct_hist.append(float(self.status_resp.get('system_cpu_pct', 0.0)))
        if self.tab == 2:
            self.faults_resp = send_uds_command(sock, {'cmd': 'faults'}, timeout_s=self.timeout_s)
        elif self.tab == 3:
            self.procs_resp = send_uds_command(
                sock, {'cmd': 'sys_procs', 'refresh': force_procs_refresh},
                timeout_s=self.timeout_s)
        self.last_poll = time.monotonic()

    def switch_socket(self):
        """Refresh discovered sockets and cycle to the next socket."""
        latest = discover_sockets()
        if latest:
            cur = self.current_sock
            self.sockets = latest
            paths = [p for _, p in latest]
            if cur in paths:
                self.active_idx = (paths.index(cur) + 1) % len(latest)
            else:
                self.active_idx = 0
        else:
            self.active_idx = (self.active_idx + 1) % len(self.sockets)
        self.role = infer_role_from_path(self.current_sock)
        self.match_ms_hist.clear()
        self.worker_ms_hist.clear()
        self.cpu_pct_hist.clear()
        self.fault_scroll = 0
        self.set_toast(f'Switched target -> {self.current_sock}')
        self.poll()


def _render_overview_cards(stdscr, state, body_top, body_bottom, max_x, color_fn, utf8):
    """Render two-column card dashboard on wide screens or stacked layout on narrow screens."""
    avail_h = body_bottom - body_top
    status = state.status_resp
    if not isinstance(status, dict) or not status.get('ok'):
        err = (status or {}).get('error', 'no response')
        _draw_box(stdscr, body_top, 1, min(5, avail_h), max_x - 2, 'Connection', color_fn(3), utf8)
        _safe_addstr(
            stdscr, body_top + 1, 3,
            f'Status : OFFLINE ({err})', color_fn(3, curses.A_BOLD))
        _safe_addstr(
            stdscr, body_top + 2, 3,
            'Hint   : Press [Tab] to switch socket or [f] to retry')
        return

    # Left card: SLAM & Timing + Sparklines
    slam_rows = []
    pose = status.get('pose')
    if isinstance(pose, list) and len(pose) >= 3:
        deg = math.degrees(float(pose[2]))
        slam_rows.append((
            f'Pose     : ({pose[0]:.2f}, {pose[1]:.2f}) m  yaw {deg:.1f} deg', 0))
    if state.role == 'mapper':
        slam_rows.append((
            f'Graph    : kf={status.get("num_keyframes", 0)}  '
            f'submaps={status.get("num_finished_submaps", 0)}  '
            f'loops={status.get("num_loop_closures", 0)} '
            f'(G={status.get("num_global_loop_closures", 0)})', 0))
        dropped = int(status.get('worker_dropped', 0))
        drop_attr = color_fn(3 if dropped >= 10 else 2, curses.A_BOLD) if dropped > 0 else 0
        slam_rows.append((
            f'Match    : {status.get("match_cpu_ms", 0.0):.2f} ms  '
            f'Loop: {status.get("loop_cpu_ms", 0.0):.1f} ms', 0))
        slam_rows.append((f'Worker   : dropped={dropped}', drop_attr))
    else:
        st_code = status.get('state', -1)
        st_name = LOCALIZER_STATE_NAMES.get(st_code, str(st_code))
        st_attr = (
            color_fn(1, curses.A_BOLD) if st_name == 'TRACKING'
            else color_fn(2 if st_name == 'DEGRADED' else 3, curses.A_BOLD)
        )
        fine_on = 'ON' if status.get('fine_on') else 'OFF'
        slam_rows.append((f'State    : {st_name}  fine={fine_on}', st_attr))
        slam_rows.append((
            f'Zones    : {status.get("active_zones") or "-"}  '
            f'patch={status.get("active_patch_zone") or "-"}', 0))
        slam_rows.append((
            f'Timing   : match={status.get("match_cpu_ms", 0.0):.2f} ms  '
            f'global={status.get("global_cpu_ms", 0.0):.1f} ms', 0))
        slam_rows.append((
            f'GyroBias : {status.get("gyro_bias", 0.0):.4f} rad/s  '
            f'dropped={status.get("worker_dropped", 0)}', 0))

    sp_match = render_sparkline(state.match_ms_hist, width=18, utf8=utf8)
    sp_work = render_sparkline(state.worker_ms_hist, width=18, utf8=utf8)
    slam_rows.append((f'MatchTrd : {sp_match}', color_fn(4)))
    slam_rows.append((f'WorkTrd  : {sp_work}', color_fn(4)))

    # Right card: Recording, Diagnostics & Governor Gauges
    sys_rows = []
    rec_on = bool(status.get('recording'))
    rec_attr = color_fn(1, curses.A_BOLD) if rec_on else 0
    sys_rows.append((
        f'Record   : {"REC" if rec_on else "IDLE"}  '
        f'scans={status.get("recorded_scans", 0)}  '
        f'drop={status.get("recorder_dropped", 0)}', rec_attr))
    faults_n = int(status.get('total_faults', 0))
    f_attr = color_fn(2, curses.A_BOLD) if faults_n > 0 else 0
    sys_rows.append((
        f'Faults   : {faults_n}  blackbox={status.get("blackbox_dumps", 0)}', f_attr))
    if status.get('governor_enabled'):
        cpu = float(status.get('system_cpu_pct', 0.0))
        temp = float(status.get('max_temp_c', 0.0))
        cpu_attr = color_fn(3 if cpu >= 85 else (2 if cpu >= 65 else 1))
        tmp_attr = color_fn(3 if temp >= 80 else (2 if temp >= 68 else 1))
        sys_rows.append((
            f'CPU      : [{render_bar(cpu / 100.0, 10, utf8)}] {cpu:5.1f}%  '
            f'shed={status.get("shed_level", 0)}', cpu_attr))
        sys_rows.append((
            f'Temp     : [{render_bar(temp / 100.0, 10, utf8)}] {temp:5.1f}C  '
            f'state={status.get("governor_state", "?")}', tmp_attr))
        sys_rows.append((
            f'Memory   : avail={status.get("mem_avail_mb", 0.0):.0f} MB  '
            f'disk={status.get("disk_free_mb", 0.0):.0f} MB', 0))
        sys_rows.append((
            f'Load/PSI : load={status.get("loadavg_1m", 0.0):.2f}  '
            f'psi_c={status.get("psi_cpu10", 0.0):.1f}  '
            f'jit={status.get("jitter_ms", 0.0):.1f}ms', 0))
        sys_rows.append((
            f'CPUTrd   : {render_sparkline(state.cpu_pct_hist, 18, utf8)}', color_fn(4)))
    else:
        sys_rows.append(('Governor : disabled', 0))

    if max_x >= 92 and avail_h >= 10:
        col_w = (max_x - 3) // 2
        card_h = min(avail_h, max(len(slam_rows), len(sys_rows)) + 2)
        _draw_box(
            stdscr, body_top, 1, card_h, col_w,
            f'SLAM ({state.role.upper()})', color_fn(4), utf8)
        for i, (txt, attr) in enumerate(slam_rows[:card_h - 2]):
            _safe_addstr(stdscr, body_top + 1 + i, 3, txt[:col_w - 4], attr)

        rx = 2 + col_w
        rw = max_x - rx - 1
        _draw_box(stdscr, body_top, rx, card_h, rw, 'Recording & System', color_fn(4), utf8)
        for i, (txt, attr) in enumerate(sys_rows[:card_h - 2]):
            _safe_addstr(stdscr, body_top + 1 + i, rx + 2, txt[:rw - 4], attr)
    else:
        row = body_top
        for txt, attr in slam_rows + sys_rows:
            if row >= body_bottom:
                break
            _safe_addstr(stdscr, row, 2, txt, attr)
            row += 1


def _render_help_overlay(stdscr, max_y, max_x, color_fn, utf8):
    """Render centered keyboard shortcuts modal overlay."""
    lines = [
        '1 / 2 / 3      Switch tab (Overview / Faults / Sys-Procs)',
        'Tab            Cycle active scan_slam UDS socket',
        'Space          Pause / Resume auto-refresh',
        '+ / -          Increase / Decrease refresh interval (0.2-5.0s)',
        'f              Force immediate refresh (/proc scan on Tab 3)',
        'v              Cycle fault severity filter (ALL/WARN+/ERROR+)',
        'Up/Down, j/k   Scroll fault list on Tab 2',
        'r              Toggle SLOCRAW1 recording start / stop',
        'b              Trigger manual blackbox dump',
        'm / a          Save global map / Save auto-aligned map',
        's              Save binary .ssmap session',
        'g / p          Trigger global relocalize / Set runtime params',
        '? / h / Esc    Toggle or close this help window',
        'q              Quit TUI',
    ]
    box_w = min(max_x - 4, 68)
    box_h = min(max_y - 4, len(lines) + 3)
    if box_w < 30 or box_h < 6:
        return
    top = max(1, (max_y - box_h) // 2)
    left = max(1, (max_x - box_w) // 2)
    for r in range(top, top + box_h):
        _safe_addstr(stdscr, r, left, ' ' * box_w)
    _draw_box(stdscr, top, left, box_h, box_w, 'Keyboard Shortcuts', color_fn(4), utf8)
    for i, line in enumerate(lines[:box_h - 2]):
        _safe_addstr(stdscr, top + 1 + i, left + 2, line[:box_w - 4])


def _curses_main(stdscr, state):
    """Run the main curses rendering and keyboard event loop."""
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)
    utf8 = _supports_utf8()

    has_colors = curses.has_colors()
    if has_colors:
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        curses.init_pair(4, curses.COLOR_CYAN, -1)

    def _color(pair_id, extra=0):
        """Return curses color attribute when supported."""
        if has_colors:
            return curses.color_pair(pair_id) | extra
        return extra

    state.poll()

    while True:
        now = time.monotonic()
        if not state.paused and (now - state.last_poll >= state.refresh_s):
            state.poll()

        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        online = bool(state.status_resp.get('ok'))
        badge = 'ONLINE' if online else 'OFFLINE'
        pause_tag = ' [PAUSED]' if state.paused else ''
        header = (
            f' scan_slam TUI | [{state.role.upper()}] {state.current_sock} '
            f'| {badge}{pause_tag} | {state.refresh_s:.1f}s '
        )
        hdr_attr = _color(1 if online else 3, curses.A_REVERSE | curses.A_BOLD)
        _safe_addstr(stdscr, 0, 0, header.ljust(max(0, max_x - 1)), hdr_attr)

        t1 = '[1] Overview' if state.tab == 1 else ' 1  Overview '
        t2 = '[2] Faults' if state.tab == 2 else ' 2  Faults '
        t3 = '[3] Sys-Procs' if state.tab == 3 else ' 3  Sys-Procs '
        tab_bar = (
            f' {t1} | {t2} | {t3} | '
            f'Nodes: {len(state.sockets)} (Tab) | [?] Help'
        )
        _safe_addstr(stdscr, 1, 0, tab_bar, _color(4, curses.A_BOLD))
        sep_ch = '─' if utf8 else '-'
        _safe_addstr(stdscr, 2, 0, sep_ch * max(0, max_x - 1))

        body_top = 3
        body_bottom = max(body_top + 1, max_y - 3)
        avail_rows = body_bottom - body_top

        if state.tab == 1:
            _render_overview_cards(
                stdscr, state, body_top, body_bottom, max_x, _color, utf8)
        elif state.tab == 2:
            rows = format_fault_lines(
                state.faults_resp,
                limit=max(1, avail_rows - 1),
                severity_filter=state.fault_filter,
                scroll_offset=state.fault_scroll,
            )
            for idx, (sev, text) in enumerate(rows[:avail_rows]):
                attr = 0
                if sev in ('ERROR', 'CRITICAL', 'FATAL'):
                    attr = _color(3, curses.A_BOLD)
                elif sev in ('WARN', 'WARNING'):
                    attr = _color(2)
                elif sev == 'HEADER':
                    attr = _color(4, curses.A_BOLD)
                _safe_addstr(stdscr, body_top + idx, 1, text, attr)
        else:
            proc_limit = max(2, (avail_rows - 4) // 2)
            lines = format_sys_procs_lines(state.procs_resp, limit=proc_limit, utf8=utf8)
            for idx, line in enumerate(lines[:avail_rows]):
                attr = _color(4, curses.A_BOLD) if line.startswith('Top ') else 0
                if '[D]' in line:
                    attr = _color(3, curses.A_BOLD)
                _safe_addstr(stdscr, body_top + idx, 1, line, attr)

        if state.show_help:
            _render_help_overlay(stdscr, max_y, max_x, _color, utf8)

        if state.role == 'mapper':
            keys_line = (
                ' [r]Rec [b]BB [m]Map [a]Align [s]Sess '
                '[Spc]Pause [+/-]Rate [v]Filt [?]Help [q]Quit'
            )
        else:
            keys_line = (
                ' [r]Rec [b]BB [g]Reloc [p]Param '
                '[Spc]Pause [+/-]Rate [v]Filt [?]Help [q]Quit'
            )
        _safe_addstr(stdscr, max_y - 2, 0, keys_line.ljust(max(0, max_x - 1)), curses.A_REVERSE)
        toast_attr = (
            _color(1, curses.A_BOLD) if state.message_level == 'ok'
            else (_color(3, curses.A_BOLD) if state.message_level == 'err' else 0)
        )
        _safe_addstr(stdscr, max_y - 1, 0, f' {state.message}', toast_attr)
        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            time.sleep(0.05)
            continue

        if state.show_help and ch in (27, ord('?'), ord('h'), ord('H'), ord('q')):
            state.show_help = False
            continue
        if ch in (ord('q'), ord('Q')):
            break
        if ch in (ord('?'), ord('h'), ord('H')):
            state.show_help = not state.show_help
        elif ch == ord(' '):
            state.paused = not state.paused
            state.set_toast('Paused auto-refresh.' if state.paused else 'Resumed auto-refresh.')
        elif ch in (ord('+'), ord('=')):
            state.adjust_refresh(0.2)
        elif ch in (ord('-'), ord('_')):
            state.adjust_refresh(-0.2)
        elif ch in (ord('v'), ord('V')):
            state.cycle_fault_filter()
        elif ch in (curses.KEY_DOWN, ord('j')) and state.tab == 2:
            state.fault_scroll += 1
        elif ch in (curses.KEY_UP, ord('k')) and state.tab == 2:
            state.fault_scroll = max(0, state.fault_scroll - 1)
        elif ch == ord('1'):
            state.tab = 1
            state.poll()
        elif ch == ord('2'):
            state.tab = 2
            state.fault_scroll = 0
            state.poll()
        elif ch == ord('3'):
            state.tab = 3
            state.poll()
        elif ch == 9:  # Tab
            state.switch_socket()
        elif ch in (ord('f'), ord('F')):
            state.poll(force_procs_refresh=(state.tab == 3))
            state.set_toast('Refreshed.', 'ok')
        elif ch in (ord('r'), ord('R')):
            if state.status_resp.get('recording'):
                resp = send_uds_command(
                    state.current_sock, {'cmd': 'record_stop'}, timeout_s=state.timeout_s)
                if resp.get('ok'):
                    state.set_toast('Recording stopped.', 'ok')
                else:
                    state.set_toast(f'record_stop failed: {resp.get("error")}', 'err')
            else:
                def_out = default_output_path('record', role=state.role)
                out_path = _prompt_curses_input(stdscr, 'Record path', def_out)
                resp = send_uds_command(
                    state.current_sock,
                    {'cmd': 'record_start', 'out': out_path, 'max_mb': 0.0, 'max_files': 5},
                    timeout_s=state.timeout_s)
                if resp.get('ok'):
                    state.set_toast(f'Recording -> {out_path}', 'ok')
                else:
                    state.set_toast(f'record_start failed: {resp.get("error")}', 'err')
            state.poll()
        elif ch in (ord('b'), ord('B')):
            detail = _prompt_curses_input(stdscr, 'Blackbox detail', 'tui_manual')
            resp = send_uds_command(
                state.current_sock, {'cmd': 'blackbox_trigger', 'detail': detail},
                timeout_s=state.timeout_s)
            if resp.get('ok'):
                state.set_toast(f'Blackbox triggered ({detail}).', 'ok')
            else:
                state.set_toast(f'blackbox_trigger failed: {resp.get("error")}', 'err')
            state.poll()
        elif ch in (ord('m'), ord('M'), ord('a'), ord('A')):
            do_align = ch in (ord('a'), ord('A'))
            def_out = default_output_path('map', role=state.role)
            prompt = 'Save aligned map base' if do_align else 'Save map base'
            out_path = _prompt_curses_input(stdscr, prompt, def_out)
            req = {'cmd': 'save_map', 'out': out_path}
            if do_align:
                req['auto_align'] = True
            resp = send_uds_command(
                state.current_sock, req, timeout_s=max(state.timeout_s, 30.0))
            tag = 'aligned map' if do_align else 'map'
            if resp.get('ok'):
                state.set_toast(f'Saved {tag} -> {out_path}.pgm/.yaml', 'ok')
            else:
                state.set_toast(f'save_map failed: {resp.get("error")}', 'err')
            state.poll()
        elif ch in (ord('s'), ord('S')):
            def_out = default_output_path('session', role=state.role)
            out_path = _prompt_curses_input(stdscr, 'Save session', def_out)
            resp = send_uds_command(
                state.current_sock, {'cmd': 'save_session', 'out': out_path},
                timeout_s=max(state.timeout_s, 30.0))
            if resp.get('ok'):
                state.set_toast(f'Saved session -> {out_path}', 'ok')
            else:
                state.set_toast(f'save_session failed: {resp.get("error")}', 'err')
            state.poll()
        elif ch in (ord('g'), ord('G')):
            resp = send_uds_command(
                state.current_sock, {'cmd': 'relocalize'}, timeout_s=state.timeout_s)
            if resp.get('ok'):
                state.set_toast('Relocalization requested.', 'ok')
            else:
                state.set_toast(f'relocalize failed: {resp.get("error")}', 'err')
            state.poll()
        elif ch in (ord('p'), ord('P')):
            raw = _prompt_curses_input(stdscr, 'Set params (key=val ...)', '')
            if raw:
                try:
                    payload = parse_kv_params(raw.split())
                    payload['cmd'] = 'set_param'
                    resp = send_uds_command(
                        state.current_sock, payload, timeout_s=state.timeout_s)
                    if resp.get('ok'):
                        state.set_toast(f'Updated params: {raw}', 'ok')
                    else:
                        state.set_toast(f'set_param failed: {resp.get("error")}', 'err')
                except ValueError as exc:
                    state.set_toast(f'Invalid params: {exc}', 'err')
                state.poll()


def run_plain_menu(sock_path, timeout_s=5.0, input_fn=input, output_fn=print):
    """Run an interactive numbered text menu fallback when curses or TTY is unavailable."""
    discovered = discover_sockets()
    sockets = discovered if discovered else [(infer_role_from_path(sock_path), sock_path)]
    paths = [p for _, p in sockets]
    if sock_path not in paths:
        sockets.insert(0, (infer_role_from_path(sock_path), sock_path))
    idx = [p for _, p in sockets].index(sock_path)

    while True:
        cur_sock = sockets[idx][1]
        status_resp = send_uds_command(cur_sock, {'cmd': 'status'}, timeout_s=timeout_s)
        role = infer_role_from_status(status_resp, cur_sock)

        output_fn(f'\n=== scan_slam Control [{role.upper()}] ({cur_sock}) ===')
        for line in format_overview_lines(status_resp, role):
            output_fn('  ' + line)
        output_fn(
            'Actions: [1]Status  [2]Faults  [3]Sys-Procs  [4]Rec Start/Stop  '
            '[5]Blackbox  [6]Save Map  [7]Save Session  [8]Relocalize  '
            '[9]Set Param  [0]Switch Node  [q]Quit'
        )
        try:
            choice = input_fn('Select> ').strip().lower()
        except EOFError:
            return 0

        if choice in ('q', 'quit', 'exit'):
            return 0
        if choice == '1':
            continue
        if choice == '2':
            resp = send_uds_command(cur_sock, {'cmd': 'faults'}, timeout_s=timeout_s)
            for _, text in format_fault_lines(resp):
                output_fn('  ' + text)
        elif choice == '3':
            resp = send_uds_command(
                cur_sock, {'cmd': 'sys_procs', 'refresh': True}, timeout_s=timeout_s)
            for line in format_sys_procs_lines(resp):
                output_fn('  ' + line)
        elif choice == '4':
            if status_resp.get('recording'):
                resp = send_uds_command(cur_sock, {'cmd': 'record_stop'}, timeout_s=timeout_s)
                output_fn(json.dumps(resp, ensure_ascii=False))
            else:
                def_out = default_output_path('record', role=role)
                out_path = input_fn(f'Record path [{def_out}]: ').strip() or def_out
                resp = send_uds_command(
                    cur_sock,
                    {'cmd': 'record_start', 'out': out_path, 'max_mb': 0.0, 'max_files': 5},
                    timeout_s=timeout_s)
                output_fn(json.dumps(resp, ensure_ascii=False))
        elif choice == '5':
            detail = input_fn('Detail [menu_manual]: ').strip() or 'menu_manual'
            resp = send_uds_command(
                cur_sock, {'cmd': 'blackbox_trigger', 'detail': detail}, timeout_s=timeout_s)
            output_fn(json.dumps(resp, ensure_ascii=False))
        elif choice == '6':
            def_out = default_output_path('map', role=role)
            out_path = input_fn(f'Save map base [{def_out}]: ').strip() or def_out
            align_ans = input_fn('Auto-align walls? [y/N]: ').strip().lower()
            req = {'cmd': 'save_map', 'out': out_path}
            if align_ans in ('y', 'yes'):
                req['auto_align'] = True
            resp = send_uds_command(cur_sock, req, timeout_s=max(timeout_s, 30.0))
            output_fn(json.dumps(resp, ensure_ascii=False))
        elif choice == '7':
            def_out = default_output_path('session', role=role)
            out_path = input_fn(f'Save session [{def_out}]: ').strip() or def_out
            resp = send_uds_command(
                cur_sock, {'cmd': 'save_session', 'out': out_path}, timeout_s=max(timeout_s, 30.0))
            output_fn(json.dumps(resp, ensure_ascii=False))
        elif choice == '8':
            resp = send_uds_command(cur_sock, {'cmd': 'relocalize'}, timeout_s=timeout_s)
            output_fn(json.dumps(resp, ensure_ascii=False))
        elif choice == '9':
            raw = input_fn('Params (key=val ...): ').strip()
            if raw:
                try:
                    payload = parse_kv_params(raw.split())
                    payload['cmd'] = 'set_param'
                    resp = send_uds_command(cur_sock, payload, timeout_s=timeout_s)
                    output_fn(json.dumps(resp, ensure_ascii=False))
                except ValueError as exc:
                    output_fn(f'Error: {exc}')
        elif choice == '0':
            idx = (idx + 1) % len(sockets)
        else:
            output_fn(f'Unknown selection: {choice}')


def run_tui(sock_path, timeout_s=5.0, refresh_s=1.0, force_plain=False):
    """Launch curses TUI or fall back to plain numbered menu if unavailable."""
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    if force_plain or curses is None or not is_tty:
        return run_plain_menu(sock_path, timeout_s=timeout_s)

    discovered = discover_sockets()
    sockets = discovered if discovered else [(infer_role_from_path(sock_path), sock_path)]
    paths = [p for _, p in sockets]
    if sock_path not in paths:
        sockets.insert(0, (infer_role_from_path(sock_path), sock_path))
    active_idx = [p for _, p in sockets].index(sock_path)

    state = _TuiState(sockets, active_idx, timeout_s=timeout_s, refresh_s=max(0.2, refresh_s))
    try:
        curses.wrapper(_curses_main, state)
        return 0
    except curses.error:
        return run_plain_menu(sock_path, timeout_s=timeout_s)


def _run_cmd_capture(cmd, timeout_s=4.0):
    """Run a local diagnostic command best-effort and return combined text output."""
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, f'[unavailable: {exc}]\n'


def _tar_add_text(tar, arcname, text):
    """Write a UTF-8 string entry directly into an open tarfile."""
    data = text.encode('utf-8', errors='replace')
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def create_support_bundle(
    out_path='',
    sock_path=None,
    timeout_s=2.0,
    blackbox_dir='/tmp/scan_localizer_blackbox',
    max_blackbox=3,
    journal_lines=300,
    include_dmesg=True,
):
    """Collect live IPC snapshots, OS fence configs, logs, and blackboxes into a .tar.gz."""
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    host = platform.node() or 'robot'
    if not out_path:
        out_path = f'/tmp/scan_slam_support_{host}_{stamp}.tar.gz'
    out_abs = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    root_prefix = f'scan_slam_support_{stamp}'
    collected = []
    warnings = []

    with tarfile.open(out_abs, 'w:gz') as tar:
        def add_text(rel_path, content):
            _tar_add_text(tar, f'{root_prefix}/{rel_path}', content)
            collected.append(rel_path)

        # 1. Live IPC snapshots (best-effort)
        if sock_path and os.path.exists(sock_path):
            ipc_queries = [
                ('ipc/status.json', {'cmd': 'status'}),
                ('ipc/faults.json', {'cmd': 'faults'}),
                ('ipc/sys_procs.json', {'cmd': 'sys_procs', 'refresh': True}),
            ]
            for rel, req in ipc_queries:
                resp = send_uds_command(sock_path, req, timeout_s=timeout_s)
                add_text(rel, json.dumps(resp, indent=2, ensure_ascii=False) + '\n')
        else:
            warnings.append(f'UDS socket not found: {sock_path}')

        # 2. OS fence configs and CPU topology files
        sys_files = [
            ('system/rt_tuning_default.conf', '/etc/default/robot-rt-tuning'),
            ('system/systemd_cpu_affinity.conf',
             '/etc/systemd/system.conf.d/10-robot-cpu-affinity.conf'),
            ('system/localizer_dropin.conf',
             '/etc/systemd/system/scan-localizer.service.d/10-robot-rt-tuning.conf'),
            ('system/cpu_online.txt', '/sys/devices/system/cpu/online'),
            ('system/cpu_isolated.txt', '/sys/devices/system/cpu/isolated'),
        ]
        for rel, src in sys_files:
            if os.path.isfile(src):
                try:
                    with open(src, 'r', encoding='utf-8', errors='replace') as fh:
                        add_text(rel, fh.read())
                except OSError as exc:
                    warnings.append(f'Failed to read {src}: {exc}')

        # 3. robot-rt-check & binary version fingerprints
        if shutil.which('robot-rt-check'):
            rc, out = _run_cmd_capture(['robot-rt-check'], timeout_s=4.0)
            add_text('system/robot_rt_check.txt', f'exit_code={rc}\n{out}')
        else:
            warnings.append('robot-rt-check not installed in PATH')

        ver_lines = []
        for bname in (
            'scan_localizer_node', 'scan_mapper_node',
            'scan_localizer_dataset_eval', 'scan_mapper_dataset_eval',
            'scan_ssmap_tool',
        ):
            bpath = shutil.which(bname)
            if bpath:
                rc, out = _run_cmd_capture([bpath, '--version'], timeout_s=2.0)
                ver_lines.append(f'=== {bname} ({bpath}, rc={rc}) ===\n{out.strip()}\n')
        if ver_lines:
            add_text('version/binaries_version.txt', '\n'.join(ver_lines))

        # 4. Recent systemd journal & dmesg tail
        if journal_lines > 0 and shutil.which('journalctl'):
            rc, out = _run_cmd_capture(
                ['journalctl', '-u', 'scan-localizer.service',
                 '-n', str(journal_lines), '--no-pager'],
                timeout_s=5.0,
            )
            add_text('logs/journal_scan_localizer.txt', f'exit_code={rc}\n{out}')

        if include_dmesg and shutil.which('dmesg'):
            rc, out = _run_cmd_capture(['dmesg', '--time-format=iso'], timeout_s=4.0)
            tail = '\n'.join(out.splitlines()[-200:]) + '\n'
            add_text('logs/dmesg_tail.txt', f'exit_code={rc}\n{tail}')

        # 5. Latest blackbox bundles (.slocbb)
        if blackbox_dir and max_blackbox > 0 and os.path.isdir(blackbox_dir):
            bb_files = sorted(
                glob.glob(os.path.join(blackbox_dir, '*.slocbb')),
                key=lambda fp: os.path.getmtime(fp),
                reverse=True,
            )[:max_blackbox]
            for fp in bb_files:
                rel = f'blackbox/{os.path.basename(fp)}'
                try:
                    tar.add(fp, arcname=f'{root_prefix}/{rel}')
                    collected.append(rel)
                except OSError as exc:
                    warnings.append(f'Failed to add {fp}: {exc}')

        manifest = {
            'ok': True,
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'host': host,
            'platform': platform.platform(),
            'socket': sock_path or '',
            'collected_count': len(collected),
            'collected': collected,
            'warnings': warnings,
        }
        _tar_add_text(
            tar,
            f'{root_prefix}/manifest.json',
            json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
        )

    return {
        'ok': True,
        'bundle_path': out_abs,
        'size_bytes': os.path.getsize(out_abs),
        'collected_count': len(collected) + 1,
        'warnings': warnings,
    }


def build_parser():
    """Build scan_slam_ctl CLI argument parser."""
    p = argparse.ArgumentParser(
        description=(
            'Sidecar UDS JSON-Line control CLI & TUI for scan_slam '
            '(run with no subcommand to open interactive TUI)'
        ))
    p.add_argument(
        '--sock', default=None,
        help='Unix domain socket path (auto-detected if omitted)')
    p.add_argument(
        '-t', '--target', choices=('auto', 'mapper', 'localizer'), default='auto',
        help='Target node role for socket auto-detection (default: auto)')
    p.add_argument(
        '-m', '--mapper', action='store_const', const='mapper', dest='target',
        help='Shortcut for --target mapper')
    p.add_argument(
        '-l', '--localizer', action='store_const', const='localizer', dest='target',
        help='Shortcut for --target localizer')
    p.add_argument('--timeout', type=float, default=5.0, help='Socket timeout in seconds')
    p.add_argument(
        '--refresh', type=float, default=1.0,
        help='TUI / watch refresh interval in seconds (default: 1.0)')
    p.add_argument(
        '--plain', action='store_true',
        help='Use plain numbered text menu instead of curses TUI')
    p.add_argument(
        '-P', '--pretty', action='store_true',
        help='Format one-shot CLI output as human-readable panels instead of raw JSON')
    p.add_argument(
        '-w', '--watch', action='store_true',
        help='Continuously poll status/faults/sys-procs at --refresh interval')

    sub = p.add_subparsers(dest='action')

    sub.add_parser('tui', help='Launch interactive TUI dashboard (default when no action given)')
    mapping = sub.add_parser('mapping', help='Control cyber_sdp mapping and checkpoints')
    actions = mapping.add_subparsers(dest='operation', required=True)
    actions.add_parser('status', help='Show mode, current pose and last saved directory')
    actions.add_parser('start', help='Start or resume mapping from the frozen session')
    load = actions.add_parser('load', help='Load a saved map for localization after stop')
    load.add_argument('directory', help='Existing archive directory')
    load.add_argument('--pose', type=float, nargs=3, metavar=('X', 'Y', 'YAW'),
                      help='Current map pose in meters/radians, defaults to pose.json')
    actions.add_parser('reset', help='Discard the in-memory map and start a new one')
    for name, help_text in (
        ('save', 'Checkpoint without stopping mapping'),
        ('stop', 'Save map, session and pose before switching to localization'),
    ):
        action = actions.add_parser(name, help=help_text)
        action.add_argument('directory', nargs='?', help='New absolute output directory')

    sub.add_parser('nodes', help='List discovered scan_slam UDS sockets and live status')
    sub.add_parser('status', help='Query live diagnostics JSON')

    sp_set = sub.add_parser('set-param', help='Hot-update runtime parameters from JSON object')
    sp_set.add_argument('params_json', help='JSON object, e.g. \'{"scan_stack_frames":5}\'')

    sp_set_kv = sub.add_parser(
        'set', help='Hot-update runtime parameters using key=value shorthand')
    sp_set_kv.add_argument(
        'pairs', nargs='+', help='One or more key=value pairs, e.g. fine_mode=true min_score=0.6')

    sp_ep = sub.add_parser('export-patch', help='Export ROI high-res patch map from mapper')
    sp_ep.add_argument('--roi', required=True, help='min_x,max_x,min_y,max_y')
    sp_ep.add_argument('--res', type=float, default=0.02, help='Patch resolution in meters')
    sp_ep.add_argument('--margin', type=float, default=1.0, help='ROI margin in meters')
    sp_ep.add_argument(
        '--out', default=None,
        help='Output base path (default: /tmp/scan_slam_patch_<timestamp>)')

    sp_rp = sub.add_parser('register-patch', help='Hot-register local fine patch for a zone')
    sp_rp.add_argument('--zone', required=True, help='SemanticZone id or name')
    sp_rp.add_argument('--yaml', required=True, help='Patch map .yaml path')
    sp_rp.add_argument('--sigma', type=float, default=0.08, help='Likelihood field sigma (m)')

    sub.add_parser('clear-patches', help='Clear all registered local zone patches')
    sub.add_parser('relocalize', help='Trigger global relocalization')

    sp_sm = sub.add_parser('save-map', help='Finalize and save global map (.pgm + .yaml)')
    sp_sm.add_argument(
        '--out', default=None,
        help='Output base path (default: /tmp/scan_slam_map_<timestamp>)')
    sp_sm.add_argument(
        '--align', action='store_true',
        help='Auto-align dominant wall axes (Manhattan) before exporting map')

    sp_ss = sub.add_parser('save-session', help='Save binary .ssmap session')
    sp_ss.add_argument(
        '--out', default=None,
        help='Output .ssmap file path (default: /tmp/scan_slam_session_<timestamp>.ssmap)')

    sp_rs = sub.add_parser('record-start', help='Start async zero-ROS SLOCRAW1 raw+algo recording')
    sp_rs.add_argument(
        '--out', default=None,
        help='Output SLOCRAW1 file path (default: /tmp/scan_slam_<role>_<timestamp>.slocraw)')
    sp_rs.add_argument(
        '--max-mb', type=float, default=0.0, help='Max file size in MB before rotate')
    sp_rs.add_argument(
        '--max-files', type=int, default=5, help='Max rotated recording files to keep')

    sub.add_parser('record-stop', help='Stop active SLOCRAW1 recording')
    sub.add_parser('faults', help='Query recent localization/mapping fault events JSON')
    sp_sp = sub.add_parser(
        'sys-procs', help='Query system health & Top-N external CPU/memory processes JSON')
    sp_sp.add_argument(
        '--refresh', action='store_true',
        help='Trigger an immediate on-demand /proc scan before returning')

    sp_bb = sub.add_parser('blackbox-trigger', help='Manually trigger a blackbox snapshot')
    sp_bb.add_argument('--detail', default='', help='Optional reason detail text')

    sp_raw = sub.add_parser('raw', help='Send raw JSON object directly to UDS')
    sp_raw.add_argument('raw_json', help='Raw JSON request object')

    sp_sb = sub.add_parser(
        'support-bundle',
        help='Package live IPC status, OS fence check, logs, and blackboxes into a .tar.gz')
    sp_sb.add_argument('--out', default='', help='Output .tar.gz path (default: /tmp/...)')
    sp_sb.add_argument(
        '--blackbox-dir', default='/tmp/scan_localizer_blackbox',
        help='Directory containing .slocbb blackbox snapshots')
    sp_sb.add_argument(
        '--max-blackbox', type=int, default=3,
        help='Maximum number of recent .slocbb files to include (default: 3)')
    sp_sb.add_argument(
        '--journal-lines', type=int, default=300,
        help='Number of recent journalctl lines to include (default: 300)')
    sp_sb.add_argument(
        '--no-dmesg', action='store_true',
        help='Skip capturing dmesg tail')
    return p


def main(argv=None):
    """CLI entry point: launch TUI when no subcommand is given, else execute one-shot command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.action == 'mapping':
        directory = os.environ.get('CYBER_SDP_SLAM_CONTROL_DIR', '/opt/scan-slam/control')
        path = args.sock or os.path.join(directory, 'mapping.sock')
        payload = {'cmd': args.operation}
        if getattr(args, 'directory', None) is not None:
            if not os.path.isabs(args.directory):
                parser.error('mapping requires an absolute directory')
            if args.operation == 'load':
                payload['directory'] = os.path.normpath(args.directory)
                if args.pose is not None:
                    if not all(math.isfinite(v) for v in args.pose):
                        parser.error('pose must contain finite values')
                    payload['pose'] = dict(zip(('x', 'y', 'yaw'), args.pose))
            else:
                payload['out'] = os.path.normpath(args.directory)
        timeout = max(60.0, args.timeout) if args.operation != 'status' else args.timeout
        resp = send_uds_command(path, payload, timeout_s=timeout)
        print(json.dumps(resp, indent=2, ensure_ascii=False))
        return 0 if resp.get('ok') else 1

    if args.action == 'nodes':
        sockets = discover_sockets()
        rows = format_nodes_table(sockets, timeout_s=min(args.timeout, 1.5))
        if args.pretty:
            if not rows:
                print('No active scan_slam UDS sockets found.')
            else:
                for row in rows:
                    st = 'ONLINE' if row['online'] else 'OFFLINE'
                    rec = ' REC' if row['recording'] else ''
                    print(
                        f'[{row["role"].upper():<9}] {st:<7}{rec}  '
                        f'faults={row["faults"]:<4}  {row["socket"]}'
                    )
        else:
            print(json.dumps({'ok': True, 'nodes': rows}, indent=2, ensure_ascii=False))
        return 0

    sock_path = resolve_socket(args.sock, target=args.target)

    if args.action == 'support-bundle':
        res = create_support_bundle(
            out_path=args.out,
            sock_path=sock_path,
            timeout_s=args.timeout,
            blackbox_dir=args.blackbox_dir,
            max_blackbox=max(0, args.max_blackbox),
            journal_lines=max(0, args.journal_lines),
            include_dmesg=not args.no_dmesg,
        )
        if args.pretty:
            print(
                f"Support bundle created: {res['bundle_path']} "
                f"({res['size_bytes']} bytes, {res['collected_count']} files)"
            )
            for w in res['warnings']:
                print(f'  [WARN] {w}')
        else:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.action is None or args.action == 'tui':
        return run_tui(
            sock_path,
            timeout_s=args.timeout,
            refresh_s=args.refresh,
            force_plain=args.plain,
        )

    role = infer_role_from_path(sock_path)
    try:
        payload = build_command_payload(args, role=role)
    except (ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}, indent=2, ensure_ascii=False))
        return 2

    def _run_once():
        """Execute one UDS request and print formatted output."""
        resp = send_uds_command(sock_path, payload, timeout_s=args.timeout)
        if 'out' in payload and isinstance(resp, dict) and 'out' not in resp and resp.get('ok'):
            resp['out'] = payload['out']
        live_role = infer_role_from_status(resp, sock_path) if args.action == 'status' else role
        if args.pretty or args.watch:
            print(format_pretty_response(
                args.action, resp, role=live_role,
                color=_supports_ansi(), utf8=_supports_utf8()))
        else:
            print(json.dumps(resp, indent=2, ensure_ascii=False))
        return resp

    if args.watch and args.action in ('status', 'faults', 'sys-procs'):
        interval = max(0.2, args.refresh)
        try:
            while True:
                if _supports_ansi():
                    sys.stdout.write('\033[2J\033[H')
                ts = datetime.now().strftime('%H:%M:%S')
                print(f'[{ts}] Watching {args.action} on {sock_path} (every {interval:.1f}s)')
                _run_once()
                sys.stdout.flush()
                time.sleep(interval)
        except KeyboardInterrupt:
            return 0

    resp = _run_once()
    return 0 if resp.get('ok', False) else 1


if __name__ == '__main__':
    sys.exit(main())
