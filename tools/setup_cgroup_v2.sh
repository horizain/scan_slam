#!/usr/bin/env bash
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
#
# One-command cgroup v2 delegation setup for scan_slam's built-in ResourceGovernor
# on RK3399 / RK3588 / Ubuntu 24.04 robots.
#
# Usage:
#   ./tools/setup_cgroup_v2.sh --check               # Read-only status check
#   sudo ./tools/setup_cgroup_v2.sh --user <robot>   # Delegate /sys/fs/cgroup/robot_governor
#   sudo ./tools/setup_cgroup_v2.sh --service scan-slam.service  # Add systemd Delegate= drop-in

set -euo pipefail

CGROUP_ROOT="/sys/fs/cgroup/robot_governor"
TARGET_USER="${SUDO_USER:-$USER}"
SERVICE_NAME=""
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --user)
      TARGET_USER="$2"
      shift 2
      ;;
    --cgroup-root)
      CGROUP_ROOT="$2"
      shift 2
      ;;
    --service)
      SERVICE_NAME="$2"
      shift 2
      ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

echo "[cgroup-v2] Checking unified hierarchy at /sys/fs/cgroup..."
if [[ ! -f /sys/fs/cgroup/cgroup.controllers ]]; then
  echo "[WARN] cgroup v2 unified hierarchy not detected; ResourceGovernor will use sched_setaffinity + nice fallback."
  exit 0
fi

CONTROLLERS=$(cat /sys/fs/cgroup/cgroup.controllers)
echo "[cgroup-v2] Available controllers: ${CONTROLLERS}"

if [[ ${CHECK_ONLY} -eq 1 ]]; then
  if [[ -d "${CGROUP_ROOT}" && -w "${CGROUP_ROOT}" ]]; then
    echo "[OK] ${CGROUP_ROOT} exists and is writable by $(id -un)."
  else
    echo "[INFO] ${CGROUP_ROOT} not yet writable by $(id -un); run with sudo to enable cpu.max hard throttling."
  fi
  exit 0
fi

if [[ $(id -u) -ne 0 ]]; then
  echo "[ERROR] Please run with sudo to configure cgroup v2 ownership or systemd delegation." >&2
  exit 1
fi

# Enable cpu and cpuset subtree controllers at root (best-effort)
for ctrl in cpu cpuset; do
  if echo "${CONTROLLERS}" | grep -qw "${ctrl}"; then
    echo "+${ctrl}" > /sys/fs/cgroup/cgroup.subtree_control 2>/dev/null || true
  fi
done

mkdir -p "${CGROUP_ROOT}"
for ctrl in cpu cpuset; do
  echo "+${ctrl}" > "${CGROUP_ROOT}/cgroup.subtree_control" 2>/dev/null || true
done

chown -R "${TARGET_USER}:${TARGET_USER}" "${CGROUP_ROOT}"
chmod 0775 "${CGROUP_ROOT}"
echo "[OK] Delegated ${CGROUP_ROOT} to user '${TARGET_USER}'."

if [[ -n "${SERVICE_NAME}" ]]; then
  DROPIN_DIR="/etc/systemd/system/${SERVICE_NAME}.d"
  mkdir -p "${DROPIN_DIR}"
  cat <<'EOF' > "${DROPIN_DIR}/10-scan-slam-governor.conf"
[Service]
Delegate=cpu cpuset
EOF
  systemctl daemon-reload 2>/dev/null || true
  echo "[OK] Installed systemd Delegate=cpu cpuset drop-in for ${SERVICE_NAME}."
fi
