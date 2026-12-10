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
# Boot-time OS fence enforcement (invoked by robot-rt-tuning.service before scan-localizer.service):
#   1. Pin movable hardware IRQs (/proc/irq/*/smp_affinity_list) to ROBOT_IRQ_CPUS
#   2. Pin network RX RPS queues (/sys/class/net/*/queues/rx-*/rps_cpus) to ROBOT_IRQ_CPUS
#   3. Lock CPU frequency scaling governor (default: performance)
#   4. Prepare cgroup v2 subtree (/sys/fs/cgroup/robot_governor) for ResourceGovernor

set -euo pipefail

CONF_FILE="/etc/default/robot-rt-tuning"
ROBOT_IRQ_CPUS="0-1"
ROBOT_CPUFREQ_GOVERNOR="performance"
ROBOT_LOCALIZER_USER="root"

if [[ -f "${CONF_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${CONF_FILE}"
fi

# Compute hex bitmask for RPS from CPU list (supports CPU indices 0..63)
cpu_list_to_hex_mask() {
  local spec="$1"
  local mask=0
  local item lo hi c
  IFS=',' read -r -a parts <<< "${spec}"
  for item in "${parts[@]}"; do
    item="${item//[[:space:]]/}"
    [[ -z "${item}" ]] && continue
    if [[ "${item}" == *-* ]]; then
      lo="${item%-*}"
      hi="${item#*-}"
      for ((c = lo; c <= hi; c++)); do
        if ((c >= 0 && c < 64)); then
          mask=$((mask | (1 << c)))
        fi
      done
    else
      if ((item >= 0 && item < 64)); then
        mask=$((mask | (1 << item)))
      fi
    fi
  done
  printf '%x' "${mask}"
}

# 1. Pin hardware IRQs to housekeeping cores (best-effort; per-CPU/timer IRQs may reject writes)
IRQ_PINNED=0
IRQ_SKIPPED=0
if [[ -d /proc/irq ]]; then
  for aff in /proc/irq/[0-9]*/smp_affinity_list; do
    [[ -w "${aff}" ]] || continue
    if echo "${ROBOT_IRQ_CPUS}" > "${aff}" 2>/dev/null; then
      IRQ_PINNED=$((IRQ_PINNED + 1))
    else
      IRQ_SKIPPED=$((IRQ_SKIPPED + 1))
    fi
  done
fi
echo "[robot-rt-tuning] IRQ affinity (${ROBOT_IRQ_CPUS}): pinned=${IRQ_PINNED} skipped=${IRQ_SKIPPED}"

# 2. Pin network RX softirq (RPS) to housekeeping cores
RPS_MASK="$(cpu_list_to_hex_mask "${ROBOT_IRQ_CPUS}")"
RPS_SET=0
for rps in /sys/class/net/*/queues/rx-*/rps_cpus; do
  [[ -w "${rps}" ]] || continue
  if echo "${RPS_MASK}" > "${rps}" 2>/dev/null; then
    RPS_SET=$((RPS_SET + 1))
  fi
done
echo "[robot-rt-tuning] Network RPS mask=0x${RPS_MASK}: updated=${RPS_SET}"

# 3. Lock CPU frequency scaling governor
GOV_SET=0
if [[ -n "${ROBOT_CPUFREQ_GOVERNOR}" ]]; then
  for gov in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
    [[ -w "${gov}" ]] || continue
    if echo "${ROBOT_CPUFREQ_GOVERNOR}" > "${gov}" 2>/dev/null; then
      GOV_SET=$((GOV_SET + 1))
    fi
  done
fi
echo "[robot-rt-tuning] cpufreq governor=${ROBOT_CPUFREQ_GOVERNOR}: updated=${GOV_SET}"

# 4. Prepare cgroup v2 root for scan_slam ResourceGovernor (best-effort)
CGROUP_ROOT="/sys/fs/cgroup/robot_governor"
if [[ -f /sys/fs/cgroup/cgroup.controllers ]]; then
  CONTROLLERS="$(cat /sys/fs/cgroup/cgroup.controllers)"
  for ctrl in cpu cpuset memory; do
    if echo "${CONTROLLERS}" | grep -qw "${ctrl}"; then
      echo "+${ctrl}" > /sys/fs/cgroup/cgroup.subtree_control 2>/dev/null || true
    fi
  done
  mkdir -p "${CGROUP_ROOT}"
  for ctrl in cpu cpuset memory; do
    echo "+${ctrl}" > "${CGROUP_ROOT}/cgroup.subtree_control" 2>/dev/null || true
  done
  if id "${ROBOT_LOCALIZER_USER}" >/dev/null 2>&1; then
    chown -R "${ROBOT_LOCALIZER_USER}:${ROBOT_LOCALIZER_USER}" "${CGROUP_ROOT}" 2>/dev/null || true
    chmod 0775 "${CGROUP_ROOT}" 2>/dev/null || true
  fi
  echo "[robot-rt-tuning] cgroup v2 prepared at ${CGROUP_ROOT} (owner=${ROBOT_LOCALIZER_USER})"
fi
