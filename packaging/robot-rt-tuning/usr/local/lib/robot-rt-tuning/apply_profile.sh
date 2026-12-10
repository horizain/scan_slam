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
# Generate systemd CPUAffinity drop-ins based on /etc/default/robot-rt-tuning
# and the board's online CPU topology.

set -euo pipefail

ROOT_DIR="${ROBOT_RT_ROOT:-}"
SYSFS_CPU_ONLINE="${ROBOT_RT_CPU_ONLINE:-/sys/devices/system/cpu/online}"
CONF_FILE="${ROOT_DIR}/etc/default/robot-rt-tuning"

# Defaults
ROBOT_PROFILE="lite"
ROBOT_IRQ_CPUS="0-1"
ROBOT_LOCALIZER_CPUS=""
ROBOT_SYSTEM_CPUS=""
ROBOT_CPUFREQ_GOVERNOR="performance"
ROBOT_DISABLE_APT_TIMERS="1"
ROBOT_LOCALIZER_USER="root"

if [[ -f "${CONF_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${CONF_FILE}"
fi

expand_cpu_list() {
  local spec="$1"
  local item lo hi c
  local -a out=()
  IFS=',' read -r -a parts <<< "${spec}"
  for item in "${parts[@]}"; do
    item="${item//[[:space:]]/}"
    [[ -z "${item}" ]] && continue
    if [[ "${item}" == *-* ]]; then
      lo="${item%-*}"
      hi="${item#*-}"
      for ((c = lo; c <= hi; c++)); do
        out+=("${c}")
      done
    else
      out+=("${item}")
    fi
  done
  printf '%s\n' "${out[@]}" | sort -n -u
}

cpu_in_list() {
  local target="$1"
  shift
  local c
  for c in "$@"; do
    [[ "${c}" == "${target}" ]] && return 0
  done
  return 1
}

if [[ -r "${SYSFS_CPU_ONLINE}" ]]; then
  ONLINE_SPEC="$(tr -d '[:space:]' < "${SYSFS_CPU_ONLINE}")"
else
  NCPU="$(nproc 2>/dev/null || echo 4)"
  ONLINE_SPEC="0-$((NCPU - 1))"
fi

mapfile -t ONLINE_CPUS < <(expand_cpu_list "${ONLINE_SPEC}")
if [[ "${#ONLINE_CPUS[@]}" -lt 2 ]]; then
  echo "[robot-rt-tuning] WARN: fewer than 2 online CPUs (${ONLINE_SPEC}); skipping isolation." >&2
  exit 0
fi

# Resolve localization cores
if [[ -n "${ROBOT_LOCALIZER_CPUS}" ]]; then
  mapfile -t LOC_CPUS < <(expand_cpu_list "${ROBOT_LOCALIZER_CPUS}")
else
  case "${ROBOT_PROFILE}" in
    pro)
      if cpu_in_list 2 "${ONLINE_CPUS[@]}" && cpu_in_list 4 "${ONLINE_CPUS[@]}"; then
        LOC_CPUS=(2 4)
      elif cpu_in_list 2 "${ONLINE_CPUS[@]}" && cpu_in_list 3 "${ONLINE_CPUS[@]}"; then
        echo "[robot-rt-tuning] WARN: profile=pro requested CPU 4, not online in (${ONLINE_SPEC});" \
          "falling back to [2, 3]." >&2
        LOC_CPUS=(2 3)
      else
        LOC_CPUS=("${ONLINE_CPUS[$((${#ONLINE_CPUS[@]} - 1))]}")
      fi
      ;;
    lite|*)
      if cpu_in_list 2 "${ONLINE_CPUS[@]}" && cpu_in_list 3 "${ONLINE_CPUS[@]}"; then
        LOC_CPUS=(2 3)
      else
        LOC_CPUS=("${ONLINE_CPUS[$((${#ONLINE_CPUS[@]} - 1))]}")
      fi
      ;;
  esac
fi

# Filter LOC_CPUS to online CPUs only
VALID_LOC_CPUS=()
for c in "${LOC_CPUS[@]}"; do
  if cpu_in_list "${c}" "${ONLINE_CPUS[@]}"; then
    VALID_LOC_CPUS+=("${c}")
  else
    echo "[robot-rt-tuning] WARN: configured localizer CPU ${c} not online; ignoring." >&2
  fi
done
if [[ "${#VALID_LOC_CPUS[@]}" -eq 0 ]]; then
  VALID_LOC_CPUS=("${ONLINE_CPUS[$((${#ONLINE_CPUS[@]} - 1))]}")
fi

# Compute system (non-localizer) CPUs = ONLINE_CPUS \ VALID_LOC_CPUS
if [[ -n "${ROBOT_SYSTEM_CPUS}" ]]; then
  mapfile -t SYS_CPUS < <(expand_cpu_list "${ROBOT_SYSTEM_CPUS}")
else
  SYS_CPUS=()
  for c in "${ONLINE_CPUS[@]}"; do
    if ! cpu_in_list "${c}" "${VALID_LOC_CPUS[@]}"; then
      SYS_CPUS+=("${c}")
    fi
  done
  if [[ "${#SYS_CPUS[@]}" -eq 0 ]]; then
    SYS_CPUS=(0)
  fi
fi

LOC_SPACE="${VALID_LOC_CPUS[*]}"
LOC_COMMA="$(IFS=','; echo "${VALID_LOC_CPUS[*]}")"
SYS_SPACE="${SYS_CPUS[*]}"
SYS_COMMA="$(IFS=','; echo "${SYS_CPUS[*]}")"

SYS_CONF_DIR="${ROOT_DIR}/etc/systemd/system.conf.d"
SVC_DROPIN_DIR="${ROOT_DIR}/etc/systemd/system/scan-localizer.service.d"
mkdir -p "${SYS_CONF_DIR}" "${SVC_DROPIN_DIR}"

cat > "${SYS_CONF_DIR}/10-robot-cpu-affinity.conf" << EOF
# Managed by robot-rt-tuning (profile=${ROBOT_PROFILE}, online=${ONLINE_SPEC})
# Keep PID 1 and non-realtime services off the reserved localization cores (${LOC_COMMA}).
[Manager]
CPUAffinity=${SYS_SPACE}
EOF

cat > "${SVC_DROPIN_DIR}/10-robot-rt-tuning.conf" << EOF
# Managed by robot-rt-tuning (profile=${ROBOT_PROFILE}, online=${ONLINE_SPEC})
[Service]
CPUAffinity=${LOC_SPACE}
Environment=ROBOT_PROFILE=${ROBOT_PROFILE}
Environment=ROBOT_LOCALIZER_CPUS=${LOC_COMMA}
EOF

echo "[robot-rt-tuning] Applied profile=${ROBOT_PROFILE} (online=${ONLINE_SPEC}):" \
  "localizer=[${LOC_COMMA}] system=[${SYS_COMMA}] irq=[${ROBOT_IRQ_CPUS}]"
