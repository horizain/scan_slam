#!/usr/bin/env sh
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

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_VERSION="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION="${1:-${DEFAULT_VERSION}}"
SRC_DIR="${ROOT_DIR}/packaging/robot-rt-tuning"
STAGE_DIR="${ROOT_DIR}/_build_rt_tuning_deb/pkg_root"
OUT_DEB="${ROOT_DIR}/robot-rt-tuning_${VERSION}_all.deb"

rm -rf "${ROOT_DIR}/_build_rt_tuning_deb"
mkdir -p "${STAGE_DIR}"

cp -a "${SRC_DIR}/DEBIAN" "${STAGE_DIR}/"
cp -a "${SRC_DIR}/etc" "${STAGE_DIR}/"
cp -a "${SRC_DIR}/lib" "${STAGE_DIR}/"
cp -a "${SRC_DIR}/usr" "${STAGE_DIR}/"

cat << CTRL > "${STAGE_DIR}/DEBIAN/control"
Package: robot-rt-tuning
Version: ${VERSION}
Section: admin
Priority: optional
Architecture: all
Maintainer: horizain <dingruijian2021@163.com>
Depends: bash, systemd
Description: OS-level real-time CPU/IRQ/cpufreq isolation fences for scan_slam
 Configures topology-aware systemd CPUAffinity isolation (keeping PID 1 and
 non-realtime services off reserved localization cores), pins hardware IRQs and
 network RPS queues to housekeeping cores, locks CPU scaling governor to
 performance, prepares cgroup v2 delegation, and provides scan-localizer.service.
CTRL

chmod 0755 "${STAGE_DIR}/DEBIAN" \
  "${STAGE_DIR}/DEBIAN/postinst" \
  "${STAGE_DIR}/DEBIAN/prerm" \
  "${STAGE_DIR}/usr/local/lib/robot-rt-tuning/apply_profile.sh" \
  "${STAGE_DIR}/usr/local/lib/robot-rt-tuning/apply_runtime.sh" \
  "${STAGE_DIR}/usr/local/bin/robot-rt-check"
chmod 0644 "${STAGE_DIR}/DEBIAN/control" \
  "${STAGE_DIR}/DEBIAN/conffiles" \
  "${STAGE_DIR}/etc/default/robot-rt-tuning" \
  "${STAGE_DIR}/lib/systemd/system/robot-rt-tuning.service" \
  "${STAGE_DIR}/lib/systemd/system/scan-localizer.service"

dpkg-deb --root-owner-group --build "${STAGE_DIR}" "${OUT_DEB}"
rm -rf "${ROOT_DIR}/_build_rt_tuning_deb"
echo "Built package: ${OUT_DEB}"
