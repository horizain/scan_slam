#!/usr/bin/env sh
set -eu

ARCH="$(dpkg --print-architecture)"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_VERSION="$(tr -d '[:space:]' < "${ROOT_DIR}/VERSION")"
VERSION="${1:-${DEFAULT_VERSION}}"
# Keep the SemVer artifact name, but sort Debian prereleases before the final release.
case "${VERSION%%+*}" in
  *-*) DEB_VERSION="${VERSION%%-*}~${VERSION#*-}" ;;
  *) DEB_VERSION="${VERSION}" ;;
esac
if [ "${2:-}" = "--print-deb-version" ]; then
  printf '%s\n' "${DEB_VERSION}"
  exit 0
fi
BUILD_DIR="${ROOT_DIR}/_build_deb"
STAGE_DIR="${BUILD_DIR}/pkg_root"
OUT_DEB="${ROOT_DIR}/scan-slam-core_${VERSION}_${ARCH}.deb"

rm -rf "${BUILD_DIR}"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}/cmake" \
  -DSLOC_BUILD_ROS=OFF -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release \
  -DSLOC_REQUIRE_CLEAN_GIT="${SLOC_REQUIRE_CLEAN_GIT:-OFF}" \
  -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build "${BUILD_DIR}/cmake" -j"$(nproc)"
ctest --test-dir "${BUILD_DIR}/cmake" --output-on-failure
DESTDIR="${STAGE_DIR}" cmake --install "${BUILD_DIR}/cmake"

install -Dm755 "${BUILD_DIR}/cmake/scan_slam_benchmark" \
  "${STAGE_DIR}/usr/local/bin/scan_slam_benchmark"
install -Dm644 "${ROOT_DIR}/config/localizer.yaml" \
  "${STAGE_DIR}/etc/scan_slam/localizer.yaml"
install -Dm644 "${ROOT_DIR}/config/localizer_prod.yaml" \
  "${STAGE_DIR}/etc/scan_slam/localizer_prod.yaml"

mkdir -p "${STAGE_DIR}/DEBIAN"
cat << CTRL > "${STAGE_DIR}/DEBIAN/control"
Package: scan-slam-core
Version: ${DEB_VERSION}
Section: libs
Priority: optional
Architecture: ${ARCH}
Maintainer: ruijianding <dingruijian2021@163.com>
Description: Production 2D LiDAR known-map localizer (ROS-free C++20 core + tools)
 Includes libscan_slam_core.a, CMake find_package config, headers, benchmark and offline tools.
CTRL

dpkg-deb --build "${STAGE_DIR}" "${OUT_DEB}"
rm -rf "${BUILD_DIR}"
echo "Built package: ${OUT_DEB}"
