#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${DATASET_ROOT:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
ALLOW_DOWNLOADS="${ALLOW_DATA_DOWNLOADS:-0}"

echo "WHIPPET dataset inspection"
echo "dataset root: ${DATASET_ROOT}"

if [[ ! -d "${DATASET_ROOT}" ]]; then
  echo "shared dataset root not mounted"
  exit 1
fi

echo
echo "known local candidates:"
find "${DATASET_ROOT}" -maxdepth 2 \
  \( -iname '*visdrone*' -o -iname '*uavdt*' -o -iname '*dronevehicle*' -o -iname '*seadronessee*' -o -iname '*mega*uav*' \) \
  | sort || true

if [[ "${ALLOW_DOWNLOADS}" != "1" ]]; then
  echo
  echo "download gate closed; refusing network downloads"
  echo "set ALLOW_DATA_DOWNLOADS=1 only after dataset approval"
  exit 0
fi

echo
echo "download gate open, but automated dataset downloads are not implemented yet"
echo "add approved URLs and checksums before enabling this path"
