#!/bin/bash
# Resume the Playing for Data download. Safe to rerun: wget -c continues
# partial files and a running download is left alone.
set -euo pipefail
cd /ceph/sagnihot/datasets/gta5/zips
if pgrep -af "download.visinf.tu-darmstadt.de/data/from_games" >/dev/null; then
    echo "GTA download already running"
    exit 0
fi
BASE="https://download.visinf.tu-darmstadt.de/data/from_games/data"
for index in 01 02 03 04 05 06 07 08 09 10; do
    wget -c -O "${index}_images.zip" "${BASE}/${index}_images.zip"
    wget -c -O "${index}_labels.zip" "${BASE}/${index}_labels.zip"
done
echo ALL_GTA_ZIPS_DONE
