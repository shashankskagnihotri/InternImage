"""Download resume list for Playing for Data.

The official ``images.zip`` URL 404s. The release is ten image archives and
ten label archives. ``wget -c`` resumes a partial file.
"""

from pathlib import Path

BASE = 'https://download.visinf.tu-darmstadt.de/data/from_games/data'
NAMES = [
    f'{index:02d}_{kind}.zip'
    for index in range(1, 11)
    for kind in ('images', 'labels')
]


def zip_dir() -> Path:
    return Path('/ceph/sagnihot/datasets/gta5/zips')


def expected_paths():
    directory = zip_dir()
    return [directory / name for name in NAMES]
