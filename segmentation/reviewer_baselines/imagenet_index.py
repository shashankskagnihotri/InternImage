"""Recursive list of ImageNet validation images.

TLDR's ``FlatFolderDataset`` only sees one directory level. The local
validation tree is stored as 1,000 class folders, so the index is recursive.
"""

from __future__ import annotations

import os

_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_images(root: str) -> list:
    if not os.path.isdir(root):
        raise FileNotFoundError(f'ImageNet directory does not exist: {root}')
    paths = []
    seen = set()
    # The local val tree is one symlink per class. os.walk skips those
    # unless followlinks is set, and a seen-set stops a cyclic link.
    for directory, dirnames, files in os.walk(root, followlinks=True):
        real = os.path.realpath(directory)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        for name in files:
            if os.path.splitext(name)[1].lower() in _EXTENSIONS:
                paths.append(os.path.join(directory, name))
    paths.sort()
    if not paths:
        raise FileNotFoundError(f'No images found under {root}.')
    return paths
