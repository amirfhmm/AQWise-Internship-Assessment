import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from config import LANDMARK_COUNT


# Landmark preprocessing
def preprocess_landmarks(coordinates):
    points = np.asarray(coordinates, dtype=np.float64)
    if points.size != LANDMARK_COUNT * 3 or not np.isfinite(points).all():
        raise ValueError("Expected 21 landmarks with finite x, y and z coordinates.")

    points = points.reshape(LANDMARK_COUNT, 3)
    with np.errstate(over="ignore", invalid="ignore"):
        relative_points = points - points[0]
        scale = np.linalg.norm(relative_points, axis=1).max()
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Hand landmark scale is invalid.")

    return (relative_points / scale).ravel()


# File operations
def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
            temporary_path = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def workspace_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield