"""Small numerical helpers shared by tactile visualization applications.

These functions preserve the caller's coordinates. In particular, baseline
subtraction keeps negative differences; display thresholding belongs in the
renderer, not in the measurement data.
"""

import numpy as np


def estimate_baseline(frames):
    """Return the float32 per-taxel median of nonempty, equally shaped frames."""
    matrices = [np.asarray(frame) for frame in frames]
    if not matrices:
        raise ValueError("At least one frame is required to estimate a baseline.")
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("Baseline frames must have identical shapes.")
    return np.median(np.stack(matrices), axis=0).astype(np.float32)


def subtract_baseline(frame, baseline):
    """Return signed float32 differences without changing either input array."""
    frame = np.asarray(frame)
    baseline = np.asarray(baseline)
    if frame.shape != baseline.shape:
        raise ValueError("Frame and baseline must have identical shapes.")
    return frame.astype(np.float32) - baseline.astype(np.float32)
