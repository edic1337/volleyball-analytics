"""Estimate detector diameter gain using independent known 3D ball centres."""

import argparse
from pathlib import Path

import numpy as np

from .camera import Camera
from .io import read, write


def estimate(camera, rows, diameter=0.209):
    a = np.asarray(rows, float)
    if (
        a.ndim != 2
        or a.shape[1] != 4
        or len(a) < 8
        or not np.isfinite(a).all()
        or (a[:, 3] < 4).any()
    ):
        raise ValueError("Need at least 8 valid [X,Y,Z,detected_diameter_px] samples")
    q = a[:, :3] @ camera.R.T + camera.T
    if np.min(q[:, 2]) <= 0 or np.max(q[:, 2]) / np.min(q[:, 2]) < 1.3:
        raise ValueError("Samples must be in front of camera at distinct depths")
    ratios = a[:, 3] / camera.diameter(q, diameter)
    gain = float(np.median(ratios))
    error = max(0.05, float(np.quantile(np.abs(ratios / gain - 1), 0.95)))
    if not 0.5 <= gain <= 2 or error > 0.5:
        raise ValueError("Diameter calibration inconsistent")
    return dict(box_gain=gain, gain_error=error, diameter_m=diameter, samples=len(a))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("camera")
    p.add_argument("samples")
    p.add_argument("output")
    p.add_argument("--diameter", type=float, default=0.209)
    a = p.parse_args()
    if Path(a.output).exists():
        p.error("Output exists")
    write(a.output, estimate(Camera.load(read(a.camera)), read(a.samples), a.diameter))
