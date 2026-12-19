"""Deterministic sensitivity experiment. Run from root: python -m examples.stress"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from volley.camera import Camera
from volley.flight import assess
from volley.io import read


def run():
    cam = Camera.load(read(Path(__file__).with_name("demo_camera.json")))
    rng = np.random.default_rng(42)
    results = []
    for i in range(24):
        vel = np.array(([15, 1, 3], [2, 8, 4], [12, 4, 4])[i % 3], float)
        x0 = np.r_[[3.0, 4.0, 2.0], vel, 0.0]
        drag = rng.uniform(0.023, 0.046)
        lift = rng.uniform(-0.6, 0.6)

        def dynamics(t, s):
            speed = np.linalg.norm(s[3:6])
            return np.r_[s[3:6], [0, lift, -9.80665] - drag * speed * s[3:6], speed]

        n = 14 if i % 2 else 21
        t = np.r_[0, np.cumsum(rng.uniform(0.030, 0.037, n - 1))]
        state = solve_ivp(
            dynamics, (0, t[-1]), x0, t_eval=t, rtol=1e-10, atol=1e-11
        ).y.T
        truth = state[-1, 6] * 3.6 / t[-1]
        q = state[:, :3] @ cam.R.T + cam.T
        uv = cam.project_camera(q) + rng.normal(0, 0.8, (n, 2))
        diam = cam.diameter(q, 0.209) * rng.uniform(0.92, 1.08) + rng.normal(0, 0.6, n)
        rows = np.c_[t, uv, diam, np.full(n, 0.9)]
        if i % 4 == 0:
            rows = np.delete(rows, [4, 7], axis=0)
        out = assess(cam, rows)
        results.append((truth, out["mean_kmh"]))
    errors = np.array([v - g for g, v in results if v is not None])
    return dict(
        seed=42,
        trials=len(results),
        accepted=len(errors),
        mae_kmh=float(abs(errors).mean()) if len(errors) else None,
        max_abs_kmh=float(abs(errors).max()) if len(errors) else None,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
