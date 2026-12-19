"""Average 3D speed on an observed flight interval, with explicit rejection."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .io import array

DRAG = 0.035  # 1/m, nominal quadratic drag
GRAVITY = np.array([0.0, 0.0, -9.80665])


def propagate(state, times, drag=DRAG):
    # Seventh state integrates arc length, including vertical motion.
    times = np.asarray(times, float)
    if times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Time samples must start at zero and strictly increase")

    def dynamics(_, y):
        speed = np.linalg.norm(y[3:6])
        return np.r_[y[3:6], GRAVITY - drag * speed * y[3:6], speed]

    sol = solve_ivp(
        dynamics,
        (0, times[-1]),
        np.r_[state, 0.0],
        t_eval=times,
        method="RK45",
        rtol=2e-6,
        atol=1e-8,
    )
    if not sol.success or sol.y.shape[1] != len(times):
        raise ValueError("Integration failed")
    return sol.y.T


def assess(
    camera,
    rows,
    diameter_m=0.209,
    box_gain=1.0,
    gain_error=0.12,
    target=10.0,
    anchors=(),
):
    if not all(np.isfinite([diameter_m, box_gain, gain_error, target])) or not (
        0.16 <= diameter_m <= 0.26
        and 0.5 <= box_gain <= 2
        and 0.01 <= gain_error <= 0.5
        and target > 0
    ):
        raise ValueError("Invalid diameter, box gain, uncertainty or target")
    count = len(rows)

    def reject(reason, **details):
        return dict(status="withheld", reason=reason, mean_kmh=None, **details)

    if count < 7:
        return reject("too_few_observations")
    data = array(rows, (count, 5), "track rows [time,u,v,diameter or 0,confidence]")
    t = data[:, 0] - data[0, 0]
    dt = t[-1]
    if np.any(np.diff(t) <= 0) or not 0.18 <= dt <= 3 or np.diff(t).max() > 0.16:
        return reject("time_coverage")
    controls = []
    for a in anchors:
        if not isinstance(a, dict) or a.get("axis") not in ("x", "y", "z"):
            return reject("invalid_reference_plane")
        values = [a.get(k, np.nan) for k in ("pts", "value_m", "sigma_m", "sigma_s")]
        if not np.isfinite(values).all():
            return reject("invalid_reference_plane")
        when, value, sm, st = values
        if (
            not data[0, 0] <= when <= data[-1, 0]
            or not 0.01 <= sm <= 2
            or not 0.001 <= st <= 0.2
        ):
            return reject("invalid_reference_plane")
        controls.append((when - data[0, 0], "xyz".index(a["axis"]), value, sm, st))
    grid = np.unique(np.r_[t, [a[0] for a in controls]])
    obs_indices = np.searchsorted(grid, t)

    def plane_errors(full):
        residuals = []
        for when, axis, value, sm, st in controls:
            state = full[np.searchsorted(grid, when)]
            residuals.append((state[axis] - value) / np.hypot(sm, st * state[axis + 3]))
        return residuals

    uv = data[:, 1:3]
    b = data[:, 3]
    conf = data[:, 4]
    if (
        (b < 0).any()
        or np.any((conf <= 0) | (conf > 1))
        or (uv < 0).any()
        or (uv >= camera.size).any()
    ):
        return reject("invalid_observation")
    measured = b >= 4
    noise = np.maximum(1.0, 0.04 * b) / np.sqrt(conf)
    noise = np.hypot(noise, camera.check_px)
    bnoise = np.maximum(1.3, 0.09 * b) / np.sqrt(conf)
    ray = np.array([camera.ray(p) for p in uv])
    zguess = (
        camera.K[0, 0] * diameter_m * box_gain / np.median(b[measured])
        if measured.any()
        else np.linalg.norm(camera.centre - [9, 4.5, 2])
    )
    zguess = np.clip(zguess, 2, 70)
    seed = camera.centre + zguess * ray[0]
    velocity = (ray[-1] - ray[0]) * zguess / dt - GRAVITY * dt / 2
    if measured.sum() >= 4:
        first, last = np.flatnonzero(measured)[[0, -1]]
        depth = camera.K[0, 0] * diameter_m * box_gain / b[[first, last]]
        velocity = (ray[last] * depth[1] - ray[first] * depth[0]) / (
            t[last] - t[first]
        ) - GRAVITY * dt / 2
    lower = np.array([-12.0, -12.0, -0.5, -55, -55, -55])
    upper = np.array([30.0, 21.0, 14.0, 55, 55, 55])
    start = np.clip(np.r_[seed, velocity], lower + 0.001, upper - 0.001)

    def fit(initial, drag, gain, keep):
        good_box = measured & keep

        def residual(s):
            full = propagate(s, grid, drag)
            states = full[obs_indices]
            q = states[:, :3] @ camera.R.T + camera.T
            near = np.minimum(q[:, 2] - 0.5, 0.0)
            q[:, 2] = np.maximum(q[:, 2], 0.5)
            centre = (camera.project_camera(q) - uv) / noise[:, None]
            size = (camera.diameter(q, diameter_m) * gain - b) / bnoise
            return np.r_[
                centre[keep].ravel(),
                size[good_box],
                near[keep] * 20,
                plane_errors(full),
            ]

        opt = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            loss="soft_l1",
            x_scale="jac",
            max_nfev=100,
        )
        states = propagate(opt.x, t, drag)
        return opt, states, float(states[-1, 6] * 3.6 / dt)

    all_rows = np.ones(count, bool)
    best, states, speed = fit(start, DRAG, box_gain, all_rows)
    if not best.success:
        return reject("optimizer_failed")
    pix_error = np.linalg.norm(camera.project(states[:, :3]) - uv, axis=1)
    keep = pix_error <= 4 * noise
    if keep.sum() < 7 or np.mean(keep) < 0.85 or not keep[0] or not keep[-1]:
        return reject("centre_outliers_or_contact")
    if not keep.all():
        best, states, speed = fit(best.x, DRAG, box_gain, keep)

    def plausible(opt, st):
        pos = st[:, :3]
        return (
            opt.success
            and not opt.active_mask.any()
            and np.all((pos @ camera.R.T + camera.T)[:, 2] > 0.5)
            and np.all(pos >= [-7, -7, 0.04])
            and np.all(pos <= [25, 16, 13])
        )

    if not plausible(best, states):
        return reject("geometry_or_boundary")
    error = np.linalg.norm(camera.project(states[:, :3]) - uv, axis=1)
    rms = float(np.sqrt(np.mean(error[keep] ** 2)))
    if np.sqrt(np.mean((error[keep] / noise[keep]) ** 2)) > 2.3:
        return reject("inconsistent_flight", rms_px=rms)
    if (
        controls
        and max(abs(np.asarray(plane_errors(propagate(best.x, grid, DRAG))))) > 3
    ):
        return reject("reference_plane_inconsistent")
    if (keep & measured).sum() >= 3:
        q = states[:, :3] @ camera.R.T + camera.T
        size_err = (camera.diameter(q, diameter_m) * box_gain - b) / bnoise
        if np.sqrt(np.mean(size_err[keep & measured] ** 2)) > 2.5:
            return reject("diameter_inconsistent")
    # Linearized noise sensitivity of the scalar reported quantity.
    _, sing, vt = np.linalg.svd(best.jac, full_matrices=False)
    if sing[-1] < 1e-7 * sing[0]:
        return reject("depth_unobservable", rms_px=rms)
    grad = []
    for delta in np.eye(6) * 0.001:
        s = propagate(best.x + delta, t, DRAG)
        grad.append((s[-1, 6] * 3.6 / dt - speed) / 0.001)
    sigma = float(np.linalg.norm((vt @ grad) / sing))
    sigma *= max(
        1.0,
        np.sqrt(2 * best.cost / max(1, 2 * keep.sum() + (keep & measured).sum() - 6)),
    )
    # Systematic errors and different initial depths must not silently collapse the range.
    candidates = [speed]
    for gain, k, mult in [
        (1 - gain_error, 0.65, 0.8),
        (1 + gain_error, 1.35, 1.2),
        (1 - gain_error, 1.35, 1.2),
        (1 + gain_error, 0.65, 0.8),
    ]:
        initial = best.x.copy()
        initial[:3] = camera.centre + mult * (initial[:3] - camera.centre)
        opt, st, v = fit(
            np.clip(initial, lower + 0.001, upper - 0.001),
            k * DRAG,
            box_gain * gain,
            keep,
        )
        if not plausible(opt, st):
            return reject("sensitivity_to_model_bounds", rms_px=rms)
        candidates.append(v)
    # Opposite edge biases simulate gradual blur/occlusion changes within one flight.
    # A common diameter gain alone cannot represent this source of radial-speed error.
    if measured.sum() >= 3:
        drift = (2 * t / dt - 1) * min(0.15, max(0.04, 0.8 / np.median(b[measured])))
        for sign in (-1, 1):
            opt, st, v = fit(best.x, DRAG, box_gain * (1 + sign * drift), keep)
            if not plausible(opt, st):
                return reject("sensitivity_to_diameter_drift", rms_px=rms)
            candidates.append(v)
    low = max(0.0, min(candidates) - 1.96 * sigma)
    high = max(candidates) + 1.96 * sigma
    diagnostics = dict(
        sensitivity_kmh=[round(low, 2), round(high, 2)],
        rms_px=round(rms, 3),
        used=int(keep.sum()),
        diameter_samples=int((measured & keep).sum()),
    )
    if max(high - speed, speed - low) > target:
        return reject("speed_range_too_wide", **diagnostics)
    return dict(
        status="estimated",
        mean_kmh=round(speed, 2),
        distance_m=round(states[-1, 6], 4),
        trajectory=[
            dict(t=float(r[0]), xyz_m=p[:3].tolist(), inlier=bool(ok))
            for r, p, ok in zip(data, states, keep)
        ],
        **diagnostics,
    )
