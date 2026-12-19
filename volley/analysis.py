from pathlib import Path

import numpy as np

from .flight import assess
from .io import write
from .tracking import segments


def analyze(tracks, camera, out, intervals=None, view_checks=None, **params):
    trackmap = {t.id: t for t in tracks}
    if intervals is None:
        portions = (
            (tr.id, part, False, [])
            for tr in tracks
            for part in segments(tr.rows, np.hypot(*camera.size) / 1469)
        )
    else:
        selected = []
        for d in intervals:
            if (
                d["track_id"] not in trackmap
                or not np.isfinite([d["start_s"], d["end_s"]]).all()
                or d["start_s"] >= d["end_s"]
            ):
                raise ValueError("Invalid reviewed interval or unknown track ID")
            tr = trackmap[d["track_id"]]
            selected.append(
                (
                    tr.id,
                    [r for r in tr.rows if d["start_s"] <= r[0] <= d["end_s"]],
                    True,
                    d.get("anchors", []),
                )
            )
        portions = selected
    report = []
    for n, (tid, part, reviewed, anchors) in enumerate(portions, 1):
        rec = dict(
            segment=n,
            track_id=tid,
            start_s=part[0][0] if part else None,
            end_s=part[-1][0] if part else None,
            observations=len(part),
            anchors=anchors,
            selection="reviewed_free_flight" if reviewed else "automatic_candidate",
        )
        try:
            from .view import segment_ok

            if (
                view_checks is not None
                and part
                and not segment_ok(view_checks, part[0][0], part[-1][0])
            ):
                result = dict(
                    status="withheld", reason="view_unverified_or_moved", mean_kmh=None
                )
            elif not reviewed and len(part) >= 7 and not flight_evidence(part, camera):
                result = dict(
                    status="withheld", reason="free_flight_unconfirmed", mean_kmh=None
                )
            else:
                result = assess(camera, part, anchors=anchors, **params)
        except (
            ValueError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            result = dict(
                status="withheld",
                reason="numerical_failure",
                detail=str(exc),
                mean_kmh=None,
            )
        rec.update(result)
        path = Path(out) / "segments" / f"{n:06}.json"
        write(path, rec)
        report.append({k: v for k, v in rec.items() if k != "trajectory"})
    return report


def flight_evidence(rows, camera):
    # A stationary/constant-velocity object can also describe a perspective curve.
    # Compare against a projected constant-3D-velocity path (rational linear image).
    a = np.asarray(rows)
    t = a[:, 0] - a[:, 0].mean()
    xy = a[:, 1:3] - np.mean(a[:, 1:3], axis=0)
    if np.ptp(t) > 3:
        return False
    # Perspective depth factor 1+k*t; restrict to positive, plausible depth changes.
    from scipy.optimize import minimize_scalar

    def error(k):
        denom = 1 + k * t
        if denom.min() < 0.25:
            return 1e6
        design = np.c_[1 / denom, t / denom]
        predicted = design @ np.linalg.lstsq(design, xy, rcond=None)[0]
        return float(np.sqrt(np.mean(np.sum((predicted - xy) ** 2, axis=1))))

    lim = 0.7 / max(abs(t))
    res = minimize_scalar(error, bounds=(-lim, lim), method="bounded")
    return res.fun > max(1.7, camera.check_px, 0.0014 * np.hypot(*camera.size))
