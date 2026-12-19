"""Evaluate externally measured mean flight speeds over matching time windows."""

import argparse

import numpy as np

from .io import read, write


def score(refs, flights, tolerance=0.035):
    if not refs:
        raise ValueError("Empty reference set")
    used = set()
    groups = {}
    matches = []
    for r in refs:
        if (
            not np.isfinite([r["reference_kmh"], r["start_s"], r["end_s"]]).all()
            or r["reference_kmh"] <= 0
            or r["start_s"] >= r["end_s"]
        ):
            raise ValueError("Invalid reference")
        options = [
            (i, f)
            for i, f in enumerate(flights)
            if i not in used
            and f["track_id"] == r["track_id"]
            and f["start_s"] is not None
            and abs(f["start_s"] - r["start_s"]) <= tolerance
            and abs(f["end_s"] - r["end_s"]) <= tolerance
        ]
        err = None
        if len(options) == 1:
            i, f = options[0]
            used.add(i)
            if f["status"] == "estimated":
                err = f["mean_kmh"] - r["reference_kmh"]
        groups.setdefault(r.get("group", "all_references"), []).append(err)
        matches.append(err)

    def summary(errors):
        e = np.array([v for v in errors if v is not None])
        return dict(
            total=len(errors),
            accepted=len(e),
            coverage=len(e) / len(errors),
            bias_kmh=float(e.mean()) if len(e) else None,
            mae_kmh=float(abs(e).mean()) if len(e) else None,
            p95_abs_kmh=float(np.percentile(abs(e), 95)) if len(e) else None,
            within_10_fraction=float(np.mean(abs(e) <= 10)) if len(e) else None,
        )

    return dict(
        overall=summary(matches),
        groups={k: summary(v) for k, v in groups.items()},
        unmatched_estimates=sum(
            f["status"] == "estimated" and i not in used for i, f in enumerate(flights)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("flights")
    p.add_argument("output")
    a = p.parse_args()
    from pathlib import Path

    if Path(a.output).exists():
        p.error("Output exists")
    write(a.output, score(read(a.reference), read(a.flights)))
