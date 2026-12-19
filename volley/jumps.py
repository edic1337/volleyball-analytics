"""Flight-time estimates; automatic contact proposals kept separate from reviewed events."""

from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from .video import decode


def event(times, off, land, track, source):
    if not (0 < off < land < len(times) - 1):
        raise ValueError("Contact brackets must lie inside the video")
    # off = first airborne frame; land = first grounded frame.
    start = (times[off - 1] + times[off]) / 2
    end = (times[land - 1] + times[land]) / 2
    low = max(0.0, times[land - 1] - times[off])
    high = times[land] - times[off - 1]
    if not 0.12 < end - start < 1.3 or np.diff(times[off - 1 : land + 1]).max() > 0.09:
        raise ValueError("Implausible duration or timestamp gap")
    return dict(
        track_id=track,
        source=source,
        first_airborne_frame=off,
        first_grounded_frame=land,
        takeoff_s=float(start),
        landing_s=float(end),
        flight_s=float(end - start),
        height_cm=round(100 * 9.80665 * (end - start) ** 2 / 8, 2),
        sampling_range_cm=[round(100 * 9.80665 * x * x / 8, 2) for x in (low, high)],
    )


def reviewed(times, labels):
    events = []
    for label in labels:
        tr = str(label["track_id"])
        ev = event(times, label["off"], label["land"], tr, "reviewed_contacts")
        if any(
            e["track_id"] == tr
            and e["landing_s"] > ev["takeoff_s"]
            and ev["landing_s"] > e["takeoff_s"]
            for e in events
        ):
            raise ValueError("Overlapping jump labels for one track")
        ev["player"] = label.get("player")
        events.append(ev)
    return events


def proposals(samples, times, track):
    # Image-space rise relative to interpolated takeoff/landing/support locations.
    # Split on missing frames before using any pose or timing information.
    out = []
    chunks = np.split(
        np.asarray(samples, float),
        np.flatnonzero(np.diff([s[0] for s in samples]) != 1) + 1,
    )
    for a in chunks:
        if len(a) < 9:
            continue
        idx = a[:, 0].astype(int)
        ts = times[idx]
        scale = np.median(a[:, 4])
        feet = a[:, 1:3]
        hip = a[:, 3]
        if scale < 50:
            continue
        for apex in find_peaks(-hip, prominence=0.045 * scale)[0]:
            l = np.flatnonzero((ts >= ts[apex] - 0.65) & (ts <= ts[apex] - 0.09))
            r = np.flatnonzero((ts >= ts[apex] + 0.09) & (ts <= ts[apex] + 0.65))
            if not len(l) or not len(r):
                continue
            lo = l[np.argmax(feet[l].mean(axis=1))]
            hi = r[np.argmax(feet[r].mean(axis=1))]
            span = np.arange(lo, hi + 1)
            frac = (ts[span] - ts[lo]) / (ts[hi] - ts[lo])
            line = feet[lo] + frac[:, None] * (feet[hi] - feet[lo])
            lift = np.min(line - feet[span], axis=1)
            air = lift > 0.035 * scale
            k = apex - lo
            if not air[k] or lift[k] < 0.08 * scale:
                continue
            left = right = k
            while left > 0 and air[left - 1]:
                left -= 1
            while right + 1 < len(air) and air[right + 1]:
                right += 1
            off, land = int(idx[lo + left]), int(idx[lo + right] + 1)
            if out and off <= out[-1]["first_grounded_frame"]:
                continue
            try:
                out.append(event(times, off, land, track, "automatic_proposal"))
            except ValueError:
                continue
    return out


def auto(path, size, times, model_path, device, ocr=False, pose_log=None):
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    if model.task != "pose":
        raise ValueError("A COCO 17-keypoint pose model is required")
    reader = None
    warnings = []
    if ocr:
        try:
            import easyocr

            reader = easyocr.Reader(["en"], gpu=device not in ("cpu", None))
        except Exception as exc:
            warnings.append(f"OCR unavailable: {exc}")
    samples = defaultdict(list)
    votes = defaultdict(list)
    generation = defaultdict(int)
    last = {}
    last_read = {}
    with decode(path, size, times) as frames:
        for i, t, img in frames:
            res = model.track(
                img,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                device=device,
                verbose=False,
            )[0]
            frame_tracks = []
            if res.boxes is None or res.boxes.id is None or res.keypoints is None:
                continue
            for tid, box, k in zip(
                res.boxes.id.cpu().tolist(),
                res.boxes.xyxy.cpu().tolist(),
                res.keypoints.data.cpu().numpy(),
            ):
                tid = int(tid)
                if tid in last and t - last[tid] > 0.25:
                    generation[tid] += 1
                last[tid] = t
                tr = f"{tid}.{generation[tid]}"
                frame_tracks.append(dict(track_id=tr, box=box))
                x, y, x2, y2 = box
                if k.shape != (17, 3):
                    raise ValueError(
                        "Pose model must return 17 COCO keypoints with confidence"
                    )
                if np.isfinite(k).all() and np.min(k[[11, 12, 15, 16], 2]) >= 0.55:
                    samples[tr].append(
                        [i, k[15, 1], k[16, 1], k[[11, 12], 1].mean(), y2 - y]
                    )
                if reader and y2 - y > 90 and t - last_read.get(tr, -10) > 0.6:
                    last_read[tr] = t
                    crop = img[
                        max(0, int(y)) : min(size[1], int(y + 0.55 * (y2 - y))),
                        max(0, int(x)) : min(size[0], int(x2)),
                    ]
                    if crop.size:
                        try:
                            readings = reader.readtext(crop, allowlist="0123456789")
                            good = [
                                (p, s)
                                for _, s, p in readings
                                if s.isdigit() and len(s) <= 2 and p > 0.7
                            ]
                            if good:
                                votes[tr].append(max(good)[1])
                        except Exception as exc:
                            warnings.append(f"OCR disabled: {exc}")
                            reader = None
            if pose_log is not None and frame_tracks:
                import json

                pose_log.write(
                    json.dumps(dict(frame=i, tracks=frame_tracks), allow_nan=False)
                    + "\n"
                )
    from collections import Counter

    hints = {}
    for tr, items in votes.items():
        number, n = Counter(items).most_common(1)[0]
        if n >= 3 and n / len(items) >= 0.75:
            hints[tr] = number
    return dict(
        proposals=[e for tr, s in samples.items() for e in proposals(s, times, tr)],
        jersey_hints=hints,
        warnings=warnings,
    )
