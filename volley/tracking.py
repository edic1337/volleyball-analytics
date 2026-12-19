"""Conservative association with explicit break at ambiguous assignments."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    id: int
    rows: list = field(default_factory=list)
    end: str = "end_of_video"

    def predict(self, t):
        tail = np.array(self.rows[-4:])
        if len(tail) == 1:
            return tail[-1, 1:3]
        dt = tail[:, 0] - tail[-1, 0]
        slope = np.linalg.lstsq(np.c_[dt, np.ones(len(dt))], tail[:, 1:3], rcond=None)[
            0
        ][0]
        return tail[-1, 1:3] + slope * (t - tail[-1, 0])


def associate(frames, size):
    scale = np.hypot(*size) / 1469.0
    tracks = []
    active = []
    for t, boxes in frames:
        live = []
        for tr in active:
            if t - tr.rows[-1][0] <= 0.15:
                live.append(tr)
            else:
                tr.end = "gap"
        active = live
        cand = []
        for x, y, w, h, conf in boxes:
            if min(w, h) < 2 or max(w, h) / min(w, h) > 3.5:
                continue
            cropped = (
                x - w / 2 <= 1
                or y - h / 2 <= 1
                or x + w / 2 >= size[0] - 1
                or y + h / 2 >= size[1] - 1
            )
            diameter = 0 if cropped or max(w, h) / min(w, h) > 1.65 else min(w, h)
            cand.append([t, x, y, diameter, conf])
        cost = np.full((len(active), len(cand)), 1e6)
        for i, tr in enumerate(active):
            pred = tr.predict(t)
            old = tr.rows[-1]
            elapsed = t - old[0]
            gate = scale * (12 + (2400 if len(tr.rows) < 3 else 750) * elapsed)
            for k, (_, x, y, b, conf) in enumerate(cand):
                distance = np.linalg.norm(pred - [x, y]) / gate
                if distance <= 1:
                    change = abs(np.log(b / old[3])) if old[3] and b else 0
                    cost[i, k] = distance + 0.25 * change + 0.08 * (1 - conf)
        # Close tracks involved in near-ties before solving; restart from observations.
        ambiguous = set()
        for i, row in enumerate(cost):
            order = np.sort(row)
            if len(order) > 1 and order[0] < 2 and order[1] - order[0] < 0.16:
                ambiguous.add(i)
        for col in cost.T:
            order = np.argsort(col)
            if (
                len(order) > 1
                and col[order[0]] < 2
                and col[order[1]] - col[order[0]] < 0.16
            ):
                ambiguous.update(order[:2])
        for i in ambiguous:
            active[i].end = "ambiguous_identity"
            cost[i, :] = 1e6
        used = set()
        for i, k in zip(*linear_sum_assignment(cost)):
            if cost[i, k] < 2:
                active[i].rows.append(cand[k])
                used.add(k)
        active = [tr for i, tr in enumerate(active) if i not in ambiguous]
        for k, r in enumerate(cand):
            if k not in used:
                tr = Track(len(tracks) + 1, [r])
                tracks.append(tr)
                active.append(tr)
    return tracks


def segments(rows, scale):
    """Split at abrupt changes in image velocity; these are candidate boundaries only."""
    a = np.asarray(rows)
    cuts = [0]
    scores = []
    for i in range(3, len(a) - 3):
        left = a[i - 3 : i + 1]
        right = a[i : i + 4]

        def velocity(part):
            return np.polyfit(part[:, 0] - part[0, 0], part[:, 1:3], 1)[0]

        dv = np.linalg.norm(velocity(right) - velocity(left))
        # Gravity can explain gradual changes over long windows.
        score = dv / (scale * (300 + 600 * (right[-1, 0] - left[0, 0])))
        if score > 1:
            scores.append((score, i))
    selected = []
    for _, i in sorted(scores, reverse=True):
        if all(abs(a[i, 0] - a[k, 0]) > 0.14 for k in selected):
            selected.append(i)
    cuts.extend(sorted(selected))
    cuts.append(len(rows) - 1)
    return [rows[lo : hi + 1] for lo, hi in zip(cuts, cuts[1:])]
