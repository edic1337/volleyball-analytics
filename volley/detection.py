"""Transactional per-frame cache. Interrupted identical runs resume at the next missing frame."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from .io import digest
from .video import decode


@contextmanager
def detections(path, weights, size, times, cache, device, imgsz, conf):
    import ultralytics
    from ultralytics import YOLO

    if not Path(weights).is_file():
        raise ValueError("Missing ball weights: " + str(weights))
    key = dict(
        schema=2,
        video=digest(path),
        model=digest(weights),
        size=size,
        frames=len(times),
        backend=ultralytics.__version__,
        imgsz=imgsz,
        confidence=conf,
        device=device,
    )
    import hashlib

    token = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    Path(cache).mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(Path(cache) / (token + ".sqlite"), timeout=60)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS frames(id INTEGER PRIMARY KEY, pts REAL NOT NULL, boxes TEXT NOT NULL)"
        )
        count, last = db.execute("SELECT COUNT(*),MAX(id) FROM frames").fetchone()
        if count and (last != count - 1 or count > len(times)):
            raise ValueError("Corrupt cache frame index")
        if count < len(times):
            model = YOLO(str(weights))
            ball = [
                k for k, v in model.names.items() if v.lower() in ("ball", "volleyball")
            ]
            if len(ball) != 1:
                raise ValueError("Detector must expose a unique ball class")
            with decode(path, size, times) as frames:
                for i, t, img in frames:
                    if i < count:
                        continue
                    res = model.predict(
                        img,
                        classes=ball,
                        conf=conf,
                        iou=0.45,
                        imgsz=imgsz,
                        device=device,
                        verbose=False,
                    )[0]
                    boxes = []
                    if res.boxes is not None:
                        for (x, y, w, h), p in zip(
                            res.boxes.xywh.cpu().tolist(), res.boxes.conf.cpu().tolist()
                        ):
                            if (
                                np.isfinite([x, y, w, h, p]).all()
                                and w > 0
                                and h > 0
                                and 0 <= x < size[0]
                                and 0 <= y < size[1]
                                and 0 < p <= 1
                            ):
                                boxes.append([x, y, w, h, p])
                    db.execute(
                        "INSERT OR IGNORE INTO frames VALUES(?,?,?)",
                        (i, t, json.dumps(boxes, allow_nan=False)),
                    )
                    if (i + 1) % 64 == 0:
                        db.commit()
                db.commit()
        if db.execute("SELECT COUNT(*) FROM frames").fetchone()[0] != len(times):
            raise ValueError("Incomplete detection cache")

        def stream():
            for i, t, boxes in db.execute(
                "SELECT id,pts,boxes FROM frames ORDER BY id"
            ):
                if abs(t - times[i]) > 1e-6:
                    raise ValueError("Cache timestamp mismatch")
                yield t, json.loads(boxes)

        yield stream(), key
