import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analysis import analyze
from .camera import Camera, calibrate
from .io import digest, read, write
from .jumps import auto, reviewed
from .tracking import Track, associate
from .video import decode, probe


def load_tracks(doc):
    if doc.get("schema") != "volley.tracks.1":
        raise ValueError("Invalid tracks schema")
    tracks = []
    ids = set()
    size = doc["size"]
    for entry in doc["tracks"]:
        tid = entry["id"]
        a = np.array(entry["rows"], float)
        if (
            type(tid) is not int
            or tid in ids
            or a.ndim != 2
            or a.shape[1] != 5
            or len(a) == 0
        ):
            raise ValueError("Invalid or duplicate track")
        if (
            not np.isfinite(a).all()
            or (np.diff(a[:, 0]) <= 0).any()
            or (a[:, 1:3] < 0).any()
            or (a[:, 1:3] >= size).any()
        ):
            raise ValueError("Invalid timestamps or pixel coordinates")
        if (a[:, 3] < 0).any() or (a[:, 4] <= 0).any() or (a[:, 4] > 1).any():
            raise ValueError("Invalid diameter/confidence")
        tracks.append(Track(tid, a.tolist(), entry.get("end", "imported")))
        ids.add(tid)
    return tracks


def run_ball(args, out):
    if args.tracks:
        doc = read(args.tracks)
        tracks = load_tracks(doc)
        size = doc["size"]
        meta = doc.get("source", {})
    else:
        size, times = probe(args.video)
        if args.camera:
            Camera.load(read(args.camera), size)
        from .detection import detections

        with detections(
            args.video,
            args.weights,
            size,
            times,
            args.cache,
            args.device,
            args.imgsz,
            args.conf,
        ) as (frames, meta):
            tracks = associate(frames, size)
        doc = dict(
            schema="volley.tracks.1",
            size=size,
            source=meta,
            tracks=[vars(t) for t in tracks],
        )
    write(out / "tracks.json", doc)
    if not args.camera:
        if args.intervals:
            raise ValueError("Reviewed flight intervals require a calibration")
        return dict(mode="2d", tracks=len(tracks), source=meta)
    cal_doc = read(args.camera)
    camera = Camera.load(cal_doc, size)
    reference_hash = cal_doc.get("references", {}).get("video_sha256")
    if meta.get("video") and reference_hash != meta["video"] and not args.same_camera:
        raise ValueError(
            "Calibration not bound to this video. Verify fixed view before using --same-camera."
        )
    settings = dict(
        diameter_m=args.diameter,
        box_gain=args.box_gain,
        gain_error=args.gain_error,
        target=args.target,
    )
    intervals = read(args.intervals) if args.intervals else None
    checks = None
    reference = cal_doc.get("references", {}).get("view")
    if args.video or meta.get("video") or args.view_video:
        from .view import verify

        original = args.video or args.view_video
        if original is None:
            raise ValueError(
                "Pass --view-video with the original recording to verify fixed camera position"
            )
        if args.tracks and meta.get("video") and digest(original) != meta["video"]:
            raise ValueError("View video differs from the original recording")
        if reference is None:
            raise ValueError(
                "Missing visual reference. Create calibration with points or calibrate --video"
            )
        if args.tracks:
            view_size, times = probe(original)
            if tuple(size) != view_size:
                raise ValueError("View video size mismatch")
        checks = verify(original, size, times, reference)
        write(out / "view_checks.json", checks)
    report = analyze(tracks, camera, out, intervals, view_checks=checks, **settings)
    write(out / "flights.json", report)
    return dict(
        mode="3d",
        source=meta,
        camera_sha256=digest(args.camera),
        settings=settings,
        segments=len(report),
        estimated=sum(r["status"] == "estimated" for r in report),
    )


def run_jumps(args, out):
    size, times = probe(args.video)
    data = dict(proposals=[], jersey_hints={}, warnings=[])
    if not args.labels or args.pose:
        args.pose = (
            args.pose or Path(__file__).resolve().parents[1] / "models/yolov8n-pose.pt"
        )
        if not args.pose.is_file():
            raise ValueError(
                "Automatic proposals require a local COCO pose checkpoint (--pose)"
            )
        with (out / "pose_tracks.jsonl").open("x", encoding="utf-8") as pose_log:
            data = auto(
                args.video, size, times, args.pose, args.device, args.ocr, pose_log
            )
    events = reviewed(times, read(args.labels)) if args.labels else []
    groups = defaultdict(list)
    for e in events:
        groups[e["player"] or ("track:" + e["track_id"])].append(e["height_cm"])
    data.update(
        events=events,
        players={
            k: dict(jumps=len(v), mean_cm=round(float(np.mean(v)), 2), max_cm=max(v))
            for k, v in groups.items()
        },
    )
    write(out / "jumps.json", data)
    return dict(
        video_sha256=digest(args.video),
        pose_sha256=digest(args.pose) if args.pose else None,
        frames=len(times),
        proposals=len(data["proposals"]),
        reviewed_jumps=len(events),
    )


def select_points(args):
    import cv2

    layout = read(args.layout)
    size, times = probe(args.video)
    if not 0 <= args.frame < len(times):
        raise ValueError("Frame outside video")
    with decode(args.video, size, times) as frames:
        img = next(frame for i, t, frame in frames if i == args.frame)
    points = []
    names = layout["names"]
    if len(names) != len(layout["world"]):
        raise ValueError("One name per reference required")
    title = "Court calibration"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    scale = min(1.0, 1200 / size[0], 760 / size[1])
    preview = cv2.resize(img, None, fx=scale, fy=scale)

    def click(evt, x, y, *_):
        if evt == cv2.EVENT_LBUTTONDOWN and len(points) < len(names):
            points.append([x / scale, y / scale])

    cv2.setMouseCallback(title, click)
    try:
        shown = None
        while True:
            work = preview.copy()
            for n, (x, y) in enumerate(points):
                p = (int(x * scale), int(y * scale))
                cv2.circle(work, p, 3, (0, 255, 255), -1)
                cv2.putText(work, str(n + 1), p, 0, 0.5, (0, 255, 255), 1)
            if shown != len(points):
                shown = len(points)
                print(
                    f"{shown + 1}: {names[shown]}"
                    if shown < len(names)
                    else "Enter to finish",
                    flush=True,
                )
            cv2.imshow(title, work)
            key = cv2.waitKey(40) & 255
            if key in (10, 13) and len(points) == len(names):
                break
            if key in (8, 127, ord("u")) and points:
                points.pop()
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Point selection cancelled")
    finally:
        cv2.destroyAllWindows()
    from .view import reference

    layout["view"] = reference(img)
    layout.update(
        size=list(size),
        pixels=points,
        frame=args.frame,
        pts=float(times[args.frame]),
        video_sha256=digest(args.video),
    )
    write(args.output, layout)


def preview(args):
    import json

    import cv2

    manifest = read(args.run / "run.json")
    if manifest["status"] != "complete":
        raise ValueError("Preview requires a completed run")
    size, times = probe(args.video)
    poses = {}
    jump_events = []
    if (args.run / "tracks.json").exists():
        doc = read(args.run / "tracks.json")
        tracks = load_tracks(doc)
    else:
        doc = dict(size=list(size), source=dict(video=manifest["video_sha256"]))
        tracks = []
        jump = read(args.run / "jumps.json")
        jump_events = jump["events"] + jump["proposals"]
        if (args.run / "pose_tracks.jsonl").exists():
            with (args.run / "pose_tracks.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    poses[data["frame"]] = data["tracks"]
    if list(size) != doc["size"] or doc.get("source", {}).get("video") not in (
        None,
        digest(args.video),
    ):
        raise ValueError("Preview video differs from detection source")
    by_time = defaultdict(list)
    for tr in tracks:
        for t, x, y, b, p in tr.rows:
            by_time[round(t, 6)].append((tr.id, x, y, b))
    report = (
        read(args.run / "flights.json") if (args.run / "flights.json").exists() else []
    )
    by_track = defaultdict(list)
    for rec in report:
        if rec["start_s"] is not None:
            by_track[rec["track_id"]].append(rec)
    import os
    import tempfile

    fd, name = tempfile.mkstemp(suffix=".mp4", dir=args.output.parent)
    os.close(fd)
    try:
        writer = cv2.VideoWriter(
            name, cv2.VideoWriter_fourcc(*"mp4v"), 1 / np.median(np.diff(times)), size
        )
        if not writer.isOpened():
            raise ValueError("Cannot initialize preview codec")
        try:
            with decode(args.video, size, times) as frames:
                for frame_id, t, img in frames:
                    canvas = img.copy()
                    for tid, x, y, b in by_time[round(t, 6)]:
                        p = (int(x), int(y))
                        cv2.circle(canvas, p, max(4, round(b / 2)), (60, 220, 80), 2)
                        label = f"#{tid}"
                        for rec in by_track[tid]:
                            if rec["start_s"] <= t <= rec["end_s"]:
                                label += (
                                    f" avg {rec['mean_kmh']} km/h"
                                    if rec["status"] == "estimated"
                                    else " ?"
                                )
                                break
                        cv2.putText(canvas, label, p, 0, 0.6, (30, 220, 255), 2)
                    for player in poses.get(frame_id, []):
                        x, y, x2, y2 = map(int, player["box"])
                        cv2.rectangle(canvas, (x, y), (x2, y2), (210, 170, 60), 1)
                        cv2.putText(
                            canvas,
                            player["track_id"],
                            (x, y),
                            0,
                            0.55,
                            (255, 255, 255),
                            2,
                        )
                    active = [
                        e
                        for e in jump_events
                        if e["first_airborne_frame"]
                        <= frame_id
                        <= e["first_grounded_frame"]
                    ]
                    for line, e in enumerate(active):
                        cv2.putText(
                            canvas,
                            f"{e['track_id']} {e['source']}",
                            (12, 50 + line * 20),
                            0,
                            0.55,
                            (0, 220, 255),
                            2,
                        )
                    cv2.putText(
                        canvas,
                        f"frame {frame_id} | PTS {t:.3f}s",
                        (12, 25),
                        0,
                        0.65,
                        (255, 255, 255),
                        2,
                    )
                    writer.write(canvas)
        finally:
            writer.release()
        check, pts = probe(name)
        if check != size or len(pts) != len(times):
            raise ValueError("Incomplete preview")
        os.replace(name, args.output)
    finally:
        Path(name).unlink(missing_ok=True)


def parser():
    p = argparse.ArgumentParser(prog="python -m volley")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("points")
    s.add_argument("video", type=Path)
    s.add_argument("layout", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--frame", type=int, default=0)
    s = sub.add_parser("calibrate")
    s.add_argument("points", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--video", type=Path)
    s.add_argument("--frame", type=int, default=0)
    s = sub.add_parser("ball")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--tracks", type=Path)
    s.add_argument("--camera", type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--view-video", type=Path)
    s.add_argument("--same-camera", action="store_true")
    s.add_argument("--intervals", type=Path)
    s.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/best.pt",
    )
    s.add_argument("--cache", default=".volley-cache", type=Path)
    s.add_argument("--device", default="cpu")
    s.add_argument("--imgsz", type=int, default=1280)
    s.add_argument("--conf", type=float, default=0.18)
    s.add_argument("--diameter", type=float, default=0.209)
    s.add_argument("--box-gain", type=float, default=1.0)
    s.add_argument("--gain-error", type=float, default=0.12)
    s.add_argument("--target", type=float, default=10.0)
    s = sub.add_parser("jumps")
    s.add_argument("video", type=Path)
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--pose", type=Path)
    s.add_argument("--labels", type=Path)
    s.add_argument("--ocr", action="store_true")
    s.add_argument("--device", default="cpu")
    s = sub.add_parser("preview")
    s.add_argument("video", type=Path)
    s.add_argument("run", type=Path)
    s.add_argument("output", type=Path)
    s = sub.add_parser("cut")
    s.add_argument("video", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--start", type=float, required=True)
    s.add_argument("--end", type=float, required=True)
    return p


def cut(args):
    import os
    import tempfile

    if not 0 <= args.start < args.end or not np.isfinite(args.end):
        raise ValueError("Invalid cut interval")
    size, ts = probe(args.video)
    rel = ts - ts[0]
    idx = np.flatnonzero((rel >= args.start) & (rel < args.end))
    if len(idx) < 2 or args.end > rel[-1] + (rel[-1] - rel[-2]) + 1e-6:
        raise ValueError("Clip outside stream or too short")
    fd, name = tempfile.mkstemp(suffix=".mp4", dir=args.output.parent)
    os.close(fd)
    try:
        filt = f"trim=start_frame={idx[0]}:end_frame={idx[-1] + 1},setpts=PTS-STARTPTS"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-noautorotate",
                "-i",
                str(args.video),
                "-map",
                "0:v:0",
                "-vf",
                filt,
                "-an",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "1:1000000",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                name,
            ],
            check=True,
        )
        s, tt = probe(name)
        if (
            size != s
            or len(tt) != len(idx)
            or not np.allclose(tt - tt[0], ts[idx] - ts[idx[0]], atol=0.0001, rtol=0)
        ):
            raise ValueError("Exported clip timestamp mismatch")
        os.replace(name, args.output)
    finally:
        Path(name).unlink(missing_ok=True)


def main(argv=None):
    args = parser().parse_args(argv)
    out = None
    try:
        if args.command in ("ball", "jumps"):
            args.out.mkdir(parents=True, exist_ok=False)
            out = args.out
            write(out / "run.json", dict(status="running"))
            if args.command == "ball" and (not 0 < args.conf <= 1 or args.imgsz < 32):
                raise ValueError("Invalid detection settings")
            result = (
                run_ball(args, out) if args.command == "ball" else run_jumps(args, out)
            )
            import platform
            from importlib.metadata import PackageNotFoundError, version

            environment = {"python": platform.python_version()}
            for name in (
                "numpy",
                "scipy",
                "opencv-python",
                "ultralytics",
                "torch",
                "lap",
            ):
                try:
                    environment[name] = version(name)
                except PackageNotFoundError:
                    continue
            write(
                out / "run.json",
                dict(
                    status="complete",
                    version="1.0",
                    environment=environment,
                    arguments={
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in vars(args).items()
                    },
                    **result,
                ),
            )
            print(out / "run.json")
        else:
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            args.output.parent.mkdir(exist_ok=True, parents=True)
            if args.command == "calibrate":
                doc = read(args.points)
                if args.video:
                    from .view import reference

                    size, ts = probe(args.video)
                    if list(size) != doc["size"] or not 0 <= args.frame < len(ts):
                        raise ValueError("Invalid reference image dimensions/frame")
                    with decode(args.video, size, ts) as frames:
                        doc["view"] = reference(
                            next(im for i, t, im in frames if i == args.frame)
                        )
                    doc.update(
                        frame=args.frame,
                        pts=float(ts[args.frame]),
                        video_sha256=digest(args.video),
                    )
                write(args.output, calibrate(doc))
            elif args.command == "points":
                select_points(args)
            elif args.command == "cut":
                cut(args)
            else:
                preview(args)
            print(args.output)
    except (Exception, KeyboardInterrupt) as exc:
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        if out is not None:
            write(out / "run.json", dict(status=status, error=str(exc)))
        print(f"{status}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 130 if status == "cancelled" else 1
    return 0
