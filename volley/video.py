"""Decode the first video stream and pair every image with its actual presentation time."""

import json
import shutil
import subprocess
from contextlib import contextmanager

import numpy as np


def probe(path):
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise ValueError("Install FFmpeg and ffprobe and add both to PATH")
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "stream=width,height:frame=best_effort_timestamp_time,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    if result.stderr.strip():
        raise ValueError(
            "Decoder reported stream errors: "
            + result.stderr.decode(errors="replace")[:400]
        )
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise ValueError("No video stream")
    size = tuple(info["streams"][0][k] for k in ("width", "height"))
    frames = info.get("frames", [])
    if any((f.get("width"), f.get("height")) != size for f in frames):
        raise ValueError("Resolution changes inside the recording")
    t = np.array([float(f["best_effort_timestamp_time"]) for f in frames])
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Missing or non-monotone video timestamps")
    return size, t


@contextmanager
def decode(path, size, times):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-noautorotate",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    width, height = size

    def images():
        for i, t in enumerate(times):
            data = proc.stdout.read(width * height * 3)
            if len(data) != width * height * 3:
                raise ValueError(f"Truncated video at frame {i}")
            yield (
                i,
                float(t),
                np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3),
            )
        if proc.stdout.read(1) or proc.wait() != 0:
            raise ValueError("Decoded video differs from timestamp index")

    try:
        yield images()
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
