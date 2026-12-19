"""Fixed-view check against a reference image using spatially distributed ORB inliers."""

import base64

import numpy as np

from .video import decode


def describe(img):
    import cv2

    h, w = img.shape[:2]
    s = min(1.0, 800 / w)
    small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    points, des = cv2.ORB_create(nfeatures=1200).detectAndCompute(gray, None)
    if des is None:
        return [], np.empty((0, 32), np.uint8)
    return np.array([p.pt for p in points]) / s, des


def reference(img):
    pts, des = describe(img)
    if len(pts) < 40:
        raise ValueError("Too few stable image features in calibration frame")
    return dict(
        xy=np.round(pts, 1).tolist(), orb=base64.b64encode(des.tobytes()).decode()
    )


def compare(ref, img):
    import cv2

    base = np.array(ref["xy"], dtype=np.float32)
    desc = np.frombuffer(base64.b64decode(ref["orb"]), np.uint8).reshape(len(base), 32)
    pts, des = describe(img)
    if len(pts) < 30:
        return "insufficient_features"
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, des, k=2)
    good = [
        pair[0]
        for pair in matches
        if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance
    ]
    if len(good) < 24:
        return "view_unverified"
    a = base[[m.queryIdx for m in good]]
    b = np.asarray(pts, np.float32)[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None:
        return "view_unverified"
    loc = a[mask.ravel().astype(bool)]
    h, w = img.shape[:2]
    if len(loc) < 20 or cv2.contourArea(cv2.convexHull(loc)) / (w * h) < 0.12:
        return "view_unverified"
    test = np.float32(
        [[[w * x, h * y] for x in (0.2, 0.5, 0.8) for y in (0.2, 0.5, 0.8)]]
    )
    pred = cv2.perspectiveTransform(test, H)
    err = np.max(np.linalg.norm(pred - test, axis=-1))
    return "ok" if err <= max(3.0, 0.0028 * np.hypot(w, h)) else "camera_moved"


def verify(path, size, times, ref):
    checked = []
    with decode(path, size, times) as frames:
        for i, t, img in frames:
            if checked and t - checked[-1][0] < 0.5 and i != len(times) - 1:
                continue
            checked.append([t, compare(ref, img)])
    return checked


def segment_ok(checks, lo, hi):
    times = np.array([p[0] for p in checks])
    if not len(times) or lo < times[0] - 0.00001 or hi > times[-1] + 0.00001:
        return False
    start = max(0, np.searchsorted(times, lo, side="right") - 1)
    end = min(len(times) - 1, np.searchsorted(times, hi, side="left"))
    return all(p[1] == "ok" for p in checks[start : end + 1])
