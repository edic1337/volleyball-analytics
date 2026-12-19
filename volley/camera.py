"""One fixed camera. World axes in metres, Z up. Pixel coordinates on decoded frames."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .io import array

CORNERS = np.array([[0, 0, 0], [18, 0, 0], [18, 9, 0], [0, 9, 0]])


@dataclass
class Camera:
    size: tuple
    K: np.ndarray
    R: np.ndarray
    T: np.ndarray
    radial: np.ndarray
    check_px: float

    @classmethod
    def load(cls, d, size=None):
        if d.get("schema") != "volley.camera.1":
            raise ValueError("Unsupported camera file. Recalibrate on this recording.")
        image = tuple(d["size"])
        if len(image) != 2 or any(type(n) is not int or n < 2 for n in image):
            raise ValueError("Invalid image dimensions")
        if size is not None and image != tuple(size):
            raise ValueError("Calibration and decoded video dimensions differ")
        K = array(d["K"], (3, 3), "K")
        R = array(d["R"], (3, 3), "R")
        T = array(d["T"], (3,), "T")
        if (
            min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or abs(K[1, 0]) + abs(K[0, 1]) > 1e-8
        ):
            raise ValueError("Unsupported camera intrinsics")
        if (
            not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
            or abs(np.linalg.det(R) - 1) > 1e-5
        ):
            raise ValueError("Invalid rotation")
        c = cls(
            image, K, R, T, array(d["radial"], (2,), "radial"), float(d["check_rms_px"])
        )
        if (CORNERS @ R.T + T)[:, 2].min() <= 0 or c.centre[2] <= 0:
            raise ValueError("Court behind camera or camera below ground")
        if not np.isfinite(c.check_px) or not 0 <= c.check_px <= max(
            2, 0.003 * np.hypot(*image)
        ):
            raise ValueError("Held-out calibration error too large")
        return c

    @property
    def centre(self):
        return -self.R.T @ self.T

    def project_camera(self, q):
        xy = q[..., :2] / q[..., 2, None]
        r2 = np.sum(xy**2, axis=-1, keepdims=True)
        return (
            xy
            * (1 + self.radial[0] * r2 + self.radial[1] * r2**2)
            * self.K.diagonal()[:2]
            + self.K[:2, 2]
        )

    def project(self, world):
        return self.project_camera(np.asarray(world) @ self.R.T + self.T)

    def ray(self, uv):
        target = (np.asarray(uv) - self.K[:2, 2]) / self.K.diagonal()[:2]
        xy = target.copy()
        for _ in range(15):
            r2 = np.dot(xy, xy)
            scale = 1 + self.radial[0] * r2 + self.radial[1] * r2 * r2
            if scale <= 0.2:
                raise ValueError("Invalid radial mapping")
            xy = target / scale
        ray = np.r_[xy, 1.0]
        if np.linalg.norm(self.project_camera(ray) - uv) > 0.1:
            raise ValueError("Cannot invert distortion at this pixel")
        return self.R.T @ ray

    def ground(self, uv):
        ray = self.ray(uv)
        if ray[2] >= -1e-4:
            raise ValueError("No visible floor intersection")
        return self.centre - ray * self.centre[2] / ray[2]

    def diameter(self, q, diameter_m):
        # First-order image of a small sphere: projected extent along each image axis.
        eps = 1e-4
        p = self.project_camera(q)
        jac = np.stack(
            [(self.project_camera(q + delta) - p) / eps for delta in np.eye(3) * eps],
            axis=-1,
        )
        return diameter_m * np.linalg.norm(jac, axis=-1).min(axis=-1)


def calibrate(d):
    # DLT initialization with fixed principal point; refine pose and optionally focal length.
    from scipy.linalg import rq

    w, h = d["size"]
    world = np.asarray(d["world"], float)
    uv = array(d["pixels"], (len(world), 2), "pixels")
    array(world, (len(world), 3), "world")
    if (uv < 0).any() or (uv >= [w, h]).any():
        raise ValueError("Reference point outside decoded image")
    held = np.asarray(d["check"], dtype=int)
    if (
        held.ndim != 1
        or len(np.unique(held)) != len(held)
        or len(held) < 2
        or np.any((held < 0) | (held >= len(world)))
    ):
        raise ValueError("Specify at least two distinct held-out check points")
    train = np.ones(len(world), bool)
    train[held] = False
    if (
        train.sum() < 7
        or np.linalg.matrix_rank(world[train] - world[train].mean(axis=0)) < 3
    ):
        raise ValueError("Need at least seven fit points including elevated references")
    if len(np.unique(world, axis=0)) != len(world) or len(np.unique(uv, axis=0)) != len(
        uv
    ):
        raise ValueError("Duplicate reference points")
    fixed = d.get("K")
    K = (
        np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]], float)
        if fixed is None
        else array(fixed, (3, 3), "K")
    )
    radial = array(d.get("radial", [0, 0]), (2,), "radial")
    # Normalize coordinates before SVD, denormalize before RQ.
    X = world[train]
    U = uv[train]

    def normalise(a):
        s = 1 / max(np.std(a, axis=0).mean(), 1e-10)
        H = np.diag([s] * a.shape[1] + [1.0])
        H[:-1, -1] = -s * a.mean(axis=0)
        return np.c_[a, np.ones(len(a))] @ H.T, H

    x, A = normalise(X)
    u, B = normalise(U)
    rows = []
    for p, (i, j, _) in zip(x, u):
        rows.extend([np.r_[p, 0 * p, -i * p], np.r_[0 * p, p, -j * p]])
    P = np.linalg.solve(B, np.linalg.svd(rows)[2][-1].reshape(3, 4)) @ A
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    intr, rot = rq(P[:, :3])
    signs = np.diag(np.where(np.diag(intr) < 0, -1.0, 1.0))
    intr = intr @ signs
    rot = signs @ rot
    x0 = np.r_[Rotation.from_matrix(rot).as_rotvec(), np.linalg.solve(intr, P[:, 3])]
    if fixed is None:
        x0 = np.r_[x0, np.log(np.clip(intr[0, 0] / intr[2, 2], w * 0.25, w * 10))]

    def model(params):
        k = K.copy()
        if fixed is None:
            k[0, 0] = k[1, 1] = np.exp(params[6])
        return Camera(
            (w, h),
            k,
            Rotation.from_rotvec(params[:3]).as_matrix(),
            params[3:6],
            radial,
            0.0,
        )

    def errors(params):
        return (model(params).project(X) - U).ravel()

    result = least_squares(errors, x0, loss="soft_l1", f_scale=2, max_nfev=1000)
    if not result.success:
        raise ValueError("Calibration optimization failed")
    c = model(result.x)
    err = np.linalg.norm(c.project(world) - uv, axis=1)
    limit = max(2.0, 0.003 * np.hypot(w, h))
    if (
        err.max() > 2 * limit
        or np.sqrt(np.mean(err[train] ** 2)) > limit
        or (world @ c.R.T + c.T)[:, 2].min() <= 0
    ):
        raise ValueError("Invalid references or reprojection error too large")
    doc = dict(
        schema="volley.camera.1",
        size=[w, h],
        K=c.K.tolist(),
        R=c.R.tolist(),
        T=c.T.tolist(),
        radial=radial.tolist(),
        check_rms_px=float(np.sqrt(np.mean(err[held] ** 2))),
        errors_px=err.tolist(),
        references=d,
    )
    Camera.load(doc)
    return doc
