import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from volley.analysis import flight_evidence
from volley.camera import Camera, calibrate
from volley.cli import main
from volley.evaluate import score
from volley.flight import assess
from volley.io import read, write
from volley.jumps import event, proposals, reviewed
from volley.tracking import associate
from volley.video import decode, probe

EX = Path(__file__).resolve().parents[1] / "examples"


class System(unittest.TestCase):
    def setUp(self):
        self.camera = Camera.load(read(EX / "demo_camera.json"))
        self.rows = read(EX / "demo_tracks.json")["tracks"]

    def test_bad_calibration(self):
        d = read(EX / "demo_camera.json")
        d["T"][2] = -80
        with self.assertRaises(ValueError):
            Camera.load(d)
        with self.assertRaises(ValueError):
            Camera.load(read(EX / "demo_camera.json"), (1920, 1080))

    def test_held_out_calibration(self):
        d = read(EX / "demo_points.json")
        c = Camera.load(calibrate(d))
        self.assertLess(c.check_px, 0.01)
        d["pixels"][8][0] += 60
        with self.assertRaises(ValueError):
            calibrate(d)

    def test_roundtrip(self):
        c = self.camera
        xyz = [10, 4, 0]
        np.testing.assert_allclose(c.ground(c.project(xyz)), xyz, atol=1e-8)

    def test_radial_regression(self):
        r = assess(self.camera, self.rows[0]["rows"])
        self.assertEqual(r["status"], "withheld")
        self.assertIsNone(r["mean_kmh"])
        self.assertLess(r["sensitivity_kmh"][0], 52.23)
        self.assertGreater(r["sensitivity_kmh"][1], 52.23)

    def test_speed(self):
        rows = self.rows[1]["rows"]
        r = assess(self.camera, rows)
        self.assertEqual(r["status"], "estimated")
        self.assertAlmostEqual(r["mean_kmh"], 24.58, places=1)
        self.assertAlmostEqual(r["distance_m"] / 0.4 * 3.6, r["mean_kmh"], places=1)

    def test_bad_diameter(self):
        rows = np.array(self.rows[1]["rows"])
        rows[::2, 3] *= 2
        self.assertEqual(assess(self.camera, rows)["status"], "withheld")

    def test_stationary_and_gaps(self):
        rows = np.array(self.rows[0]["rows"])
        rows[:, 1:3] = 320
        self.assertFalse(flight_evidence(rows, self.camera))
        rows[8:, 0] += 0.4
        self.assertEqual(assess(self.camera, rows)["reason"], "time_coverage")

    def test_ambiguous_tracking(self):
        frames = [
            (0, [[100, 100, 10, 10, 0.9], [120, 100, 10, 10, 0.9]]),
            (0.033, [[110, 100, 10, 10, 0.9]]),
        ]
        tracks = associate(frames, (1280, 720))
        self.assertEqual([x.end for x in tracks[:2]], ["ambiguous_identity"] * 2)

    def test_contact_brackets(self):
        t = np.arange(100) / 30
        ev = event(t, 12, 30, 1, "reviewed_contacts")
        self.assertAlmostEqual(ev["flight_s"], 0.6)
        self.assertAlmostEqual(ev["height_cm"], 44.13, places=2)
        with self.assertRaises(ValueError):
            reviewed(t, [dict(track_id=1, off=12, land=30)] * 2)

    def test_no_jumps_on_empty_pose_signal(self):
        self.assertEqual(
            proposals(
                [[i, 100, 100, 60, 100] for i in range(40)], np.arange(40) / 30, 1
            ),
            [],
        )

    def test_accuracy_counts_rejections(self):
        ref = read(EX / "demo_intervals.json")
        f = [
            dict(track_id=1, start_s=0, end_s=0.4, status="withheld"),
            dict(track_id=2, start_s=0, end_s=0.4, status="estimated", mean_kmh=24.58),
        ]
        m = score(ref, f)["overall"]
        self.assertAlmostEqual(m["coverage"], 1 / 3)
        self.assertLess(m["mae_kmh"], 0.01)

    def test_failure_does_not_replace_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            args = ["ball", "--tracks", str(Path(d) / "missing"), "--out", str(out)]
            self.assertEqual(main(args), 1)
            self.assertEqual(read(out / "run.json")["status"], "failed")
            self.assertEqual(main(args), 1)

    @unittest.skipUnless(__import__("shutil").which("ffmpeg"), "FFmpeg unavailable")
    def test_video_path(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "clip.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=128x72:rate=30:duration=1",
                    "-c:v",
                    "mpeg4",
                    str(path),
                ],
                check=True,
            )
            small = Path(d) / "cut.mp4"
            self.assertEqual(
                main(["cut", str(path), str(small), "--start", ".2", "--end", ".7"]), 0
            )
            size, t = probe(small)
            with decode(small, size, t) as frames:
                self.assertEqual(len(list(frames)), 15)
            labels = Path(d) / "labels.json"
            write(labels, [dict(track_id="blue-7", off=4, land=12, player="Blue:7")])
            out = Path(d) / "jumps"
            self.assertEqual(
                main(["jumps", str(small), "--labels", str(labels), "--out", str(out)]),
                0,
            )
            self.assertEqual(read(out / "jumps.json")["players"]["Blue:7"]["jumps"], 1)


class Perturbations(unittest.TestCase):
    def test_import_wrong_time(self):
        from volley.cli import load_tracks

        doc = read(EX / "demo_tracks.json")
        doc["tracks"][1]["rows"][1][0] = 0
        with self.assertRaises(ValueError):
            load_tracks(doc)

    def test_gap_in_jump(self):
        t = np.arange(80) / 30
        t[20:] += 0.2
        with self.assertRaises(ValueError):
            event(t, 10, 30, "red.2", "reviewed_contacts")

    def test_gain(self):
        from volley.box_scale import estimate

        c = Camera.load(read(EX / "demo_camera.json"))
        xyz = np.array([[x, 3, 1] for x in range(3, 14)])
        b = c.diameter(xyz @ c.R.T + c.T, 0.209) * 1.1
        self.assertAlmostEqual(estimate(c, np.c_[xyz, b])["box_gain"], 1.1)

    def test_view_intervals(self):
        from volley.view import segment_ok

        checks = [[0, "ok"], [0.5, "ok"], [1, "camera_moved"], [1.5, "ok"]]
        self.assertTrue(segment_ok(checks, 0.05, 0.4))
        self.assertFalse(segment_ok(checks, 0.45, 0.6))
        self.assertFalse(segment_ok(checks, 1.51, 2.1))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("cv2"), "OpenCV optional"
    )
    def test_moved_camera(self):
        from volley.view import compare, reference

        rng = np.random.default_rng(16)
        img = rng.integers(0, 255, (480, 800, 3), np.uint8)
        ref = reference(img)
        self.assertEqual(compare(ref, img), "ok")
        self.assertEqual(compare(ref, np.roll(img, 25, axis=1)), "camera_moved")

    def test_truncated_video(self):
        import shutil

        if not shutil.which("ffprobe"):
            self.skipTest("ffprobe optional")
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "broken.mp4"
            bad.write_bytes(b"not video data")
            with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                probe(bad)

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("cv2")
        and __import__("shutil").which("ffmpeg"),
        "Video extras optional",
    )
    def test_from_pts_through_camera_check_to_3d(self):
        from volley.io import digest
        from volley.view import reference

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            video = EX / "detector_smoke.mp4"
            size, t = probe(video)
            with decode(video, size, t) as frames:
                first = next(frames)[2]
            # Test fixture only: observed synthetic pixels over real timestamps.
            # The image supplies a reference fingerprint, never a metric ground truth.
            camera = read(EX / "demo_camera.json")
            camera["references"] = {
                "video_sha256": digest(video),
                "view": reference(first),
            }
            write(root / "camera.json", camera)
            doc = read(EX / "demo_tracks.json")
            doc["source"] = {"video": digest(video)}
            write(root / "tracks.json", doc)
            self.assertEqual(
                main(
                    [
                        "ball",
                        "--tracks",
                        str(root / "tracks.json"),
                        "--view-video",
                        str(video),
                        "--camera",
                        str(root / "camera.json"),
                        "--intervals",
                        str(EX / "demo_intervals.json"),
                        "--out",
                        str(root / "out"),
                    ]
                ),
                0,
            )
            checks = read(root / "out/view_checks.json")
            self.assertEqual(checks[0][1], "ok")
            self.assertEqual(len(read(root / "out/flights.json")), 3)
            self.assertTrue(
                any(f["status"] == "estimated" for f in read(root / "out/flights.json"))
            )

    @unittest.skipUnless(__import__("shutil").which("ffmpeg"), "FFmpeg unavailable")
    def test_variable_pts_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "v.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=128x72:rate=30:duration=1",
                    "-vf",
                    "select='not(eq(mod(n,3),1))'",
                    "-vsync",
                    "vfr",
                    "-c:v",
                    "mpeg4",
                    str(v),
                ],
                check=True,
            )
            size, t = probe(v)
            self.assertGreater(np.ptp(np.diff(t)), 0.03)
            with decode(v, size, t) as frames:
                np.testing.assert_array_equal([r[1] for r in frames], t)

    def test_surveyed_planes_on_radial_flight(self):
        rows = read(EX / "demo_tracks.json")["tracks"][0]["rows"]
        camera = Camera.load(read(EX / "demo_camera.json"))
        anchors = read(EX / "demo_with_planes.json")[0]["anchors"]
        out = assess(camera, rows, anchors=anchors)
        self.assertAlmostEqual(out["mean_kmh"], 52.23, places=1)
        anchors[1]["pts"] = 4
        self.assertEqual(
            assess(camera, rows, anchors=anchors)["reason"], "invalid_reference_plane"
        )
