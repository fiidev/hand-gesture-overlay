"""End-to-end tests for the gesture detector and storm overlay.

Run with:
    .venv/bin/python tests/test_pipeline.py

No pytest required: each check raises AssertionError on failure.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main  # noqa: E402
from gestures import (  # noqa: E402
    GestureStabilizer,
    classify,
    classify_all,
    classify_hands,
    is_heart,
)
from overlay import DiscoOverlay, LoveOverlay, StormOverlay  # noqa: E402

TEST_IMAGE = ROOT / "assets/test_thumbs_down.jpg"
MODEL = ROOT / "models/hand_landmarker.task"

_passed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global _passed
    if not condition:
        raise AssertionError(f"{name} failed {detail}".strip())
    _passed += 1
    print(f"PASS  {name}")


@dataclass
class FakeLandmark:
    x: float
    y: float


def flip_vertical(landmarks):
    return [FakeLandmark(p.x, 1.0 - p.y) for p in landmarks]


def detect_image(path: Path):
    """Detect a hand in a still image with MediaPipe's HandLandmarker."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    try:
        result = landmarker.detect(mp.Image.create_from_file(str(path)))
    finally:
        landmarker.close()
    return result.hand_landmarks[0] if result.hand_landmarks else None


def test_gesture_classification() -> None:
    hand = detect_image(TEST_IMAGE)
    check("hand detected in test photo", hand is not None)
    frame = cv2.imread(str(TEST_IMAGE))
    aspect = frame.shape[1] / frame.shape[0]
    check("thumbs-down classified as dislike", classify(hand, aspect=aspect) == "dislike")
    check(
        "flipped hand classified as like",
        classify(flip_vertical(hand), aspect=aspect) == "like",
    )


def test_gesture_stabilizer() -> None:
    stab = GestureStabilizer(gesture="dislike", window=7, enter_votes=5, exit_votes=2)
    states = [stab.update("dislike") for _ in range(5)]
    check("stabilizer triggers after 5 votes", states == [False, False, False, False, True])
    check("stabilizer stays held", stab.update(None) is True)
    released = [stab.update(None) for _ in range(4)]
    check("stabilizer releases after enough misses", released[-1] is False)


def test_hold_window() -> None:
    target, until = main.overlay_target(True, 10.0, 0.0, 5.0)
    check("hold starts a 5s window", target == 1.0 and until == 15.0)
    target, until = main.overlay_target(False, 12.0, until, 5.0)
    check("overlay held after the gesture ends", target == 1.0 and until == 15.0)
    target, _ = main.overlay_target(False, 16.0, until, 5.0)
    check("overlay released after the hold", target == 0.0)


def make_hand(wrist, thumb_tip, index_tip, pinky_extended=False):
    """Synthetic 21-landmark hand with an extended thumb."""
    wx, wy = wrist
    tx, ty = thumb_tip
    ix, iy = index_tip
    pinky_tip = (wx + 0.12, wy - 0.20) if pinky_extended else (wx + 0.11, wy - 0.11)
    return [
        FakeLandmark(wx, wy),
        FakeLandmark(wx + (tx - wx) * 0.20, wy + (ty - wy) * 0.20),
        FakeLandmark(wx + (tx - wx) * 0.50, wy + (ty - wy) * 0.50),
        FakeLandmark(wx + (tx - wx) * 0.75, wy + (ty - wy) * 0.75),
        FakeLandmark(tx, ty),
        FakeLandmark(ix - 0.02, iy + 0.16),
        FakeLandmark(ix - 0.01, iy + 0.10),
        FakeLandmark(ix, iy + 0.05),
        FakeLandmark(ix, iy),
        FakeLandmark(wx + 0.02, wy - 0.16),
        FakeLandmark(wx + 0.02, wy - 0.21),
        FakeLandmark(wx + 0.02, wy - 0.24),
        FakeLandmark(wx + 0.02, wy - 0.18),
        FakeLandmark(wx + 0.06, wy - 0.13),
        FakeLandmark(wx + 0.07, wy - 0.17),
        FakeLandmark(wx + 0.07, wy - 0.19),
        FakeLandmark(wx + 0.07, wy - 0.14),
        FakeLandmark(wx + 0.10, wy - 0.10),
        FakeLandmark(wx + 0.11, wy - 0.13),
        FakeLandmark(wx + 0.11, wy - 0.15),
        FakeLandmark(*pinky_tip),
    ]


def test_two_hand_love() -> None:
    left = make_hand((0.36, 0.86), (0.49, 0.72), (0.49, 0.55))
    right = make_hand((0.64, 0.86), (0.51, 0.72), (0.51, 0.55))
    check("two hands forming a heart detected", is_heart(left, right))
    check("two-hand heart classified as love", classify_hands([left, right]) == "love")

    apart = make_hand((0.80, 0.86), (0.90, 0.72), (0.90, 0.55))
    check("separated hands are not a heart", not is_heart(left, apart))
    check("single hand never yields love", classify_hands([left]) != "love")

    horn_heart_l = make_hand((0.36, 0.86), (0.49, 0.72), (0.49, 0.55), pinky_extended=True)
    horn_heart_r = make_hand((0.64, 0.86), (0.51, 0.72), (0.51, 0.55), pinky_extended=True)
    check("heart pair does not also fire metal",
          classify_all([horn_heart_l, horn_heart_r]) == ["love"])


def test_overlay() -> None:
    width, height = 320, 240
    overlay = StormOverlay(width, height, strength_rate=999.0)
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    check("overlay is identity at strength 0", np.array_equal(overlay.render(frame), frame))

    overlay.strength = 1.0
    for _ in range(20):
        overlay.update(1 / 30, 1.0)
    out = overlay.render(frame)
    check("overlay preserves shape and dtype", out.shape == frame.shape and out.dtype == np.uint8)
    diff = np.abs(out.astype(np.int16) - frame.astype(np.int16))
    check("clouds darken the top band", diff[: height // 3].mean() > 2.0, f"({diff[: height // 3].mean():.2f})")
    check("rain affects the whole frame", diff.mean() > 1.0, f"({diff.mean():.2f})")


def test_metal_and_disco() -> None:
    hand = make_hand((0.5, 0.86), (0.62, 0.72), (0.62, 0.55), pinky_extended=True)
    check("horns classified as metal", classify(hand) == "metal")
    check("many hands collect listed poses", classify_all([hand, hand]) == ["metal"])
    plain = make_hand((0.5, 0.86), (0.62, 0.72), (0.62, 0.55))
    check("unlisted hand pose ignored", classify_all([plain]) == [])

    args = main.parse_args(["--image", str(TEST_IMAGE)])
    check("auto mode maps metal to disco", main.resolve_effect(args, "metal") == "disco")
    check("auto mode triggers metal", main.is_triggered(args, "metal"))

    width, height = 320, 240
    overlay = DiscoOverlay(width, height, strength_rate=999.0)
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    check("disco overlay is identity at strength 0",
          np.array_equal(overlay.render(frame), frame))

    overlay.strength = 1.0
    for _ in range(20):
        overlay.update(1 / 30, 1.0)
    out = overlay.render(frame)
    check("disco overlay preserves shape and dtype",
          out.shape == frame.shape and out.dtype == np.uint8)
    diff = np.abs(out.astype(np.int16) - frame.astype(np.int16))
    check("disco overlay draws light spots", diff.mean() > 1.0, f"({diff.mean():.2f})")
    check("disco overlay adds color", diff.max(axis=2).mean() > 3.0,
          f"({diff.max(axis=2).mean():.2f})")


def test_love_overlay() -> None:
    width, height = 320, 240
    overlay = LoveOverlay(width, height, strength_rate=999.0)
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    check("love overlay is identity at strength 0", np.array_equal(overlay.render(frame), frame))

    overlay.strength = 1.0
    for _ in range(20):
        overlay.update(1 / 30, 1.0)
    out = overlay.render(frame)
    check("love overlay preserves shape and dtype",
          out.shape == frame.shape and out.dtype == np.uint8)
    diff = np.abs(out.astype(np.int16) - frame.astype(np.int16))
    check("love overlay draws visible hearts", diff.mean() > 1.0, f"({diff.mean():.2f})")
    check("love overlay is pink (red channel rises)",
          out[:, :, 2].mean() > frame[:, :, 2].mean() + 1.0,
          f"({out[:, :, 2].mean():.1f} vs {frame[:, :, 2].mean():.1f})")

    args = main.parse_args(["--image", str(TEST_IMAGE), "--gesture", "love"])
    check("love gesture auto-selects love effect",
          main.resolve_effect(args, "love") == "love")
    args = main.parse_args(["--image", str(TEST_IMAGE), "--gesture", "dislike"])
    check("thumbs-down auto-selects storm effect",
          main.resolve_effect(args, "dislike") == "storm")
    args = main.parse_args(["--image", str(TEST_IMAGE)])
    check("auto mode maps love to love", main.resolve_effect(args, "love") == "love")
    check("auto mode maps dislike to storm",
          main.resolve_effect(args, "dislike") == "storm")
    check("auto mode only triggers mapped gestures",
          main.is_triggered(args, "love") and not main.is_triggered(args, "peace"))


def test_image_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "overlay.png"
        args = main.parse_args(
            ["--image", str(TEST_IMAGE), "--output", str(output), "--no-display"]
        )
        rc = main.run_image(args)
        check("image pipeline exits cleanly", rc == 0)
        check("image pipeline wrote output", output.exists() and output.stat().st_size > 0)


def test_love_image_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "love.png"
        args = main.parse_args(
            [
                "--image", str(ROOT / "assets/test_heart_hands.jpg"),
                "--gesture", "love",
                "--min-confidence", "0.2",
                "--output", str(output),
                "--no-display",
            ]
        )
        rc = main.run_image(args)
        check("love image pipeline exits cleanly", rc == 0)
        check("love image pipeline wrote output", output.exists() and output.stat().st_size > 0)


def test_video_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        width, height, frames = 320, 240, 24
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24, (width, height)
        )
        for i in range(frames):
            frame = np.full((height, width, 3), 40 + i, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        record = Path(tmp) / "output.mp4"
        args = main.parse_args(
            ["--video", str(video), "--no-display", "--record", str(record)]
        )
        rc = main.run_stream(args)
        check("video pipeline exits cleanly", rc == 0)
        check("video pipeline recorded output", record.exists() and record.stat().st_size > 0)


def main_test() -> int:
    print(f"root: {ROOT}\n")
    test_gesture_classification()
    test_gesture_stabilizer()
    test_hold_window()
    test_two_hand_love()
    test_metal_and_disco()
    test_overlay()
    test_love_overlay()
    test_image_pipeline()
    test_love_image_pipeline()
    test_video_pipeline()
    print(f"\n{_passed} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main_test())
