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
from gestures import GestureStabilizer, classify  # noqa: E402
from overlay import StormOverlay  # noqa: E402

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


def test_image_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "overlay.png"
        args = main.parse_args(
            ["--image", str(TEST_IMAGE), "--output", str(output), "--no-display"]
        )
        rc = main.run_image(args)
        check("image pipeline exits cleanly", rc == 0)
        check("image pipeline wrote output", output.exists() and output.stat().st_size > 0)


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
    test_overlay()
    test_image_pipeline()
    test_video_pipeline()
    print(f"\n{_passed} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main_test())
