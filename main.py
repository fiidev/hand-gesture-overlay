#!/usr/bin/env python3
"""Hand gesture detector with transparent overlays.

The default gesture (thumbs down) triggers a rain + storm-cloud overlay; the
two-hand heart gesture triggers floating hearts.

Usage:
    python main.py                          # webcam, mirrored preview
    python main.py --image assets/test_thumbs_down.jpg --output out.png
    python main.py --image assets/test_heart_hands.jpg --gesture love --hud
    python main.py --video clip.mp4 --no-display --record out.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from gestures import GestureStabilizer, classify_all
from overlay import DiscoOverlay, LoveOverlay, StormOverlay

ROOT = Path(__file__).resolve().parent

# In ``--gesture auto`` mode each recognized gesture drives its own overlay.
GESTURE_EFFECTS = {
    "dislike": "storm",
    "love": "love",
    "metal": "disco",
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect hand gestures and render transparent overlays "
                    "(storm for thumbs down, hearts for a two-hand heart).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="run on a still image")
    source.add_argument("--video", type=Path, help="run on a video file")
    source.add_argument(
        "--url",
        help="network stream URL, e.g. a phone camera app (MJPEG/RTSP)",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=Path, default=ROOT / "models/hand_landmarker.task")
    parser.add_argument("--gesture", default="auto",
                        help="gesture that triggers the overlay, or 'auto' "
                             "(dislike -> storm, love -> love)")
    parser.add_argument("--effect", choices=("auto", "storm", "love", "disco"), default="auto",
                        help="overlay style for an explicit --gesture; "
                             "auto follows the gesture")
    parser.add_argument("--hands", type=int, default=4,
                        help="max hands to track (more hands cost more CPU)")
    parser.add_argument("--min-confidence", type=float, default=0.4,
                        help="minimum hand detection/presence confidence")
    parser.add_argument("--hold", type=float, default=5.0,
                        help="keep an overlay visible this many seconds after its gesture ends")
    parser.add_argument("--output", type=Path, help="output image/video path")
    parser.add_argument("--record", type=Path, help="record the annotated stream to a video file")
    parser.add_argument("--display", dest="display", action="store_true", default=None,
                        help="show a preview window")
    parser.add_argument("--no-display", dest="display", action="store_false")
    parser.add_argument("--mirror", dest="mirror", action="store_true", default=None,
                        help="mirror the camera image")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.add_argument("--landmarks", action="store_true", help="draw the hand skeleton")
    parser.add_argument("--hud", action="store_true", help="draw the gesture/status text")
    parser.add_argument("--duration", type=float, default=None,
                        help="stop after N seconds (headless testing)")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="overlay strength for still images")
    parser.add_argument("--seed", type=int, default=7, help="rain/cloud animation seed")
    return parser.parse_args(argv)


def create_landmarker(model_path: Path, running_mode, num_hands: int = 2,
                      min_confidence: float = 0.4):
    if not model_path.exists():
        raise SystemExit(
            f"hand landmark model not found: {model_path}\n"
            "download it with:\n"
            "  curl -L -o models/hand_landmarker.task "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode,
        num_hands=max(1, int(num_hands)),
        min_hand_detection_confidence=float(min_confidence),
        min_hand_presence_confidence=float(min_confidence),
        min_tracking_confidence=float(min_confidence),
    )
    return vision.HandLandmarker.create_from_options(options)


def resolve_effect(args: argparse.Namespace, gesture: str | None = None) -> str:
    if args.effect != "auto":
        return args.effect
    if args.gesture == "auto":
        return GESTURE_EFFECTS.get(gesture, "storm")
    return GESTURE_EFFECTS.get(args.gesture, "storm")


def overlay_target(
    held: bool, now: float, hold_until: float, hold: float
) -> tuple[float, float]:
    """Overlay target with a hold window after the gesture stops.

    Returns ``(target, hold_until)``: the overlay stays at full strength for
    ``hold`` seconds after the last frame where the gesture was held.
    """
    if held:
        return 1.0, now + max(0.0, hold)
    if now < hold_until:
        return 1.0, hold_until
    return 0.0, hold_until


def is_triggered(args: argparse.Namespace, gesture: str | None) -> bool:
    if gesture is None:
        return False
    if args.gesture == "auto":
        return gesture in GESTURE_EFFECTS
    return gesture == args.gesture


def make_overlay(effect: str, width: int, height: int, seed: int,
                 strength_rate: float = 3.2):
    if effect == "love":
        return LoveOverlay(width, height, seed=seed, strength_rate=strength_rate)
    if effect == "disco":
        return DiscoOverlay(width, height, seed=seed, strength_rate=strength_rate)
    return StormOverlay(width, height, seed=seed, strength_rate=strength_rate)


def to_mp_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(rgb))


def draw_landmarks(frame: np.ndarray, landmarks) -> None:
    h, w = frame.shape[:2]
    points = [(int(p.x * w), int(p.y * h)) for p in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (110, 220, 170), 2, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(frame, (x, y), 3, (245, 245, 245), -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, gesture: str | None, strengths: dict[str, float],
             fps: float) -> None:
    label = gesture or "no gesture"
    active = "  ".join(
        f"{name} {value * 100:3.0f}%"
        for name, value in strengths.items()
        if value > 0.01
    )
    lines = [
        f"{label}   {active}".rstrip(),
        f"{fps:5.1f} fps",
    ]
    for i, text in enumerate(lines):
        y = 30 + i * 26
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (235, 235, 235), 1, cv2.LINE_AA)


def run_image(args: argparse.Namespace) -> int:
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"could not read image: {args.image}")

    landmarker = create_landmarker(
        args.model, vision.RunningMode.IMAGE, args.hands, args.min_confidence
    )
    try:
        result = landmarker.detect(mp.Image.create_from_file(str(args.image)))
    finally:
        landmarker.close()

    detected: list[str] = []
    if result.hand_landmarks:
        aspect = frame.shape[1] / frame.shape[0]
        detected = classify_all(result.hand_landmarks, aspect=aspect)
    gesture = " + ".join(detected) or None

    if args.gesture == "auto":
        primary = next((name for name in detected if name in GESTURE_EFFECTS), None)
        effect = resolve_effect(args, primary)
        triggered = primary is not None
    else:
        effect = resolve_effect(args, gesture)
        triggered = args.gesture in detected
    overlay = make_overlay(
        effect, frame.shape[1], frame.shape[0], args.seed, strength_rate=999.0
    )
    overlay.strength = args.strength if triggered else 0.0
    annotated = overlay.render(frame)

    if args.landmarks and result.hand_landmarks:
        for hand in result.hand_landmarks:
            draw_landmarks(annotated, hand)
    if args.hud:
        draw_hud(annotated, gesture, {effect: overlay.strength}, 0.0)

    output = args.output or (ROOT / "output" / f"{args.image.stem}_overlay.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), annotated)

    print(f"image      : {args.image}")
    print(f"hands      : {len(result.hand_landmarks)}")
    print(f"gestures   : {detected or 'none'}")
    print(f"effect     : {effect}")
    print(f"triggered  : {triggered} (target: {args.gesture})")
    print(f"output     : {output}")
    if args.display:
        cv2.imshow("gesture overlay", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_stream(args: argparse.Namespace) -> int:
    is_url = args.url is not None
    is_camera = args.video is None and not is_url
    mirror = args.mirror if args.mirror is not None else is_camera
    display = args.display if args.display is not None else is_camera

    if is_url:
        source = args.url
    elif is_camera:
        source = args.camera
    else:
        source = str(args.video)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"could not open video source: {source}")
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
    elif is_url:
        # keep latency low on network streams
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok, first = cap.read()
    if not ok:
        cap.release()
        if is_camera:
            raise SystemExit(
                f"kamera {source} terbuka tapi tidak mengirim frame.\n"
                "Biasanya ini masalah perangkat/driver, bukan aplikasi. Coba:\n"
                "  - tutup aplikasi lain yang memakai kamera (Zoom, browser, OBS)\n"
                "  - cabut/colok ulang kamera atau ganti port USB\n"
                "  - cek sakelar privasi kamera\n"
                "  - jalankan diagnosa:  .venv/bin/python camera_check.py\n"
                "Tanpa kamera, uji dengan file:\n"
                "  .venv/bin/python main.py --image assets/test_thumbs_down.jpg --hud --landmarks"
            )
        if is_url:
            raise SystemExit(
                f"stream {source} terbuka tapi tidak mengirim frame.\n"
                "Cek URL-nya, pastikan HP dan laptop di jaringan yang sama, dan\n"
                "aplikasi kamera di HP sedang menyala (mode MJPEG/RTSP).\n"
                "Contoh IP Webcam (Android): http://IP-HP:8080/video\n"
                "Uji dulu di browser: buka URL tersebut dari laptop."
            )
        raise SystemExit(f"no frames from source: {source}")
    height, width = first.shape[:2]

    landmarker = create_landmarker(
        args.model, vision.RunningMode.VIDEO, args.hands, args.min_confidence
    )
    if args.gesture == "auto":
        overlay_effects = dict(GESTURE_EFFECTS)
    else:
        overlay_effects = {args.gesture: resolve_effect(args)}
    overlays = {
        name: make_overlay(effect, width, height, args.seed)
        for name, effect in overlay_effects.items()
    }
    stabilizers = {
        name: GestureStabilizer(gesture=name) for name in overlay_effects
    }
    hold_until = {name: 0.0 for name in overlay_effects}

    writer = None
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = cv2.VideoWriter(
            str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height)
        )

    gesture_counts: Counter[str] = Counter()
    triggered_frames: Counter[str] = Counter()
    frames = hands = 0
    last_annotated = None
    start = time.monotonic()
    last = start
    frame = first
    timestamp = 0.0

    try:
        while True:
            now = time.monotonic()
            dt = now - last
            last = now
            if args.duration is not None and now - start >= args.duration:
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            mp_image = to_mp_image(frame)
            timestamp += max(dt, 1 / 60.0)
            result = landmarker.detect_for_video(mp_image, int(timestamp * 1000))

            detected: list[str] = []
            if result.hand_landmarks:
                hands += 1
                detected = classify_all(
                    result.hand_landmarks, aspect=width / height
                )
                for name in detected:
                    gesture_counts[name] += 1
            gesture = " + ".join(detected) or None

            annotated = frame
            for name, stabilizer in stabilizers.items():
                held = stabilizer.update(name if name in detected else None)
                # Only the disco overlay lingers after the gesture ends.
                hold = args.hold if overlay_effects[name] == "disco" else 0.0
                target, hold_until[name] = overlay_target(
                    held, now, hold_until[name], hold
                )
                overlay = overlays[name]
                overlay.update(dt, target)
                if overlay.strength > 0.001:
                    annotated = overlay.render(annotated)
                if overlay.strength > 0.5:
                    triggered_frames[name] += 1
            if annotated is frame:
                annotated = frame.copy()
            frames += 1

            if args.landmarks and result.hand_landmarks:
                for hand in result.hand_landmarks:
                    draw_landmarks(annotated, hand)
            if args.hud or display:
                elapsed = max(now - start, 1e-6)
                draw_hud(
                    annotated,
                    gesture,
                    {effect: overlays[name].strength
                     for name, effect in overlay_effects.items()},
                    frames / elapsed,
                )

            if writer is not None:
                writer.write(annotated)
            if display:
                cv2.imshow("gesture overlay", annotated)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            last_annotated = annotated
            ok, frame = cap.read()
            if not ok:
                break
    finally:
        cap.release()
        landmarker.close()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - start
    print(f"source         : {source}")
    print(f"frames         : {frames} in {elapsed:.2f}s ({frames / max(elapsed, 1e-6):.1f} fps)")
    print(f"hands detected : {hands}")
    print(f"gestures       : {dict(gesture_counts) or 'none'}")
    print(f"effects        : {overlay_effects}")
    print(f"effect frames  : {dict(triggered_frames) or 'none'}")
    if args.record:
        print(f"recorded       : {args.record}")
    if args.output and last_annotated is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), last_annotated)
        print(f"last frame     : {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.image is not None:
        return run_image(args)
    return run_stream(args)


if __name__ == "__main__":
    sys.exit(main())
