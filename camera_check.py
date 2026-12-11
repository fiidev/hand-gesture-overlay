#!/usr/bin/env python3
"""Diagnose webcam capture problems.

Run this if main.py says that the camera opened but delivered no frames:

    .venv/bin/python camera_check.py

Each failing camera attempt can block for ~10 seconds (the V4L2 read
timeout), so give it up to a minute.
"""

from __future__ import annotations

import cv2

MAX_INDEX = 3


def fourcc_name(value: int) -> str:
    return "".join(chr((int(value) >> (8 * i)) & 0xFF) for i in range(4)) or "?"


def describe(cap: cv2.VideoCapture) -> str:
    return (
        f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
        f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} fps "
        f"fourcc={fourcc_name(cap.get(cv2.CAP_PROP_FOURCC))}"
    )


def main() -> int:
    for index in range(MAX_INDEX):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            print(f"camera {index}: tidak bisa dibuka (skip)")
            cap.release()
            continue

        print(f"camera {index}: terbuka, format awal {describe(cap)}")
        for width, height in ((640, 480), (1280, 720)):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            print(f"  minta {width}x{height} -> {describe(cap)}")

        print(f"camera {index}: mencoba ambil frame (bisa menunggu ~10 detik)...")
        ok, frame = cap.read()
        if ok and frame is not None:
            print(f"camera {index}: BERHASIL, frame {frame.shape[1]}x{frame.shape[0]}")
            cv2.imwrite("camera_snapshot.png", frame)
            print("snapshot disimpan ke camera_snapshot.png")
            cap.release()
            return 0
        print(f"camera {index}: terbuka tapi TIDAK ADA frame")
        cap.release()

    print()
    print("Tidak ada kamera yang mengirim frame. Ini biasanya masalah perangkat/driver,")
    print("bukan aplikasi. Yang bisa dicoba:")
    print("  1. Tutup aplikasi lain yang memakai kamera (Zoom, browser, OBS, dll).")
    print("  2. Cabut dan colok ulang kamera, atau ganti port USB (hindari hub).")
    print("  3. Cek sakelar privasi / penutup kamera di laptop.")
    print("  4. Pastikan /dev/video0 milik kamera: ls -l /dev/video*")
    print("  5. Coba kamera yang sama di aplikasi lain (Cheese, browser, dll).")
    print()
    print("Tanpa kamera, aplikasi tetap bisa diuji dengan file:")
    print("  .venv/bin/python main.py --image assets/test_thumbs_down.jpg --hud --landmarks")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
