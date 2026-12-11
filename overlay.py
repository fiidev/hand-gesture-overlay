"""Transparent rain + storm-cloud overlay.

Everything is composited over the camera image: the overlay itself has no
background, only cloud alpha and rain streaks.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

ASSET_DIR = Path(__file__).resolve().parent / "assets"


def _load_rgba(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"could not read asset: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def _build_canopy(
    sprite: np.ndarray,
    width: int,
    height: int,
    margin: int,
    tint_bgr: tuple[int, int, int],
    fade_end: float,
    alpha_gain: float,
) -> np.ndarray:
    """Resize a cloud sprite into a wide, tinted, vertically faded canopy."""
    target_w = width + margin
    target_h = max(1, int(height * 0.72))
    resized = cv2.resize(sprite, (target_w, target_h), interpolation=cv2.INTER_AREA)

    color_src = resized[:, :, :3].astype(np.float32)
    alpha_src = resized[:, :, 3].astype(np.float32)

    luminance = color_src.mean(axis=2, keepdims=True) / 255.0
    tint = np.asarray(tint_bgr, dtype=np.float32)[None, None, :]
    color = np.clip(tint * (0.55 + 0.45 * luminance), 0, 255)

    canvas = np.zeros((height, target_w, 4), dtype=np.uint8)
    canvas[:target_h, :, :3] = color.astype(np.uint8)

    ys = np.arange(target_h, dtype=np.float32)[:, None]
    vertical = np.clip(1.0 - ys / (height * fade_end), 0.0, 1.0) ** 1.25
    alpha = np.clip(alpha_src * vertical * alpha_gain, 0, 255)
    canvas[:target_h, :, 3] = alpha.astype(np.uint8)
    return canvas


class StormOverlay:
    """Animated transparent storm overlay.

    ``update(dt, target)`` eases the storm strength towards ``target``
    (0 = clear, 1 = full storm). ``render(frame)`` composites clouds and rain
    over a BGR frame and returns a new frame.
    """

    def __init__(
        self,
        width: int,
        height: int,
        asset_dir: Path | str = ASSET_DIR,
        seed: int = 7,
        rain_drops: int = 520,
        strength_rate: float = 3.2,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.strength = 0.0
        self.strength_rate = float(strength_rate)
        self._rng = np.random.default_rng(seed)

        asset_dir = Path(asset_dir)
        self._margin = max(160, self.width // 4)
        storm = _load_rgba(asset_dir / "storm_layer.png")
        puffs = _load_rgba(asset_dir / "clouds.png")

        # Back layer: dense, dark, slow.
        self._canopy_back = _build_canopy(
            storm,
            self.width,
            self.height,
            self._margin,
            tint_bgr=(46, 42, 38),
            fade_end=0.58,
            alpha_gain=1.20,
        )
        # Front layer: lighter puff band, faster drift.
        self._canopy_front = _build_canopy(
            puffs,
            self.width,
            self.height,
            self._margin,
            tint_bgr=(78, 72, 66),
            fade_end=0.40,
            alpha_gain=1.75,
        )

        self._cloud_rows = max(1, int(self.height * 0.62))
        self._t = 0.0
        self._n = int(rain_drops)
        self._x = self._rng.uniform(0, self.width, self._n).astype(np.float32)
        self._y = self._rng.uniform(-self.height, self.height, self._n).astype(np.float32)
        self._z = self._rng.uniform(0.25, 1.0, self._n).astype(np.float32)
        self._speed = (520.0 + 900.0 * self._z).astype(np.float32)
        self._length = (10.0 + 34.0 * self._z).astype(np.float32)
        self._thickness = np.where(self._z > 0.55, 2, 1).astype(np.int32)
        self._brightness = (0.28 + 0.52 * self._z).astype(np.float32)

        self._rain_color = np.array([226, 222, 210], dtype=np.float32)  # BGR
        self._rain_layer = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self._rain_layer[:] = self._rain_color.astype(np.uint8)
        self._splashes: list[list[float]] = []

    # ------------------------------------------------------------------ update
    def update(self, dt: float, target: float) -> float:
        dt = max(0.0, min(float(dt), 0.12))
        target = max(0.0, min(float(target), 1.0))
        delta = target - self.strength
        step = self.strength_rate * dt
        if abs(delta) <= step:
            self.strength = target
        else:
            self.strength += math.copysign(step, delta)
        self._t += dt

        if self.strength <= 0.001:
            return self.strength

        # Rain falls faster than the clouds drift.
        scale = dt * (0.4 + 0.6 * self.strength)
        self._y += self._speed * scale
        self._x += 90.0 * self._z * scale

        too_low = self._y > self.height + 40
        if np.any(too_low):
            if len(self._splashes) < 70:
                for x in self._x[too_low][:4]:
                    self._splashes.append([float(x), float(self.height - 2), 0.0])
            self._y[too_low] = -20.0 - self._rng.uniform(0, 120, too_low.sum())
            self._x[too_low] = self._rng.uniform(0, self.width, too_low.sum())
        self._x[self._x > self.width + 20] -= self.width + 40
        self._x[self._x < -20] += self.width + 40

        for splash in self._splashes:
            splash[2] += dt
        self._splashes = [s for s in self._splashes if s[2] < 0.28]
        return self.strength

    # ------------------------------------------------------------------ render
    def render(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, "
                f"overlay is {self.width}x{self.height}"
            )
        if self.strength <= 0.001:
            return frame.copy()

        out = self._draw_clouds(frame)
        return self._draw_rain(out)

    def _draw_clouds(self, frame: np.ndarray) -> np.ndarray:
        layers = (
            (self._canopy_back, 0.80, 0.012, 0.0, 0.95),
            (self._canopy_front, 0.62, 0.021, math.pi, 1.00),
        )
        rows = self._cloud_rows
        out = frame.copy()
        for canopy, opacity, speed, phase, gain in layers:
            offset = int((0.5 + 0.5 * math.sin(self._t * speed * 6.0 + phase)) * self._margin)
            crop = canopy[:rows, offset : offset + self.width]
            alpha = crop[:, :, 3].astype(np.float32)
            alpha *= (opacity * gain * self.strength) / 255.0
            np.clip(alpha, 0.0, 1.0, out=alpha)
            color = np.ascontiguousarray(crop[:, :, :3])
            out[:rows] = cv2.blendLinear(out[:rows], color, 1.0 - alpha, alpha)
        return out

    def _draw_rain(self, frame: np.ndarray) -> np.ndarray:
        mask = np.zeros((self.height, self.width), dtype=np.float32)
        slant = 0.22
        for x, y, length, thickness, brightness in zip(
            self._x, self._y, self._length, self._thickness, self._brightness
        ):
            x1, y1 = int(x), int(y)
            x2 = int(x - length * slant)
            y2 = int(y - length)
            if y2 > self.height or y1 < 0:
                continue
            cv2.line(
                mask,
                (x2, y2),
                (x1, y1),
                float(brightness),
                int(thickness),
                cv2.LINE_AA,
            )

        for x, y, age in self._splashes:
            life = max(0.0, 1.0 - age / 0.28)
            half = int(2 + 8 * (1.0 - life))
            cv2.line(
                mask,
                (int(x) - half, int(y)),
                (int(x) + half, int(y)),
                0.35 * life,
                1,
                cv2.LINE_AA,
            )

        alpha = np.clip(mask, 0.0, 1.0)
        alpha *= self.strength * 0.90
        return cv2.blendLinear(frame, self._rain_layer, 1.0 - alpha, alpha)
