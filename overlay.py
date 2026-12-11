"""Transparent overlays: storm (rain + clouds) and love (floating hearts).

Everything is composited over the camera image: the overlays have no
background, only sprite alpha and streaks.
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


def _heart_mask(size: int, supersample: int = 4) -> np.ndarray:
    """Anti-aliased heart silhouette from the classic parametric curve."""
    big = max(size * supersample, 32)
    t = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
    x = 16.0 * np.sin(t) ** 3
    y = -(13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t))
    x = (x + 17.0) / 34.0 * (big - 1)
    y = (y + 17.0) / 34.0 * (big - 1)
    mask = np.zeros((big, big), dtype=np.uint8)
    cv2.fillPoly(mask, [np.stack([x, y], axis=1).astype(np.int32)], 255)
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)


_HEART_PALETTES = (
    ((196, 150, 255), (110, 30, 220)),   # bubblegum pink
    ((170, 120, 255), (60, 20, 190)),    # hot magenta
    ((225, 190, 255), (150, 60, 240)),   # rose
)


def _heart_sprite(
    size: int,
    top_bgr: tuple[int, int, int] = (196, 150, 255),
    bottom_bgr: tuple[int, int, int] = (110, 30, 220),
) -> tuple[np.ndarray, np.ndarray]:
    """Return (color BGR, alpha) for one glowing heart sprite."""
    mask = _heart_mask(size).astype(np.float32) / 255.0
    rows = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    top = np.asarray(top_bgr, dtype=np.float32)[None, None, :]
    bottom = np.asarray(bottom_bgr, dtype=np.float32)[None, None, :]
    color = top * (1.0 - rows) + bottom * rows
    color = np.repeat(color, size, axis=1)

    # Specular highlight on the upper-left lobe makes the heart read as glossy.
    highlight = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        highlight,
        (int(size * 0.36), int(size * 0.30)),
        (max(2, int(size * 0.10)), max(1, int(size * 0.055))),
        -25.0,
        0.0,
        360.0,
        1.0,
        -1,
    )
    highlight = cv2.GaussianBlur(highlight, (0, 0), max(0.8, size * 0.05))
    highlight = np.clip(highlight * mask, 0.0, 0.9)
    color = color * (1.0 - highlight[..., None]) + 255.0 * highlight[..., None]

    halo = cv2.GaussianBlur(mask, (0, 0), max(1.0, size * 0.18))
    halo = np.clip(halo * 1.05, 0.0, 1.0)
    halo_color = np.asarray((235, 200, 255), dtype=np.float32)[None, None, :]
    color = color * mask[..., None] + halo_color * (1.0 - mask[..., None])
    alpha = np.clip(mask + halo * (1.0 - mask), 0.0, 1.0)
    return np.ascontiguousarray(color), alpha


def _star_alpha(size: int = 9) -> np.ndarray:
    alpha = np.zeros((size, size), dtype=np.float32)
    c = size // 2
    cv2.line(alpha, (c, 0), (c, size - 1), 1.0, 1)
    cv2.line(alpha, (0, c), (size - 1, c), 1.0, 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.1)
    return alpha / max(float(alpha.max()), 1e-6)


def _blit(
    frame: np.ndarray,
    color: np.ndarray,
    alpha: np.ndarray,
    cx: float,
    cy: float,
    opacity: float,
) -> None:
    """Alpha-composite a small sprite onto ``frame`` at (cx, cy), clipped."""
    if opacity <= 0.0:
        return
    h, w = alpha.shape
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1 = min(frame.shape[1], x0 + w)
    fy1 = min(frame.shape[0], y0 + h)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    sx0, sy0 = fx0 - x0, fy0 - y0
    sx1 = sx0 + (fx1 - fx0)
    sy1 = sy0 + (fy1 - fy0)
    a = alpha[sy0:sy1, sx0:sx1, None] * opacity
    c = color[sy0:sy1, sx0:sx1]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    roi *= 1.0 - a
    roi += c * a
    frame[fy0:fy1, fx0:fx1] = np.clip(roi, 0.0, 255.0).astype(np.uint8)


class LoveOverlay:
    """Animated transparent love overlay: layered glowing hearts and sparkles.

    Same interface as :class:`StormOverlay`: ``update(dt, target)`` eases the
    intensity and ``render(frame)`` composites over a BGR frame.
    """

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 11,
        hearts: int = 110,
        sparkles: int = 28,
        strength_rate: float = 3.0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.strength = 0.0
        self.strength_rate = float(strength_rate)
        self._rng = np.random.default_rng(seed)
        self._t = 0.0

        n = int(hearts)
        self._n = n
        self._x = self._rng.uniform(0, self.width, n).astype(np.float32)
        self._y = self._rng.uniform(0, self.height, n).astype(np.float32)
        self._z = self._rng.uniform(0.15, 1.0, n).astype(np.float32)
        self._phase = self._rng.uniform(0, 2 * math.pi, n).astype(np.float32)
        self._sway = self._rng.uniform(0.7, 1.9, n).astype(np.float32)
        self._rise = (20.0 + 82.0 * self._z).astype(np.float32)
        # Far hearts first so near ones land on top.
        self._order = np.argsort(self._z)

        self._size_keys = np.unique(np.linspace(9, 62, 14).astype(int))
        self._size_idx = np.clip(
            (self._z * (len(self._size_keys) - 1)).astype(int),
            0,
            len(self._size_keys) - 1,
        )
        self._palette = self._rng.integers(0, len(_HEART_PALETTES), n)
        self._sprite_cache: dict[tuple[int, int, bool], tuple[np.ndarray, np.ndarray]] = {}

        # Soft bloom behind everything, pulsing like a heartbeat.
        glow_size = max(64, int(min(self.width, self.height) * 1.15))
        radius = (glow_size - 1) / 2.0
        yy, xx = np.mgrid[0:glow_size, 0:glow_size].astype(np.float32)
        distance = np.sqrt((xx - radius) ** 2 + (yy - radius) ** 2) / radius
        self._glow_alpha = np.clip(1.0 - distance, 0.0, 1.0) ** 2.6
        self._glow_color = np.full((glow_size, glow_size, 3), (200, 150, 255), np.float32)

        m = int(sparkles)
        self._sparkle_x = self._rng.uniform(0, self.width, m).astype(np.float32)
        self._sparkle_y = self._rng.uniform(0, self.height, m).astype(np.float32)
        self._sparkle_phase = self._rng.uniform(0, 2 * math.pi, m).astype(np.float32)
        self._sparkle_speed = self._rng.uniform(1.4, 3.8, m).astype(np.float32)
        self._sparkle_alpha = _star_alpha()
        self._sparkle_color = np.full((9, 9, 3), (245, 225, 255), dtype=np.float32)

    def _sprite(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        size = int(self._size_keys[self._size_idx[i]])
        palette = int(self._palette[i])
        blurred = bool(self._z[i] < 0.42)
        key = (size, palette, blurred)
        sprite = self._sprite_cache.get(key)
        if sprite is None:
            color, alpha = _heart_sprite(size, *_HEART_PALETTES[palette])
            if blurred:
                sigma = max(1.0, size * 0.10)
                color = cv2.GaussianBlur(color, (0, 0), sigma)
                alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)
            sprite = (color, alpha)
            self._sprite_cache[key] = sprite
        return sprite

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

        scale = dt * (0.45 + 0.55 * self.strength)
        self._y -= self._rise * scale
        self._x += np.sin(self._t * self._sway + self._phase) * 10.0 * self._z * scale

        too_high = self._y < -70
        if np.any(too_high):
            self._y[too_high] = self.height + self._rng.uniform(10, 110, too_high.sum())
            self._x[too_high] = self._rng.uniform(0, self.width, too_high.sum())
        self._x[self._x > self.width + 30] -= self.width + 60
        self._x[self._x < -30] += self.width + 60
        return self.strength

    def render(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, "
                f"overlay is {self.width}x{self.height}"
            )
        if self.strength <= 0.001:
            return frame.copy()

        out = frame.copy()
        pulse = 1.0 + 0.10 * math.sin(self._t * 2.0 * math.pi * 1.15)
        _blit(
            out,
            self._glow_color,
            self._glow_alpha,
            self.width / 2.0,
            self.height / 2.0,
            0.16 * pulse * self.strength,
        )

        for i in self._order:
            i = int(i)
            color, alpha = self._sprite(i)
            z = float(self._z[i])
            sway = math.sin(self._t * float(self._sway[i]) + float(self._phase[i]))
            x = float(self._x[i]) + sway * (5.0 + 18.0 * z)
            y = float(self._y[i])
            opacity = (0.20 + 0.62 * z) * pulse * self.strength
            _blit(out, color, alpha, x, y, opacity)
            if z > 0.72:
                # soft trailing echo so the big hearts feel like they float
                _blit(out, color, alpha, x - sway * 4.0, y + 10.0 + 16.0 * z, opacity * 0.22)

        for x, y, phase, speed in zip(
            self._sparkle_x, self._sparkle_y, self._sparkle_phase, self._sparkle_speed
        ):
            twinkle = abs(math.sin(self._t * float(speed) + float(phase)))
            _blit(
                out,
                self._sparkle_color,
                self._sparkle_alpha,
                float(x),
                float(y),
                0.85 * twinkle * self.strength,
            )
        return out
def _spot_alpha(size: int, power: float = 2.0) -> np.ndarray:
    """Soft radial falloff used for the disco light spots."""
    radius = (size - 1) / 2.0
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    distance = np.sqrt((x - radius) ** 2 + (y - radius) ** 2) / max(radius, 1.0)
    return np.clip(1.0 - distance, 0.0, 1.0) ** power


def _blit_tint(
    frame: np.ndarray,
    alpha: np.ndarray,
    tint: tuple[int, int, int],
    cx: float,
    cy: float,
    opacity: float,
) -> None:
    """Additive-style alpha blend of a monochrome mask in one tint color."""
    if opacity <= 0.0:
        return
    h, w = alpha.shape
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1 = min(frame.shape[1], x0 + w)
    fy1 = min(frame.shape[0], y0 + h)
    if fx0 >= fx1 or fy0 >= fy1:
        return
    sx0, sy0 = fx0 - x0, fy0 - y0
    sx1 = sx0 + (fx1 - fx0)
    sy1 = sy0 + (fy1 - fy0)
    a = alpha[sy0:sy1, sx0:sx1] * opacity
    roi = frame[fy0:fy1, fx0:fx1]
    color = np.empty_like(roi)
    color[:] = tint
    # blendLinear runs the weighted sum in C++, much faster than numpy here.
    frame[fy0:fy1, fx0:fx1] = cv2.blendLinear(roi, color, 1.0 - a, a)


_DISCO_PALETTE = (
    (60, 200, 255),    # gold
    (210, 70, 255),    # magenta
    (255, 220, 90),    # cyan
    (255, 90, 190),    # violet
    (190, 90, 255),    # pink
    (120, 255, 170),   # mint
)

_LASER_COLORS = (
    (60, 255, 60),     # green
    (0, 230, 255),     # yellow
    (255, 80, 200),    # pink
    (255, 0, 255),     # magenta
    (255, 255, 0),     # cyan
    (0, 140, 255),     # orange
    (255, 255, 255),   # white
)


def _ellipse_alpha(width: int, height: int, power: float = 2.0) -> np.ndarray:
    """Soft elliptical falloff."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (x - (width - 1) / 2.0) / max(width / 2.0, 1.0)
    ny = (y - (height - 1) / 2.0) / max(height / 2.0, 1.0)
    return np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** power


def _crop_alpha(alpha: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    ys, xs = np.where(alpha > threshold)
    if len(ys) == 0:
        return alpha
    return np.ascontiguousarray(alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


class DiscoOverlay:
    """Animated transparent disco overlay.

    A faceted mirror ball sits near the top, colored light shafts sweep out of
    it, saturated spots orbit the frame, and a shimmering floor glow pulses on
    the beat. Same interface as :class:`StormOverlay`: ``update(dt, target)``
    eases the intensity and ``render(frame)`` composites over a BGR frame.
    """

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 5,
        spots: int = 12,
        beams: int = 16,
        sparkles: int = 48,
        fireflies: int = 46,
        strength_rate: float = 3.4,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.strength = 0.0
        self.strength_rate = float(strength_rate)
        self._rng = np.random.default_rng(seed)
        self._t = 0.0

        # --- orbiting light spots -------------------------------------------
        n = int(spots)
        self._n = n
        self._hue = self._rng.uniform(0, 180, n).astype(np.float32)
        self._speed = self._rng.uniform(0.35, 1.1, n).astype(np.float32)
        self._speed *= self._rng.choice([-1.0, 1.0], n).astype(np.float32)
        self._phase = self._rng.uniform(0, 2 * math.pi, n).astype(np.float32)
        self._radius_x = self._rng.uniform(0.18, 0.48, n).astype(np.float32)
        self._radius_y = self._rng.uniform(0.14, 0.42, n).astype(np.float32)
        base = max(80, int(min(self.width, self.height) * 0.48))
        self._alpha = {
            scale: _spot_alpha(max(24, int(base * scale)))
            for scale in (0.55, 0.8, 1.0)
        }
        self._spot_scale = self._rng.choice([0.55, 0.8, 1.0], n)
        self._color_cache: dict[int, tuple[int, int, int]] = {}

        # --- mirror ball ----------------------------------------------------
        self._ball_r = max(24, int(min(self.width, self.height) * 0.085))
        radius = self._ball_r
        size = 2 * radius + 1
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        yy -= radius
        xx -= radius
        distance = np.sqrt(xx * xx + yy * yy)
        norm = distance / max(radius, 1)
        self._ball_mask = np.clip((1.0 - norm) * radius / 1.6, 0.0, 1.0)
        v = np.clip(yy / radius, -1.0, 1.0)
        u = np.clip(xx / radius, -1.0, 1.0)
        sphere = np.sqrt(np.clip(1.0 - u * u - v * v, 0.0, 1.0))
        lon = np.arctan2(u, sphere + 1e-3)
        lat = np.arcsin(v)
        self._facet_row = np.clip(((lat / np.pi + 0.5) * 9).astype(int), 0, 8)
        self._facet_col = np.clip(((lon / np.pi + 0.5) * 14).astype(int), 0, 13)
        self._facet_value = self._rng.uniform(0.45, 1.30, (9, 14)).astype(np.float32)
        self._facet_hue = self._rng.uniform(0, 180, (9, 14)).astype(np.float32)
        self._ball_shade = np.clip(sphere * 0.85 + 0.15, 0.0, 1.0)
        self._ball_x = self.width / 2.0
        self._ball_y = float(radius + 8)
        self._hsv_table = np.array(
            [
                cv2.cvtColor(np.uint8([[[h, 215, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
                for h in range(180)
            ],
            dtype=np.float32,
        )
        glints = self._rng.uniform(0, 1, (7, 2))
        self._glint_dx = (glints[:, 0] * 2 - 1) * radius * 0.75
        self._glint_dy = (glints[:, 1] * 2 - 1) * radius * 0.75
        self._glint_phase = self._rng.uniform(0, 2 * math.pi, 7).astype(np.float32)
        self._glint_alpha = _star_alpha(13)
        self._glint_color = np.full((13, 13, 3), (250, 250, 250), dtype=np.float32)

        # --- light shafts ---------------------------------------------------
        self._beam_len = max(120, int(min(self.width, self.height) * 0.46))
        beam_base = _ellipse_alpha(
            self._beam_len, max(16, int(self._beam_len * 0.16)), power=1.7
        )
        canvas = self._beam_len
        padded = np.zeros((canvas, canvas), dtype=np.float32)
        bh, bw = beam_base.shape
        oy = (canvas - bh) // 2
        ox = (canvas - bw) // 2
        padded[oy:oy + bh, ox:ox + bw] = beam_base
        self._beam_alphas: dict[int, np.ndarray] = {}
        for deg in range(0, 180, 15):
            matrix = cv2.getRotationMatrix2D((canvas / 2, canvas / 2), deg, 1.0)
            rotated = cv2.warpAffine(
                padded, matrix, (canvas, canvas), flags=cv2.INTER_LINEAR
            )
            self._beam_alphas[deg] = _crop_alpha(rotated)
        self._beam_count = int(beams)

        # --- laser fan --------------------------------------------------------
        self._laser_n = max(8, int(beams))
        self._laser_anchors = np.array(
            [
                (self.width * 0.5, self.height * 0.16),
                (-0.05 * self.width, self.height * 0.60),
                (1.05 * self.width, self.height * 0.60),
            ],
            dtype=np.float32,
        )
        self._laser_anchor = self._rng.integers(0, 3, self._laser_n)
        self._laser_angle = self._rng.uniform(
            0, 2 * math.pi, self._laser_n
        ).astype(np.float32)
        self._laser_speed = self._rng.uniform(
            0.25, 0.9, self._laser_n
        ).astype(np.float32)
        self._laser_speed *= self._rng.choice(
            [-1.0, 1.0], self._laser_n
        ).astype(np.float32)
        self._laser_len = max(self.width, self.height) * 1.2
        self._laser_width = self._rng.uniform(
            30.0, 60.0, self._laser_n
        ).astype(np.float32)
        self._laser_colors = np.array(_LASER_COLORS, dtype=np.uint8)
        self._laser_mask = np.zeros(
            (max(1, self.height // 2), max(1, self.width // 2)), np.float32
        )
        self._laser_color_layer = np.zeros(
            (max(1, self.height // 2), max(1, self.width // 2), 3), np.float32
        )

        # --- floor shimmer ---------------------------------------------------
        self._floor_alpha = _ellipse_alpha(
            self.width, max(40, int(self.height * 0.38)), power=2.2
        )

        # --- sparkles ---------------------------------------------------------
        m = int(sparkles)
        self._sparkle_x = self._rng.uniform(0, self.width, m).astype(np.float32)
        self._sparkle_y = self._rng.uniform(0, self.height, m).astype(np.float32)
        self._sparkle_phase = self._rng.uniform(0, 2 * math.pi, m).astype(np.float32)
        self._sparkle_speed = self._rng.uniform(2.0, 5.0, m).astype(np.float32)
        self._sparkle_alpha = _star_alpha()
        self._sparkle_color = np.full((9, 9, 3), (250, 250, 250), dtype=np.float32)

        # Warm wandering fireflies.
        f = int(fireflies)
        self._fire_n = f
        self._fire_x = self._rng.uniform(0, self.width, f).astype(np.float32)
        self._fire_y = self._rng.uniform(0, self.height, f).astype(np.float32)
        self._fire_phase = self._rng.uniform(0, 2 * math.pi, f).astype(np.float32)
        self._fire_speed = self._rng.uniform(0.5, 1.7, f).astype(np.float32)
        self._fire_drift = self._rng.uniform(6.0, 24.0, f).astype(np.float32)
        self._fire_alpha = _star_alpha(7)
        self._fire_color = np.full((7, 7, 3), (110, 255, 210), dtype=np.float32)

    def _color(self, hue: float) -> tuple[int, int, int]:
        key = int(hue) % 180
        color = self._color_cache.get(key)
        if color is None:
            pixel = np.uint8([[[key, 210, 255]]])
            b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
            color = (int(b), int(g), int(r))
            self._color_cache[key] = color
        return color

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
        return self.strength

    def render(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, "
                f"overlay is {self.width}x{self.height}"
            )
        if self.strength <= 0.001:
            return frame.copy()

        out = frame.copy()
        t = self._t
        pulse = abs(math.sin(t * math.pi * 1.9))
        beat = 0.5 + 0.5 * pulse
        flash = pulse ** 6
        palette = _DISCO_PALETTE

        # Shimmering floor glow.
        _blit_tint(
            out,
            self._floor_alpha,
            palette[int(t * 1.5) % len(palette)],
            self.width / 2.0,
            self.height * 0.98,
            0.22 * beat * self.strength,
        )

        # Light shafts radiating from the ball, half sweeping each way.
        for k in range(self._beam_count):
            spin = 0.55 if k % 2 == 0 else -0.40
            theta = (k * math.pi / max(self._beam_count, 1) + t * spin) % math.pi
            deg = int(round(math.degrees(theta) / 15.0)) * 15 % 180
            alpha = self._beam_alphas[deg]
            reach = self._beam_len * (0.26 + 0.10 * ((k * 7) % 5) / 4.0)
            cx = self._ball_x + math.cos(theta) * reach
            cy = self._ball_y + math.sin(theta) * reach
            _blit_tint(
                out,
                alpha,
                palette[(k * 2 + int(t * 3.0)) % len(palette)],
                cx,
                cy,
                (0.26 + 0.30 * flash) * self.strength,
            )

        # Orbiting spots.
        for i in range(self._n):
            angle = t * float(self._speed[i]) + float(self._phase[i])
            cx = self.width * 0.5 + math.cos(angle) * float(self._radius_x[i]) * self.width
            cy = self.height * 0.5 + math.sin(angle * 1.35) * float(self._radius_y[i]) * self.height
            pulse = 0.55 + 0.45 * abs(math.sin(t * 2.1 + float(self._phase[i])))
            hue = (float(self._hue[i]) + t * 34.0) % 180.0
            _blit_tint(
                out,
                self._alpha[float(self._spot_scale[i])],
                self._color(hue),
                cx,
                cy,
                0.72 * pulse * self.strength,
            )

        # Laser fan: additive colored bloom plus crisp cores.
        mask = self._laser_mask
        color_layer = self._laser_color_layer
        mask[:] = 0.0
        color_layer[:] = 0.0
        segments = []
        for i in range(self._laser_n):
            ax, ay = self._laser_anchors[int(self._laser_anchor[i])]
            theta = float(self._laser_angle[i]) + t * float(self._laser_speed[i])
            dx, dy = math.cos(theta), math.sin(theta)
            p1 = (
                int(ax - dx * self._laser_len * 0.15),
                int(ay - dy * self._laser_len * 0.15),
            )
            p2 = (
                int(ax + dx * self._laser_len * 0.85),
                int(ay + dy * self._laser_len * 0.85),
            )
            color = tuple(
                float(c) for c in self._laser_colors[i % len(self._laser_colors)]
            )
            segments.append((p1, p2, i))
            half_start = (p1[0] // 2, p1[1] // 2)
            half_end = (p2[0] // 2, p2[1] // 2)
            # Chromatic fringe: a parallel line in a neighboring hue, like
            # light splitting as it bends.
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = max(1.0, math.hypot(dx, dy))
            # Laser width is configured in full-res pixels: 30-60.
            thick = max(3, int(self._laser_width[i] / 2))
            ox = int(-dy / length * thick * 0.3)
            oy = int(dx / length * thick * 0.3)
            fringe = tuple(
                float(c) for c in self._laser_colors[(i + 2) % len(self._laser_colors)]
            )
            cv2.line(
                color_layer,
                (half_start[0] + ox, half_start[1] + oy),
                (half_end[0] + ox, half_end[1] + oy),
                fringe,
                max(3, int(thick * 0.6)),
                cv2.LINE_AA,
            )
            # Wide diffuse halo + bright core.
            cv2.line(mask, half_start, half_end, 0.35, thick, cv2.LINE_AA)
            cv2.line(mask, half_start, half_end, 1.0, max(2, thick // 5), cv2.LINE_AA)
            cv2.line(color_layer, half_start, half_end,
                     tuple(c * 0.32 for c in color), thick, cv2.LINE_AA)
            cv2.line(color_layer, half_start, half_end, color,
                     max(2, thick // 5), cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), 5.0)
        color_layer = cv2.GaussianBlur(color_layer, (0, 0), 5.0)
        gain = (0.75 + 0.6 * flash) * self.strength
        glow = color_layer * (mask * gain)[..., None]
        glow = cv2.resize(glow, (self.width, self.height))
        np.clip(glow, 0.0, 255.0, out=glow)
        out = cv2.add(out, glow.astype(np.uint8))
        for p1, p2, i in segments:
            color = tuple(int(c) for c in self._laser_colors[i % len(self._laser_colors)])
            hot = tuple(min(255, int(c * 0.5 + 128)) for c in color)
            cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)
            cv2.line(out, p1, p2, hot, 1, cv2.LINE_AA)

        # Mirror ball: rotating facet reflections plus a specular highlight.
        shift = int(t * 9) % 14
        values = np.roll(self._facet_value, shift, axis=1)[
            self._facet_row, self._facet_col
        ]
        hues = np.roll(self._facet_hue, shift, axis=1)[
            self._facet_row, self._facet_col
        ]
        colors = self._hsv_table[hues.astype(int) % 180]
        brightness = values * self._ball_shade
        ball_color = np.clip(colors * brightness[..., None], 0.0, 255.0)
        _blit(
            out,
            np.ascontiguousarray(ball_color),
            self._ball_mask * 0.92,
            self._ball_x,
            self._ball_y,
            self.strength,
        )

        # Twinkling glints on the ball.
        for dx, dy, phase in zip(self._glint_dx, self._glint_dy, self._glint_phase):
            twinkle = abs(math.sin(t * 3.2 + float(phase)))
            _blit(
                out,
                self._glint_color,
                self._glint_alpha,
                self._ball_x + float(dx),
                self._ball_y + float(dy),
                0.95 * twinkle * self.strength,
            )

        # Warm fireflies wandering through the party.
        for i in range(self._fire_n):
            phase = float(self._fire_phase[i])
            speed = float(self._fire_speed[i])
            drift = float(self._fire_drift[i])
            x = float(self._fire_x[i]) + math.sin(t * speed + phase) * drift
            y = float(self._fire_y[i]) + math.cos(t * speed * 0.7 + phase) * drift * 0.6
            twinkle = 0.35 + 0.65 * abs(math.sin(t * speed * 2.3 + phase))
            _blit(
                out,
                self._fire_color,
                self._fire_alpha,
                x,
                y,
                0.85 * twinkle * self.strength,
            )

        # Loose sparkles.
        for x, y, phase, speed in zip(
            self._sparkle_x, self._sparkle_y, self._sparkle_phase, self._sparkle_speed
        ):
            twinkle = abs(math.sin(t * float(speed) + float(phase)))
            _blit(
                out,
                self._sparkle_color,
                self._sparkle_alpha,
                float(x),
                float(y),
                0.9 * twinkle * self.strength,
            )
        return out
