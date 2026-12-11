"""Hand gesture classification from MediaPipe hand landmarks.

Landmark indices follow the MediaPipe hand topology:

    0 wrist
    1-4   thumb  (CMC, MCP, IP, TIP)
    5-8   index  (MCP, PIP, DIP, TIP)
    9-12  middle
    13-16 ring
    17-20 pinky  (MCP, PIP, DIP, TIP)

Coordinates are normalized image coordinates: x and y in [0, 1],
y grows downwards.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}


@dataclass(frozen=True)
class HandPose:
    """Boolean description of a hand pose."""

    thumb_extended: bool
    fingers_extended: tuple[bool, bool, bool, bool]  # index, middle, ring, pinky

    @property
    def extended_count(self) -> int:
        return sum(self.fingers_extended)


def _xy(landmark) -> tuple[float, float]:
    return float(landmark.x), float(landmark.y)


def _distance(a, b, aspect: float = 1.0) -> float:
    ax, ay = _xy(a)
    bx, by = _xy(b)
    # Landmarks are normalized by width and height separately. Scaling x by
    # the aspect ratio puts both axes into the same (height) unit.
    dx = (ax - bx) * aspect
    dy = ay - by
    return (dx * dx + dy * dy) ** 0.5


def palm_size(landmarks: Sequence, aspect: float = 1.0) -> float:
    """Wrist to middle-finger MCP: a stable scale reference for the hand."""
    size = _distance(landmarks[WRIST], landmarks[MIDDLE_MCP], aspect)
    return max(size, 1e-6)


def describe_pose(landmarks: Sequence, aspect: float = 1.0) -> HandPose:
    palm = palm_size(landmarks, aspect)
    wrist = landmarks[WRIST]

    # A finger counts as extended when its tip is clearly farther from the
    # wrist than its PIP joint (a curled finger folds the tip back in).
    extended = []
    for mcp, pip, tip in FINGERS.values():
        tip_reach = _distance(landmarks[tip], wrist, aspect)
        pip_reach = _distance(landmarks[pip], wrist, aspect)
        extended.append(tip_reach > pip_reach * 1.02)

    # The thumb is extended when it sticks out from the palm: the tip is
    # meaningfully farther from the wrist than the thumb MCP and the whole
    # thumb segment is long relative to the palm.
    thumb_tip_reach = _distance(landmarks[THUMB_TIP], wrist, aspect)
    thumb_mcp_reach = _distance(landmarks[THUMB_MCP], wrist, aspect)
    thumb_length = _distance(landmarks[THUMB_TIP], landmarks[THUMB_MCP], aspect)
    thumb_extended = (
        thumb_tip_reach > thumb_mcp_reach + 0.18 * palm
        and thumb_length > 0.45 * palm
    )

    return HandPose(thumb_extended=thumb_extended, fingers_extended=tuple(extended))


def is_heart(a: Sequence, b: Sequence, aspect: float = 1.0) -> bool:
    """Two hands forming a heart: index tips together above thumb tips.

    Both thumbs must be extended, the index tips and thumb tips must meet
    near each other, and the wrists must stay apart so a single hand folded
    onto itself does not count.
    """
    palm = 0.5 * (palm_size(a, aspect) + palm_size(b, aspect))
    index_gap = _distance(a[INDEX_TIP], b[INDEX_TIP], aspect) / palm
    thumb_gap = _distance(a[THUMB_TIP], b[THUMB_TIP], aspect) / palm
    wrist_gap = _distance(a[WRIST], b[WRIST], aspect) / palm
    index_y = 0.5 * (a[INDEX_TIP].y + b[INDEX_TIP].y)
    thumb_y = 0.5 * (a[THUMB_TIP].y + b[THUMB_TIP].y)

    pose_a = describe_pose(a, aspect)
    pose_b = describe_pose(b, aspect)
    return (
        pose_a.thumb_extended
        and pose_b.thumb_extended
        and index_gap < 0.85
        and thumb_gap < 0.85
        and wrist_gap > 1.25
        and index_y < thumb_y
    )


def classify_all(hands: Sequence[Sequence], aspect: float = 1.0) -> list[str]:
    """Every recognized gesture across all hands, deduplicated.

    Poses outside the known list are silently ignored. A pair of hands forming
    a heart contributes ``love`` before the single-hand gestures.
    """
    found: list[str] = []
    paired: set[int] = set()
    if len(hands) >= 2:
        for i in range(len(hands)):
            if i in paired:
                continue
            for j in range(i + 1, len(hands)):
                if j in paired:
                    continue
                if is_heart(hands[i], hands[j], aspect):
                    found.append("love")
                    paired.update((i, j))
                    break
    for index, hand in enumerate(hands):
        # Hands already forming a heart must not also fire a single-hand
        # gesture (a heart hand with the pinky out can look like horns).
        if index in paired:
            continue
        gesture = classify(hand, aspect)
        if gesture is not None:
            found.append(gesture)
    return list(dict.fromkeys(found))


def classify_hands(hands: Sequence[Sequence], aspect: float = 1.0) -> Optional[str]:
    """Classify a frame with any number of hands; first gesture or None.

    Two hands forming a heart win over the single-hand gestures; otherwise
    the first recognizable single-hand pose is returned.
    """
    found = classify_all(hands, aspect)
    return found[0] if found else None


def classify(landmarks: Sequence, aspect: float = 1.0) -> Optional[str]:
    """Return a gesture name, or None when the pose is not recognized.

    Recognized gestures: ``dislike``, ``like``, ``open_palm``, ``fist``,
    ``peace``, ``point``, ``metal``. Two-hand ``love`` is handled by
    :func:`classify_hands`.
    """
    pose = describe_pose(landmarks, aspect)
    count = pose.extended_count
    wrist = landmarks[WRIST]
    thumb_tip = landmarks[THUMB_TIP]
    thumb_points_down = thumb_tip.y > wrist.y

    # Horns: index and pinky up, middle and ring folded.
    if pose.fingers_extended == (True, False, False, True):
        return "metal"

    if pose.thumb_extended and count == 0:
        return "dislike" if thumb_points_down else "like"

    if pose.thumb_extended and count == 4:
        return "open_palm"

    if not pose.thumb_extended and count == 0:
        return "fist"

    if not pose.thumb_extended and pose.fingers_extended == (True, True, False, False):
        return "peace"

    if not pose.thumb_extended and pose.fingers_extended == (True, False, False, False):
        return "point"

    return None


class GestureStabilizer:
    """Debounce noisy per-frame gesture predictions with hysteresis.

    A gesture becomes active when it appears at least ``enter_votes`` times
    in the last ``window`` frames, and stays active until it appears fewer
    than ``exit_votes`` times.
    """

    def __init__(
        self,
        gesture: str = "dislike",
        window: int = 7,
        enter_votes: int = 5,
        exit_votes: int = 2,
    ) -> None:
        if exit_votes > enter_votes:
            raise ValueError("exit_votes must be <= enter_votes")
        self.gesture = gesture
        self.window = window
        self.enter_votes = enter_votes
        self.exit_votes = exit_votes
        self._history: deque[bool] = deque(maxlen=window)
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def update(self, gesture: Optional[str]) -> bool:
        self._history.append(gesture == self.gesture)
        votes = sum(self._history)
        if not self._active and votes >= self.enter_votes:
            self._active = True
        elif self._active and votes <= self.exit_votes:
            self._active = False
        return self._active

    def reset(self) -> None:
        self._history.clear()
        self._active = False


def most_common(gestures: Iterable[Optional[str]]) -> Optional[str]:
    """Small helper: most frequent non-None gesture."""
    counts: dict[str, int] = {}
    for gesture in gestures:
        if gesture is not None:
            counts[gesture] = counts.get(gesture, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)
