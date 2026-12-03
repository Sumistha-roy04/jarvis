"""The gesture brain: turns hand positions over time into actions.

The camera part (camera.py) tells us, about 15 times a second, where your hand
is and what shape it makes. This file decides what that *means*. It's pure
logic with no camera, so every rule can be tested with made-up hands.

Positions are fractions of the picture: x goes 0.0 (left) to 1.0 (right),
y goes 0.0 (top) to 1.0 (bottom). The picture is mirrored like a selfie, so
moving your hand to your right moves it right on screen too.

The rules:

- Wave (open palm, hand moving left-right-left)   -> "wake"
- Pinch (thumb + index together), move up / down   -> "volume_up" / "volume_down"
- Swipe with one finger pointing up, right / left  -> "next_track" / "previous_track"
- Fist held still for a moment                     -> "play_pause"
"""

from collections import deque
from dataclasses import dataclass

# MediaPipe's built-in gesture names (see camera.py).
OPEN_PALM = "Open_Palm"
FIST = "Closed_Fist"
POINTING = "Pointing_Up"
NO_SHAPE = "None"  # a hand is visible but MediaPipe can't name its shape

WAVE_WINDOW = 1.5  # seconds of movement we look at for a wave
WAVE_TURNS = 3  # left-right direction changes that make a wave
WAVE_MIN_STEP = 0.04  # ignore wobbles smaller than 4% of the picture
SWIPE_DISTANCE = 0.2  # a swipe crosses at least a fifth of the picture...
SWIPE_TIME = 0.7  # ...within 0.7 seconds
SWIPE_WOBBLE = 0.04  # small backwards jitter allowed during a swipe
PINCHED = 0.45  # thumb-index gap (relative to hand size) below this starts a pinch
UNPINCHED = 0.6  # ...and it only ends once the gap opens past this (no flicker)
VOLUME_STEP = 0.04  # move a pinched hand this far up or down for one volume step
FIST_HOLD = 1.0  # seconds to hold a fist
COOLDOWN = 1.5  # after wake / swipe / fist, ignore new ones for a moment


@dataclass(frozen=True)
class Hand:
    """One camera frame's view of your hand."""

    gesture: str  # e.g. "Open_Palm", "Closed_Fist", "Pointing_Up", "None"
    x: float  # palm centre, 0 = left, 1 = right
    y: float  # palm centre, 0 = top, 1 = bottom
    pinch: float  # thumb-tip to index-tip distance, divided by the hand's size


class GestureInterpreter:
    """Feed it one frame at a time; it returns an action name when a gesture completes."""

    def __init__(self) -> None:
        self._path: deque[tuple[float, float, str]] = deque()  # (time, x, gesture)
        self._quiet_until = 0.0
        self._pinch_anchor: float | None = None
        self._fist_since: float | None = None

    def feed(self, hand: Hand | None, now: float) -> str | None:
        if hand is None:  # no hand in view: forget everything in progress
            self._path.clear()
            self._pinch_anchor = None
            self._fist_since = None
            return None

        volume = self._pinch_volume(hand)
        if volume or self._pinch_anchor is not None:
            return volume  # while pinching, nothing else counts

        self._path.append((now, hand.x, hand.gesture))
        while self._path and now - self._path[0][0] > WAVE_WINDOW:
            self._path.popleft()

        if now < self._quiet_until:
            return None
        action = self._wave() or self._swipe(now) or self._fist(hand, now)
        if action:
            self._quiet_until = now + COOLDOWN
            self._path.clear()
            self._fist_since = None
        return action

    def _pinch_volume(self, hand: Hand) -> str | None:
        """While pinching, every VOLUME_STEP of vertical movement is one volume step.

        Two thresholds (PINCHED to start, UNPINCHED to stop) keep a shaky pinch from
        flickering on and off. A fist or pointing finger is never a pinch.
        """
        limit = PINCHED if self._pinch_anchor is None else UNPINCHED
        if hand.pinch >= limit or hand.gesture in (FIST, POINTING):
            self._pinch_anchor = None
            return None
        if self._pinch_anchor is None:
            self._pinch_anchor = hand.y
            self._path.clear()
            return None
        moved = self._pinch_anchor - hand.y  # positive = hand went up
        if abs(moved) < VOLUME_STEP:
            return None
        self._pinch_anchor = hand.y
        return "volume_up" if moved > 0 else "volume_down"

    def _wave(self) -> str | None:
        """Open palm, and the hand changed direction at least WAVE_TURNS times."""
        xs = [x for _, x, gesture in self._path if gesture == OPEN_PALM]
        turns, direction, anchor = 0, 0, xs[0] if xs else 0.0
        for x in xs[1:]:
            step = x - anchor
            if abs(step) < WAVE_MIN_STEP:
                continue
            new_direction = 1 if step > 0 else -1
            if direction and new_direction != direction:
                turns += 1
            direction, anchor = new_direction, x
        return "wake" if turns >= WAVE_TURNS else None

    def _swipe(self, now: float) -> str | None:
        """Pointing finger moved far, fast, in one direction.

        A fast-moving hand is blurry, so the camera often can't name its shape
        ("None") mid-swipe. Those frames count too, as long as at least one frame
        clearly showed a pointing finger.
        """
        recent = [
            (x, g) for t, x, g in self._path if g in (POINTING, NO_SHAPE) and now - t <= SWIPE_TIME
        ]
        if len(recent) < 2 or all(g != POINTING for _, g in recent):
            return None
        xs = [x for x, _ in recent]
        moved = xs[-1] - xs[0]
        one_way = all((b - a) * moved >= -SWIPE_WOBBLE for a, b in zip(xs, xs[1:], strict=False))
        if abs(moved) >= SWIPE_DISTANCE and one_way:
            return "next_track" if moved > 0 else "previous_track"
        return None

    def _fist(self, hand: Hand, now: float) -> str | None:
        if hand.gesture != FIST:
            self._fist_since = None
            return None
        if self._fist_since is None:
            self._fist_since = now
        return "play_pause" if now - self._fist_since >= FIST_HOLD else None
