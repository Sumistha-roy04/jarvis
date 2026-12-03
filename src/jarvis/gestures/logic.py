"""The gesture brain: turns hand positions over time into actions.

The camera part (camera.py) tells us, about 15 times a second, where your hand
is and what shape it makes. This file decides what that *means*. It's pure
logic with no camera, so every rule can be tested with made-up hands.

Positions are fractions of the picture: x goes 0.0 (left) to 1.0 (right),
y goes 0.0 (top) to 1.0 (bottom). The picture is mirrored like a selfie, so
moving your hand to your right moves it right on screen too.

The rules:

- Wave (open palm, hand moving left-right-left)   -> "wake"
- Thumb up / thumb down, held                      -> "volume_up" / "volume_down" (repeats)
- Swipe with one finger pointing up, right / left  -> "next_track" / "previous_track"
- Fist held still for a moment                     -> "play_pause"
"""

from collections import deque
from dataclasses import dataclass

# MediaPipe's built-in gesture names (see camera.py).
OPEN_PALM = "Open_Palm"
FIST = "Closed_Fist"
POINTING = "Pointing_Up"
THUMB_UP = "Thumb_Up"
THUMB_DOWN = "Thumb_Down"

WAVE_WINDOW = 1.5  # seconds of movement we look at for a wave
WAVE_TURNS = 3  # left-right direction changes that make a wave
WAVE_MIN_STEP = 0.04  # ignore wobbles smaller than 4% of the picture
SWIPE_DISTANCE = 0.2  # a swipe crosses at least a fifth of the picture...
SWIPE_TIME = 0.7  # ...within 0.7 seconds
SWIPE_WOBBLE = 0.04  # small backwards jitter allowed during a swipe
THUMB_HOLD = 0.3  # hold a thumb up/down this long for the first volume step...
THUMB_REPEAT = 0.6  # ...then one more step this often while you keep holding it
FIST_HOLD = 1.0  # seconds to hold a fist
HAND_LOST = 0.5  # a fast hand blurs and vanishes for a frame or two; wait this long to forget it
COOLDOWN = 1.5  # after wake / swipe / fist, ignore new ones for a moment


@dataclass(frozen=True)
class Hand:
    """One camera frame's view of your hand."""

    gesture: str  # e.g. "Open_Palm", "Closed_Fist", "Pointing_Up", "None"
    x: float  # palm centre, 0 = left, 1 = right
    y: float  # palm centre, 0 = top, 1 = bottom


class GestureInterpreter:
    """Feed it one frame at a time; it returns an action name when a gesture completes."""

    def __init__(self) -> None:
        self._path: deque[tuple[float, float, str]] = deque()  # (time, x, gesture)
        self._quiet_until = 0.0
        self._thumb: tuple[str, float] | None = None  # (which thumb, when the next step is due)
        self._fist_since: float | None = None
        self._last_seen = 0.0

    def feed(self, hand: Hand | None, now: float) -> str | None:
        if hand is None:  # no hand in view
            self._thumb = None
            self._fist_since = None
            if now - self._last_seen > HAND_LOST:  # really gone, not just a blurry frame
                self._path.clear()
            return None
        self._last_seen = now

        if hand.gesture in (THUMB_UP, THUMB_DOWN):
            return self._thumb_volume(hand.gesture, now)  # while thumbing, nothing else counts
        self._thumb = None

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

    def _thumb_volume(self, gesture: str, now: float) -> str | None:
        """Thumb up = louder, thumb down = quieter. Keep holding to keep going."""
        if self._thumb is None or self._thumb[0] != gesture:
            self._thumb = (gesture, now + THUMB_HOLD)  # new thumb: wait a moment first
            return None
        if now < self._thumb[1]:
            return None
        self._thumb = (gesture, now + THUMB_REPEAT)
        return "volume_up" if gesture == THUMB_UP else "volume_down"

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

        A fast-moving hand is blurry, so mid-swipe the camera often names its shape
        wrongly or not at all. So: you must have shown a pointing finger at some
        point in the last moment, and then any frame that isn't an open palm or a
        fist counts as part of the swipe.
        """
        if all(g != POINTING for _, _, g in self._path):
            return None
        xs = [x for t, x, g in self._path if g not in (OPEN_PALM, FIST) and now - t <= SWIPE_TIME]
        if len(xs) < 2:
            return None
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
