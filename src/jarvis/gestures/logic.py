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
- Peace sign (two fingers) held for a moment       -> "next_track"
- One finger pointing up, held for a moment        -> "previous_track"
- Fist (close your hand for a moment)             -> "play_pause"
- Open palm held still for a second ("stop!")      -> "skip_ad"
"""

from collections import deque
from dataclasses import dataclass

# MediaPipe's built-in gesture names (see camera.py).
OPEN_PALM = "Open_Palm"
FIST = "Closed_Fist"
POINTING = "Pointing_Up"
THUMB_UP = "Thumb_Up"
THUMB_DOWN = "Thumb_Down"
VICTORY = "Victory"  # the peace sign

WAVE_WINDOW = 1.5  # seconds of movement we look at for a wave
WAVE_TURNS = 4  # left-right direction changes that make a wave (2 full waves)
WAVE_MIN_STEP = 0.06  # ignore movements smaller than 6% of the picture
THUMB_HOLD = 0.3  # hold a thumb up/down this long for the first volume step...
THUMB_REPEAT = 0.6  # ...then one more step this often while you keep holding it
SIGN_HOLD = 0.6  # hold a sign this long so a hand passing through doesn't count
FIST_HOLD = 0.3  # a fist is quick: open your hand, close it, done
# Signs you hold still, and what each one does.
SIGNS = {FIST: "play_pause", VICTORY: "next_track", POINTING: "previous_track"}
PALM_HOLD = 1.0  # an open palm must be held a full second...
PALM_STILL = 0.06  # ...without moving more than this, so a wave never counts
HAND_LOST = 0.5  # a fast hand blurs and vanishes for a frame or two; wait this long to forget it
COOLDOWN = 1.5  # after wake or a sign, ignore new ones for a moment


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
        self._sign: tuple[str, float, float] | None = None  # (which sign, since when, where)
        self._last_seen = 0.0

    def feed(self, hand: Hand | None, now: float) -> str | None:
        if hand is None:  # no hand in view
            self._thumb = None
            self._sign = None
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
        action = self._wave() or self._held_sign(hand, now)
        if action:
            self._quiet_until = now + COOLDOWN
            self._path.clear()
            self._sign = None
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

    def _held_sign(self, hand: Hand, now: float) -> str | None:
        """A sign from SIGNS held for SIGN_HOLD seconds, or a still open palm for PALM_HOLD."""
        gesture = hand.gesture
        if gesture not in SIGNS and gesture != OPEN_PALM:
            self._sign = None
            return None
        moved = self._sign is not None and abs(hand.x - self._sign[2]) > PALM_STILL
        if self._sign is None or self._sign[0] != gesture or (gesture == OPEN_PALM and moved):
            self._sign = (gesture, now, hand.x)  # (re)start the clock
        held = now - self._sign[1]
        if gesture == OPEN_PALM:
            return "skip_ad" if held >= PALM_HOLD else None
        needed = FIST_HOLD if gesture == FIST else SIGN_HOLD
        return SIGNS[gesture] if held >= needed else None
