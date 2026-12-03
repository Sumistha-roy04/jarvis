"""Gesture brain tests: made-up hands, no camera."""

from collections.abc import Sequence

from jarvis.gestures.logic import FIST, OPEN_PALM, POINTING, GestureInterpreter, Hand

FPS = 15


def play(frames: Sequence[Hand | None], start: float = 0.0) -> list[str]:
    """Feed frames at 15 per second; return the actions that came out."""
    brain = GestureInterpreter()
    actions = []
    for i, hand in enumerate(frames):
        action = brain.feed(hand, start + i / FPS)
        if action:
            actions.append(action)
    return actions


def palm(x: float, y: float = 0.5) -> Hand:
    return Hand(OPEN_PALM, x, y, pinch=1.0)


def test_waving_an_open_palm_wakes_jarvis_once() -> None:
    xs = [0.4, 0.5, 0.6, 0.5, 0.4, 0.5, 0.6, 0.5, 0.4, 0.5, 0.6]
    assert play([palm(x) for x in xs]) == ["wake"]


def test_a_still_open_palm_does_nothing() -> None:
    assert play([palm(0.5 + (i % 2) * 0.01) for i in range(30)]) == []


def test_pinch_and_move_up_or_down_changes_volume() -> None:
    up = [Hand("None", 0.5, 0.8 - i * 0.015, pinch=0.1) for i in range(16)]  # 3 frames per step
    assert play(up) == ["volume_up"] * 5
    down = [Hand("None", 0.5, 0.3 + i * 0.015, pinch=0.1) for i in range(7)]
    assert play(down) == ["volume_down", "volume_down"]


def test_open_fingers_end_the_pinch() -> None:
    frames = [Hand("None", 0.5, 0.5, 0.1), Hand("None", 0.5, 0.5, 0.9)]
    frames += [Hand("None", 0.5, 0.2, 0.9)]  # big move, but not pinching any more
    assert play(frames) == []


def test_swipe_with_pointing_finger_skips_tracks() -> None:
    right = [Hand(POINTING, 0.2 + i * 0.06, 0.5, 1.0) for i in range(7)]
    assert play(right) == ["next_track"]
    left = [Hand(POINTING, 0.8 - i * 0.06, 0.5, 1.0) for i in range(7)]
    assert play(left) == ["previous_track"]


def test_slow_pointing_drift_is_not_a_swipe() -> None:
    drift = [Hand(POINTING, 0.2 + i * 0.01, 0.5, 1.0) for i in range(40)]
    assert play(drift) == []


def test_holding_a_fist_toggles_play_pause_once_per_cooldown() -> None:
    fist = [Hand(FIST, 0.5, 0.5, 1.0) for _ in range(30)]  # 2 seconds
    assert play(fist) == ["play_pause"]


def test_losing_the_hand_resets_a_gesture_in_progress() -> None:
    frames: list[Hand | None] = [Hand(FIST, 0.5, 0.5, 1.0) for _ in range(10)]
    frames += [None]
    frames += [Hand(FIST, 0.5, 0.5, 1.0) for _ in range(10)]
    assert play(frames) == []  # never held a full second in one go


# ----- reading MediaPipe's result -----


class Point:
    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y


class Category:
    category_name = "Open_Palm"


class FakeResult:
    def __init__(self, landmarks: list[list[Point]]) -> None:
        self.hand_landmarks = landmarks
        self.gestures = [[Category()]] if landmarks else []


def test_hand_from_result_measures_palm_and_pinch() -> None:
    from jarvis.gestures.camera import hand_from_result

    points = [Point(0.5, 0.5) for _ in range(21)]
    points[0] = Point(0.5, 0.8)  # wrist
    points[9] = Point(0.5, 0.6)  # middle knuckle: hand size 0.2
    points[4] = Point(0.45, 0.5)  # thumb tip
    points[8] = Point(0.47, 0.5)  # index tip: 0.02 apart -> pinch 0.1
    hand = hand_from_result(FakeResult([points]))
    assert hand is not None
    assert hand.gesture == "Open_Palm"
    assert (hand.x, hand.y) == (0.5, 0.6)
    assert abs(hand.pinch - 0.1) < 1e-6
    assert hand_from_result(FakeResult([])) is None


def test_blurry_frames_mid_swipe_still_count() -> None:
    shapes = [POINTING, "None", "None", POINTING, "None", "None"]
    swipe = [Hand(shape, 0.3 + i * 0.05, 0.5, 1.0) for i, shape in enumerate(shapes)]
    assert play(swipe) == ["next_track"]


def test_a_shaky_pinch_keeps_going() -> None:
    # Starts below 0.45, wobbles up to 0.55 (still under 0.6): one continuous pinch.
    gaps = [0.3, 0.55, 0.3, 0.55, 0.3, 0.55]
    frames = [Hand("None", 0.5, 0.5 - i * 0.015, pinch=g) for i, g in enumerate(gaps)]
    assert play(frames) == ["volume_up"]


def test_a_fist_is_never_a_pinch() -> None:
    fist = [Hand(FIST, 0.5, 0.8 - i * 0.03, pinch=0.2) for i in range(10)]
    assert "volume_up" not in play(fist)
