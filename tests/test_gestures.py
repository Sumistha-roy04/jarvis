"""Gesture brain tests: made-up hands, no camera."""

from collections.abc import Sequence

from jarvis.gestures.logic import (
    FIST,
    OPEN_PALM,
    POINTING,
    THUMB_DOWN,
    THUMB_UP,
    VICTORY,
    GestureInterpreter,
    Hand,
)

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
    return Hand(OPEN_PALM, x, y)


def test_waving_an_open_palm_wakes_jarvis_once() -> None:
    xs = [0.4, 0.5, 0.6, 0.5, 0.4, 0.5, 0.6, 0.5, 0.4, 0.5, 0.6]
    assert play([palm(x) for x in xs]) == ["wake"]


def test_a_still_open_palm_is_not_a_wave() -> None:
    assert "wake" not in play([palm(0.5 + (i % 2) * 0.01) for i in range(30)])


def test_holding_a_fist_toggles_play_pause_once_per_cooldown() -> None:
    fist = [Hand(FIST, 0.5, 0.5) for _ in range(30)]  # 2 seconds
    assert play(fist) == ["play_pause"]


def test_losing_the_hand_resets_a_gesture_in_progress() -> None:
    frames: list[Hand | None] = [Hand(VICTORY, 0.5, 0.5) for _ in range(8)]
    frames += [None]
    frames += [Hand(VICTORY, 0.5, 0.5) for _ in range(8)]
    assert play(frames) == []  # never held the sign long enough in one go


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


def test_hand_from_result_reads_shape_and_palm() -> None:
    from jarvis.gestures.camera import hand_from_result

    points = [Point(0.5, 0.5) for _ in range(21)]
    points[9] = Point(0.5, 0.6)  # middle knuckle = palm centre
    hand = hand_from_result(FakeResult([points]))
    assert hand is not None
    assert hand.gesture == "Open_Palm"
    assert (hand.x, hand.y) == (0.5, 0.6)
    assert hand_from_result(FakeResult([])) is None


def test_holding_a_thumb_up_turns_the_volume_up_and_keeps_going() -> None:
    held = [Hand(THUMB_UP, 0.5, 0.5) for _ in range(30)]  # 2 seconds
    assert play(held) == ["volume_up"] * 3  # at 0.3 s, 0.9 s, 1.5 s


def test_thumb_down_turns_the_volume_down() -> None:
    held = [Hand(THUMB_DOWN, 0.5, 0.5) for _ in range(10)]
    assert play(held) == ["volume_down"]


def test_a_quick_thumb_flash_does_nothing() -> None:
    frames = [Hand(THUMB_UP, 0.5, 0.5) for _ in range(3)] + [palm(0.5)] * 5
    assert play(frames) == []


def test_peace_sign_skips_to_the_next_track() -> None:
    held = [Hand(VICTORY, 0.5, 0.5) for _ in range(15)]  # 1 second
    assert play(held) == ["next_track"]


def test_one_finger_up_goes_to_the_previous_track() -> None:
    held = [Hand(POINTING, 0.5, 0.5) for _ in range(15)]
    assert play(held) == ["previous_track"]


def test_a_sign_flashed_for_a_moment_does_nothing() -> None:
    frames = [Hand(VICTORY, 0.5, 0.5) for _ in range(4)] + [palm(0.5)] * 10
    assert play(frames) == []


def test_holding_a_sign_longer_does_not_repeat_within_the_cooldown() -> None:
    held = [Hand(VICTORY, 0.5, 0.5) for _ in range(30)]  # 2 seconds
    assert play(held) == ["next_track"]


def test_a_still_open_palm_for_a_second_skips_the_ad() -> None:
    held = [palm(0.5 + (i % 2) * 0.01) for i in range(20)]  # tiny wobble is fine
    assert play(held) == ["skip_ad"]


def test_a_moving_open_palm_never_skips_the_ad() -> None:
    drifting = [palm(0.2 + i * 0.02) for i in range(30)]  # slow slide across
    assert "skip_ad" not in play(drifting)


def test_a_quick_open_then_close_is_enough_for_play_pause() -> None:
    frames = [palm(0.5)] * 3 + [Hand(FIST, 0.5, 0.5) for _ in range(6)]  # fist for 0.4 s
    assert play(frames) == ["play_pause"]
