"""The orb's pictures are pure functions of (state, time), so we test the math directly."""

import pytest

from jarvis.ui.orb_frames import BACKGROUND, STATE_COLORS, fade, orb_shapes


def test_fade_blends_towards_the_background() -> None:
    assert fade((0, 200, 255), 0.0) == "#00c8ff"
    assert fade((0, 200, 255), 1.0) == "#{:02x}{:02x}{:02x}".format(*BACKGROUND)
    assert fade((0, 200, 255), 5.0) == fade((0, 200, 255), 1.0)  # clamped


@pytest.mark.parametrize("state", list(STATE_COLORS))
def test_every_state_draws_something_that_fits(state: str) -> None:
    for t in (0.0, 0.13, 0.5, 1.7, 10.0):
        shapes = orb_shapes(state, t)
        assert shapes
        assert all(0 < shape.radius <= 120 for shape in shapes)  # inside the 240px canvas


def test_hidden_or_unknown_states_draw_nothing() -> None:
    assert orb_shapes("idle", 1.0) == []


def test_listening_breathes() -> None:
    def core(t: float) -> float:
        return [s for s in orb_shapes("listening", t) if s.filled][0].radius

    assert core(0.3) != core(0.0)  # it moves over time


def test_thinking_arcs_spin() -> None:
    def starts(t: float) -> list[float]:
        return [s.start for s in orb_shapes("thinking", t) if s.kind == "arc"]

    assert starts(0.0) != starts(0.25)
