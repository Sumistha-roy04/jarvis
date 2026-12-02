"""What the orb looks like at any moment: pure math, no windows.

Animation is just "draw a picture for time t, again and again". Keeping the
picture-maker separate from the window code means we can test it anywhere,
even on a server without a screen, and swap the window library later.

Tk (our window library) has no transparency for shapes, so "glow" is faked
with several rings whose colour fades towards the background.
"""

import math
from dataclasses import dataclass

SIZE = 240  # the orb's canvas is SIZE x SIZE pixels
CENTER = SIZE / 2
BACKGROUND = (1, 2, 3)  # almost black; on Windows this exact colour becomes see-through

Color = tuple[int, int, int]

STATE_COLORS: dict[str, Color] = {
    "listening": (0, 200, 255),  # cyan, like an arc reactor
    "thinking": (170, 90, 255),  # violet
    "speaking": (0, 255, 170),  # green
}
CAPTIONS = {"listening": "Listening...", "thinking": "Thinking...", "speaking": "Speaking"}


@dataclass(frozen=True)
class Shape:
    kind: str  # "oval" (filled circle or ring) or "arc"
    radius: float
    color: str  # "#rrggbb"
    width: float = 2.0
    filled: bool = False
    start: float = 0.0  # arcs only: degrees
    extent: float = 360.0

    def bbox(self) -> tuple[float, float, float, float]:
        return (
            CENTER - self.radius,
            CENTER - self.radius,
            CENTER + self.radius,
            CENTER + self.radius,
        )


def fade(color: Color, amount: float) -> str:
    """Blend `color` towards the background. amount=0 -> color, 1 -> background."""
    amount = min(max(amount, 0.0), 1.0)
    r, g, b = (round(c + (bg - c) * amount) for c, bg in zip(color, BACKGROUND, strict=True))
    return f"#{r:02x}{g:02x}{b:02x}"


def _core(color: Color, radius: float) -> list[Shape]:
    """A bright filled centre with fading rings around it (the glow)."""
    glow = [
        Shape("oval", radius + 4 * i, fade(color, 0.35 + 0.15 * i), width=3) for i in (4, 3, 2, 1)
    ]
    return [
        *glow,
        Shape("oval", radius, fade(color, 0.15), filled=True),
        Shape("oval", radius * 0.55, fade(color, 0.0), filled=True),
    ]


def orb_shapes(state: str, t: float) -> list[Shape]:
    """All shapes to draw for `state` at `t` seconds, back to front."""
    color = STATE_COLORS.get(state)
    if color is None:
        return []
    if state == "listening":
        # Slow "breathing": the radius follows a sine wave, 0.8 breaths per second.
        radius = 42 + 6 * math.sin(2 * math.pi * 0.8 * t)
        return [Shape("oval", 95, fade(color, 0.8), width=1), *_core(color, radius)]
    if state == "thinking":
        # Three arcs spinning at different speeds and directions.
        arcs = [
            Shape("arc", r, fade(color, f), width=4, start=(speed * t * 360) % 360, extent=110)
            for r, speed, f in ((92, 0.6, 0.3), (78, -0.9, 0.2), (64, 1.4, 0.1))
        ]
        return [*arcs, *_core(color, 40)]
    # speaking: a fast pulse plus ripples that grow outwards and fade away.
    pulse = 42 + 9 * abs(math.sin(2 * math.pi * 2.5 * t))
    ripples = []
    for k in range(3):
        progress = (t * 0.9 + k / 3) % 1.0  # 0 -> 1, then starts again
        ripples.append(Shape("oval", 50 + 60 * progress, fade(color, 0.2 + 0.8 * progress), 2))
    return [*ripples, *_core(color, pulse)]
