"""Turn a stream of text pieces into whole sentences, so speech can start early.

The model writes its answer a few letters at a time. Speaking each piece would
sound broken, and waiting for the whole answer is slow. So we collect pieces
until a sentence ends (". ", "! ", "? " or a new line) and hand over that
sentence while the model keeps writing the next one.

Very short "sentences" (like the "B." in "B. R. Ambedkar") are kept and joined
with the next one, so initials and abbreviations aren't read with odd pauses.
"""

import re
from collections.abc import Callable

# A sentence ends at . ! or ? followed by whitespace, or at a line break.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

MIN_SENTENCE_CHARS = 20


class SentenceSplitter:
    def __init__(self, emit: Callable[[str], None]) -> None:
        self._emit = emit
        self._ready = ""  # complete sentences that are still too short to send
        self._partial = ""  # text after the last sentence end

    def feed(self, text: str) -> None:
        """Add the next piece of the model's answer."""
        *complete, self._partial = _SENTENCE_END.split(self._partial + text)
        for sentence in complete:
            if not sentence.strip():
                continue
            self._ready = f"{self._ready} {sentence.strip()}".strip()
            if len(self._ready) >= MIN_SENTENCE_CHARS:
                self._emit(self._ready)
                self._ready = ""

    def flush(self) -> None:
        """The answer is finished: send whatever is left."""
        rest = f"{self._ready} {self._partial.strip()}".strip()
        if rest:
            self._emit(rest)
        self._ready = self._partial = ""
