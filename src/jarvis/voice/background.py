"""Speak on a separate thread, so Jarvis can talk and think at the same time.

`say()` only puts a sentence in a queue and returns at once. A worker thread
takes sentences out of the queue and speaks them one by one, in order. While
it speaks sentence 1, the main thread keeps reading sentence 2 from the model.
This producer/consumer pattern with a queue is a classic way to overlap work.
"""

import logging
import queue
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)


class BackgroundSpeaker:
    def __init__(self, speak: Callable[[str], None]) -> None:
        self._speak = speak
        self._queue: queue.Queue[str] = queue.Queue()
        # daemon=True: the thread never keeps the program alive after you quit.
        threading.Thread(target=self._work, daemon=True).start()

    def say(self, text: str) -> None:
        """Queue a sentence to be spoken. Returns immediately."""
        self._queue.put(text)

    def wait(self) -> None:
        """Block until everything queued has been spoken."""
        self._queue.join()

    def _work(self) -> None:
        while True:
            text = self._queue.get()
            try:
                self._speak(text)
            except Exception:  # noqa: BLE001 - a speech failure must not kill the thread
                log.exception("Could not speak: %r", text)
            finally:
                self._queue.task_done()
