"""Voice: microphone recording, speech-to-text and text-to-speech.

Pipeline for one turn:
    microphone -> recorder.py (audio until you stop talking)
               -> stt.py      (faster-whisper turns audio into text)
               -> Agent       (the same brain the text chat uses)
               -> tts.py      (Windows voices read the answer out loud)
"""
