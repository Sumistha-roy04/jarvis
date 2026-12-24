"""Command-line entry point.

uv run jarvis doctor   # check your setup
uv run jarvis chat     # chat with Jarvis (remembers across sessions)
uv run jarvis voice    # talk: press Enter, then speak
uv run jarvis voice --wake   # hands-free: say "Hey Jarvis, ..."
uv run jarvis voice --wake --orb   # ...and show the glowing orb on screen
uv run jarvis autostart on   # start hidden at every Windows login (off to undo)
uv run jarvis record-voice   # record your voice to fine-tune Whisper on it
"""

import argparse
import logging
import queue
import sys
import threading
import time
from collections.abc import Callable

from jarvis import __version__
from jarvis.config import Settings, get_settings
from jarvis.core.agent import Agent
from jarvis.core.llm import OllamaClient, OllamaError, describe_stats
from jarvis.memory.store import MemoryStore
from jarvis.tools import default_tools
from jarvis.tools.reminders import ReminderStore, ReminderWatcher

HELP_TEXT = """Commands:
  /remember <fact>   save a fact, e.g. /remember my exam is on Friday
  /facts             list saved facts
  /forget <number>   delete a fact by its number
  /clear             wipe the conversation history (facts stay)
  /tools             list the tools Jarvis can use
  /help              show this list
  exit               quit"""


def doctor(client: OllamaClient, model: str) -> int:
    """Print a setup checklist. Returns 0 if everything is ready, 1 otherwise."""
    report = client.health()
    if not report.reachable:
        print("[x] Ollama is not running. Open the Ollama app, then try again.")
        return 1
    print("[ok] Ollama is running")
    if not report.model_available:
        print(f"[x] Model '{model}' is not downloaded. Run: ollama pull {model}")
        return 1
    print(f"[ok] Model '{model}' is installed")
    print("Jarvis is ready.")
    return 0


def handle_command(text: str, memory: MemoryStore, tool_names: list[str] | None = None) -> str:
    """Run a /command and return what to print. Commands never reach the model."""
    name, _, arg = text.partition(" ")
    arg = arg.strip()
    if name == "/remember":
        if not arg:
            return "Usage: /remember <fact>"
        return "Got it, I'll remember that." if memory.add_fact(arg) else "I already know that."
    if name == "/facts":
        facts = memory.list_facts()
        if not facts:
            return "I don't have any saved facts yet."
        return "\n".join(f"{fact.id}. {fact.content}" for fact in facts)
    if name == "/forget":
        if not arg.isdigit():
            return "Usage: /forget <number>  (see /facts for numbers)"
        return "Forgotten." if memory.forget_fact(int(arg)) else f"No fact number {arg}."
    if name == "/clear":
        memory.clear_messages()
        return "Conversation history cleared."
    if name == "/tools":
        return "Tools: " + (", ".join(tool_names) if tool_names else "none")
    if name == "/help":
        return HELP_TEXT
    return f"Unknown command {name}. Type /help."


def chat(agent: Agent, memory: MemoryStore, tool_names: list[str] | None = None) -> int:
    """The chat loop: read a line, answer it, repeat."""
    print("Jarvis is listening. Type /help for commands, 'exit' to quit.")
    while True:
        try:
            user_text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if user_text.lower() in {"exit", "quit"}:
            return 0
        if not user_text:
            continue
        if user_text.startswith("/"):
            print(handle_command(user_text, memory, tool_names))
            continue
        started = time.perf_counter()
        try:
            reply = agent.reply(user_text)
        except OllamaError as exc:
            print(f"[error] {exc}")
            continue
        for used in agent.last_tool_calls:
            print(f"         [tool] {used}")
        print(f"jarvis > {reply}")
        elapsed = time.perf_counter() - started
        details = describe_stats(agent.last_stats)
        print(f"         ({elapsed:.1f}s{'; ' + details if details else ''})")


def start_warm_up(agent: Agent) -> threading.Thread:
    """Warm the model up in the background, so the first answer isn't the slowest."""
    messages = agent.build_messages("Hello")  # built here: the database stays on this thread
    thread = threading.Thread(target=agent.warm_up, args=(messages,), daemon=True)
    thread.start()
    return thread


def laptop_worker(say: Callable[[str], None] = print) -> Callable[[str], None]:
    """Run gesture actions on their own thread, one after another.

    Some actions are slow (looking for YouTube's Skip button can take a
    second or two). If the camera thread ran them itself, it would stop
    watching your hand meanwhile, and a fist made during that time would be
    missed. So the camera only drops the action in a queue and goes straight
    back to watching.
    """
    from jarvis.tools.system import make_system_tool

    laptop = make_system_tool()
    jobs: queue.Queue[str] = queue.Queue()

    def work() -> None:
        while True:
            action = jobs.get()
            try:
                result = laptop.run(action=action)
                if action == "skip_ad":
                    say(f"({result})")
            except Exception as error:  # one failed action must not stop the worker
                say(f"(gesture failed: {error})")

    threading.Thread(target=work, daemon=True).start()
    return jobs.put


def start_gestures(on_wake: Callable[[], None], settings: Settings, show: bool = False) -> None:
    """Watch the webcam on a background thread; laptop gestures act at once."""
    from jarvis.gestures.camera import watch_hands

    do = laptop_worker()

    def on_action(action: str) -> None:
        if action == "wake":
            on_wake()
            return
        print(f"(gesture: {action.replace('_', ' ')})")
        do(action)

    thread = threading.Thread(
        target=watch_hands,
        args=(on_action, settings.data_dir / "models"),
        kwargs={"show": show},
        daemon=True,
    )
    thread.start()


def run_gestures(settings: Settings, show: bool) -> int:
    """`jarvis gestures`: only the hand controls, with an optional camera preview."""
    from jarvis.gestures.camera import watch_hands

    do = laptop_worker()

    def on_action(action: str) -> None:
        print(f"gesture: {action.replace('_', ' ')}")
        if action != "wake":
            do(action)

    watch_hands(on_action, settings.data_dir / "models", show=show)
    return 0


def run_voice(
    agent: Agent,
    settings: Settings,
    wake: bool = False,
    orb: bool = False,
    gestures: bool = False,
    reminders: ReminderStore | None = None,
) -> int:
    """Load the voice parts (slow the first time: Whisper downloads its models)."""
    from jarvis.voice.background import BackgroundSpeaker
    from jarvis.voice.heard_log import logged
    from jarvis.voice.loop import voice_chat
    from jarvis.voice.recorder import Audio, Microphone, SilenceDetector
    from jarvis.voice.stt import REQUEST_PROMPT, Transcriber, wake_prompt, with_vocabulary
    from jarvis.voice.tts import Speaker
    from jarvis.voice.wake import push_to_talk, wake_word

    on_state = None
    if orb:
        from jarvis.ui.orb import Orb  # tkinter: only loaded when the orb is wanted

        on_state = Orb().set_state

    # The model warms up while Whisper loads: two slow steps at the same time.
    start_warm_up(agent)
    print(f"Loading speech model '{settings.whisper_model}' (first run downloads it)...")
    heard_log = settings.data_dir / "heard.log"
    # Requests: hint the words Jarvis expects (plus yours), and read carefully (beam 5).
    prompt = with_vocabulary(REQUEST_PROMPT, settings.vocabulary)
    transcribe = logged(
        Transcriber(settings.whisper_model, prompt=prompt, beam_size=5), "request", heard_log
    )
    mic = Microphone()  # stays on, so nothing you say is lost between recordings

    # A small neural network decides "is someone talking?", so soft voices count
    # and fans or clicks don't. If it can't load, loudness is used instead.
    from jarvis.voice.vad import load_voice_detector

    mic.is_speech = load_voice_detector()

    threshold = settings.mic_threshold
    if threshold is None:
        print("Measuring room noise, please stay quiet for a moment...")
        threshold = mic.calibrate()
    print(f"(speech threshold: {threshold:.3f}; heard words are saved in {heard_log})")

    def listen() -> Audio | None:
        return mic.record(
            SilenceDetector(threshold=threshold, silence_seconds=settings.silence_seconds)
        )

    # A hand wave can wake Jarvis too. The webcam thread raises a flag; the wake
    # loop checks it every time a (short) quiet recording ends.
    waved = threading.Event()

    def woken() -> bool:
        if waved.is_set():
            waved.clear()
            return True
        return False

    if gestures:
        start_gestures(waved.set, settings)

    if wake:
        print(f"Loading wake-word model '{settings.wake_whisper_model}'...")
        quick = logged(
            Transcriber(
                settings.wake_whisper_model,
                prompt=wake_prompt(settings.wake_names),
                # Our own voice detector already cut the audio; Whisper's second
                # filter could throw away a short "Jarvis" said on its own.
                vad_filter=False,
                # A wrong wake-up is worse than asking you to say it again.
                only_confident=True,
            ),
            "wake",
            heard_log,
        )
        # While waiting for the name: keep each recording short, and never give up.
        source = wake_word(
            listen_quietly=lambda: mic.record(
                SilenceDetector(
                    threshold=threshold,
                    silence_seconds=0.6,
                    max_seconds=8.0,
                    # With gestures on, come up for air every second to check for a wave.
                    wait_seconds=1.0 if gestures else 30.0,
                )
            ),
            quick_transcribe=quick,
            listen=listen,
            transcribe=transcribe,
            on_state=on_state or (lambda _state: None),
            flush=mic.flush,
            names=settings.wake_names,
            woken=woken,
        )
    else:
        source = push_to_talk(
            listen, transcribe, on_state=on_state or (lambda _state: None), flush=mic.flush
        )
    speak = Speaker(settings.speech_rate)
    speaker = BackgroundSpeaker(speak)
    if reminders is not None:
        # Reminders are spoken through the same speaker as answers, so they wait their turn.
        def announce(message: str) -> None:
            print(f"jarvis > {message}")
            speaker.say(message)

        ReminderWatcher(reminders, announce).start()
    return voice_chat(agent, source, speak=speak, on_state=on_state, speaker=speaker)


def run_mic_test(settings: Settings) -> int:
    """Show live what the microphone and the wake model hear (Ctrl+C to stop)."""
    from jarvis.voice.mic_test import metered
    from jarvis.voice.recorder import Audio, Microphone, SilenceDetector, collect_utterance, rms
    from jarvis.voice.stt import Transcriber, wake_prompt
    from jarvis.voice.vad import load_voice_detector
    from jarvis.voice.wake import find_wake_word

    print(f"Loading wake-word model '{settings.wake_whisper_model}'...")
    quick = Transcriber(
        settings.wake_whisper_model,
        prompt=wake_prompt(settings.wake_names),
        vad_filter=False,
        only_confident=True,
    )
    mic = Microphone()
    print("Measuring room noise, please stay quiet...")
    threshold = settings.mic_threshold or mic.calibrate()
    detector = load_voice_detector()
    if detector is None:
        print(f"(no voice detector: using loudness above {threshold:.3f})")

        def by_loudness(chunk: Audio) -> bool:
            return rms(chunk) >= threshold

        judge = metered(by_loudness, lambda: 0.0)
    else:
        judge = metered(detector, lambda: detector.last_probability)
    names = ", ".join(settings.wake_names)
    print("The bar is loudness; 'voice' is how sure Jarvis is that someone is talking.")
    print(f"Say 'Hello {settings.wake_names[0].title()}' (wake words: {names}). Ctrl+C to stop.\n")
    try:
        while True:
            audio = collect_utterance(
                mic.next_chunk,
                SilenceDetector(threshold=threshold, silence_seconds=0.6, wait_seconds=3600),
                is_speech=judge,
            )
            if audio is None:
                continue
            said = quick(audio)
            woke = find_wake_word(said, settings.wake_names) is not None
            print(f"\n  heard: {said!r}  ->  {'WAKE WORD FOUND' if woke else 'no wake word'}\n")
    except KeyboardInterrupt:
        return 0


def run_record_voice(settings: Settings) -> int:
    """`jarvis record-voice`: read sentences aloud, saved in data/voice for fine-tuning."""
    from jarvis.voice.record_voice import Recorder, record_session
    from jarvis.voice.recorder import Audio, Microphone, SilenceDetector
    from jarvis.voice.stt import Transcriber
    from jarvis.voice.vad import load_voice_detector

    print(f"Loading speech model '{settings.whisper_model}' to show what it hears today...")
    # No hint prompt here on purpose: we want to see what Whisper hears on its own.
    transcribe = Transcriber(settings.whisper_model, beam_size=5)
    mic = Microphone()
    mic.is_speech = load_voice_detector()
    print("Measuring room noise, please stay quiet for a moment...")
    threshold = settings.mic_threshold or mic.calibrate()

    def record() -> Audio | None:
        # A longer pause than in voice mode, so a breath mid-sentence doesn't cut you off.
        return mic.record(
            SilenceDetector(threshold=threshold, silence_seconds=1.5, max_seconds=20.0),
            flush=True,  # forget sounds from before you pressed Enter (like the key click)
        )

    def play(audio: Audio) -> None:
        import sounddevice as sd

        sd.play(audio, 16_000)
        sd.wait()

    io = Recorder(ask=input, record=record, transcribe=transcribe, play=play)
    try:
        record_session(settings.data_dir / "voice", io)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Everything recorded so far is saved; run the command again to go on.")
    return 0


def manage_contacts(settings: Settings, extra: list[str]) -> int:
    """`jarvis contact add Mom +91...`, `jarvis contact remove Mom`, `jarvis contact list`."""
    from jarvis.tools.contacts import ContactBook

    book = ContactBook(settings.contacts_path)
    action = extra[0] if extra else "list"
    if action == "add" and len(extra) >= 3:
        name, number = " ".join(extra[1:-1]), extra[-1]
        try:
            saved = book.add(name, number)
        except ValueError as error:
            print(f"Not saved: {error}.")
            return 1
        print(f"Saved {saved.title()}. Say 'Hello Jarvis, call {saved.title()}'.")
        return 0
    if action == "remove" and len(extra) >= 2:
        name = " ".join(extra[1:])
        print(f"Removed {name}." if book.remove(name) else f"No contact named {name}.")
        return 0
    if action == "list":
        contacts = book.all()
        if not contacts:
            print("No contacts yet. Add one: uv run jarvis contact add Mom +919876543210")
        for name, number in contacts.items():
            print(f"  {name.title():20} {number}")
        return 0
    print("Usage: jarvis contact add NAME NUMBER | remove NAME | list")
    return 2


def readable_output() -> None:
    """Make printing safe and immediate, also when it goes to a log file.

    When Jarvis runs hidden (autostart), its output is redirected to a file. Python
    then (1) buffers output, so the log stays empty for a long time, and (2) on
    Windows writes in an old encoding that crashes on characters like "₹" or Hindi.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def main(argv: list[str] | None = None) -> int:
    readable_output()
    parser = argparse.ArgumentParser(prog="jarvis", description="Your local AI assistant.")
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    parser.add_argument(
        "command",
        choices=[
            "doctor",
            "chat",
            "voice",
            "autostart",
            "mic-test",
            "contact",
            "gestures",
            "record-voice",
        ],
        help="what to run",
    )
    parser.add_argument(
        "extra",
        nargs="*",
        help="autostart: on/off. contact: add NAME NUMBER, remove NAME, or list",
    )
    parser.add_argument(
        "--wake", action="store_true", help="voice mode: wait for 'Hey Jarvis' instead of Enter"
    )
    parser.add_argument(
        "--orb", action="store_true", help="voice mode: show a glowing orb while Jarvis is active"
    )
    parser.add_argument(
        "--gestures",
        action="store_true",
        help="voice mode: also control Jarvis with hand gestures (webcam)",
    )
    parser.add_argument(
        "--show", action="store_true", help="gestures: show the camera with what Jarvis sees"
    )
    args = parser.parse_args(argv)

    if args.command == "autostart":
        from jarvis.startup import autostart

        switch = args.extra[0] if args.extra else "on"
        if switch not in {"on", "off"}:
            parser.error("autostart takes 'on' or 'off'")
        code, message = autostart(switch)
        print(message)
        return code

    settings = get_settings()
    if args.command == "contact":
        return manage_contacts(settings, args.extra)
    if args.command == "mic-test":
        return run_mic_test(settings)
    if args.command == "gestures":
        return run_gestures(settings, show=args.show)
    if args.command == "record-voice":
        return run_record_voice(settings)
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )
    client = OllamaClient(settings)
    if args.command == "doctor":
        return doctor(client, settings.model)

    memory = MemoryStore(settings.db_path)
    reminders = ReminderStore(settings.reminders_path)
    try:
        tools = default_tools(
            memory,
            settings.contacts_path,
            settings.call_app,
            reminders=reminders,
            home_city=settings.home_city,
        )
        agent = Agent(client, memory, tools=tools, history_limit=settings.history_limit)
        if args.command == "voice":
            return run_voice(
                agent,
                settings,
                wake=args.wake,
                orb=args.orb,
                gestures=args.gestures or settings.gestures,
                reminders=reminders,
            )
        start_warm_up(agent)
        ReminderWatcher(reminders, lambda message: print(f"\njarvis > {message}")).start()
        return chat(agent, memory, tools.names())
    finally:
        memory.close()


if __name__ == "__main__":
    sys.exit(main())
