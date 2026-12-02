from pathlib import Path

from jarvis.startup import LAUNCHER_NAME, autostart, launcher_script


def test_launcher_runs_jarvis_hidden_from_the_project_folder() -> None:
    script = launcher_script(Path(r"C:\Users\KIIT\Documents\jarvis"), r"C:\Tools\uv.exe")
    assert r'shell.CurrentDirectory = "C:\Users\KIIT\Documents\jarvis"' in script
    # Quotes inside the VBScript string are doubled; 0 = hidden window, False = don't wait.
    assert (
        'shell.Run "cmd /c """"C:\\Tools\\uv.exe"" run jarvis voice --wake --orb'
        ' > ""data\\jarvis.log"" 2>&1""", 0, False'
    ) in script


def test_autostart_on_writes_the_launcher_and_starts_it(tmp_path: Path) -> None:
    started: list[Path] = []
    folder = tmp_path / "Startup"
    code, message = autostart(
        "on",
        folder=folder,
        project=tmp_path,
        uv="uv.exe",
        platform="win32",
        start=started.append,
    )
    assert code == 0
    assert "Autostart is on" in message
    assert started == [folder / LAUNCHER_NAME]
    assert (folder / LAUNCHER_NAME).read_text(encoding="utf-8").startswith("' Starts Jarvis")
    assert (tmp_path / "data").is_dir()  # the log file's folder must exist


def test_autostart_off_deletes_only_our_file(tmp_path: Path) -> None:
    (tmp_path / LAUNCHER_NAME).write_text("x")
    (tmp_path / "Other.lnk").write_text("keep me")

    assert autostart("off", folder=tmp_path, platform="win32")[0] == 0
    assert not (tmp_path / LAUNCHER_NAME).exists()
    assert (tmp_path / "Other.lnk").exists()
    assert autostart("off", folder=tmp_path, platform="win32")[1] == "Autostart was already off."


def test_autostart_needs_windows(tmp_path: Path) -> None:
    assert autostart("on", folder=tmp_path, platform="linux") == (
        1,
        "Autostart is only supported on Windows.",
    )
    assert list(tmp_path.iterdir()) == []
