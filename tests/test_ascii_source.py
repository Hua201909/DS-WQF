from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".toml", ".txt"}


def test_repository_text_files_are_ascii_only():
    checked = 0
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(
            part in {
                ".git", ".pytest_cache", "__pycache__",
                "previous_results_pre_revision",
                "archived_input_workbooks",
            } or part.startswith("outputs_")
            for part in path.parts
        ):
            continue
        text = path.read_text(encoding="utf-8")
        assert text.isascii(), f"Non-ASCII character found in {path.relative_to(PROJECT_ROOT)}"
        checked += 1
    assert checked > 0
