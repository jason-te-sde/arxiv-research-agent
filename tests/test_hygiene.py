import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ROOT / "scripts" / "attribution-patterns.txt"


def test_patterns_file_has_the_attribution_shapes() -> None:
    lines = [ln for ln in PATTERNS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 5
    assert any("co-authored-by" in ln.lower() for ln in lines)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_hygiene_script_passes_on_the_repository() -> None:
    result = subprocess.run(  # noqa: S603
        ["bash", str(ROOT / "scripts" / "check-hygiene.sh")],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "hygiene: ok" in result.stdout


def _scan(tmp_path: Path, text: str) -> subprocess.CompletedProcess[str]:
    """Run the hygiene script in a fresh repository holding one file with ``text``."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("check-hygiene.sh", "attribution-patterns.txt"):
        shutil.copy(ROOT / "scripts" / name, scripts / name)
    (tmp_path / "data.jsonl").write_text(text, encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)  # noqa: S603
    subprocess.run([*git, "add", "."], cwd=tmp_path, check=True)  # noqa: S603
    subprocess.run([*git, "commit", "-qm", "init"], cwd=tmp_path, check=True)  # noqa: S603
    return subprocess.run(  # noqa: S603
        ["bash", str(scripts / "check-hygiene.sh")],  # noqa: S607
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_hygiene_catches_the_attribution_line(tmp_path: Path) -> None:
    # Assembled here so this file does not itself hold the line it tests for.
    trailer = " ".join(("Generated", "with", "[Claude Code](https://claude.com/claude-code)"))
    result = _scan(tmp_path, trailer + "\n")
    assert result.returncode == 1


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_hygiene_ignores_the_words_far_apart_in_quoted_papers(tmp_path: Path) -> None:
    # An answers run keeps every retrieved passage on one line, so a phrase from one
    # paper and a model name from another can share a line; that is not an attribution.
    first = "API calls generated with our approach."
    second = "ToolLLaMA outperforms Claude-2."
    line = " ".join((first, "x " * 500, second)) + "\n"
    result = _scan(tmp_path, line)
    assert result.returncode == 0, result.stdout + result.stderr
