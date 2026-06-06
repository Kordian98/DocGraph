"""Lightweight, read-only exact symbol grep tool for source code.

Architectural trade-off: raw source code is deliberately NOT vectorized because exact
symbol search (ripgrep) outperforms semantic embeddings and eliminates index drift.
"""

import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel


class CodeGrepMatch(BaseModel):
    """Single read-only match returned by grep_codebase."""

    file_path: str
    line_number: int
    line_text: str


def grep_codebase(
    pattern: str,
    root_dir: str | Path = ".",
    glob: str | None = None,
    max_matches: int = 30,
) -> list[CodeGrepMatch]:
    """Search raw source code deterministically using ripgrep (`rg`).

    Strictly read-only and confined inside root_dir. Raises RuntimeError if `rg` is not installed.
    """
    if not pattern.strip():
        return []

    rg_bin = shutil.which("rg")
    if not rg_bin:
        raise RuntimeError(
            "ripgrep (`rg`) is required for grep_codebase. "
            "Install it with `brew install ripgrep` (macOS) or `apt install ripgrep` (Linux)."
        )

    base = Path(root_dir).resolve()
    if not base.exists() or not base.is_dir():
        return []

    cmd = [
        rg_bin,
        "--no-heading",
        "--line-number",
        "--color=never",
        "--max-count",
        str(max_matches),
        "-e",
        pattern,
    ]
    if glob:
        cmd.extend(["--glob", glob])
    cmd.append(str(base))

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    matches: list[CodeGrepMatch] = []
    for raw_line in proc.stdout.splitlines():
        parts = raw_line.split(":", 2)
        if len(parts) != 3:
            continue
        file_str, line_str, text = parts
        try:
            rel = Path(file_str).resolve().relative_to(base).as_posix()
            line_num = int(line_str)
        except (ValueError, OSError):
            continue
        matches.append(
            CodeGrepMatch(
                file_path=rel,
                line_number=line_num,
                line_text=text.strip()[:300],
            )
        )
        if len(matches) >= max_matches:
            break
    return matches
