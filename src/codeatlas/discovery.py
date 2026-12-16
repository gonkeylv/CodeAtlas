from __future__ import annotations

import os
import subprocess
from pathlib import Path

from codeatlas.models import DiscoveredFile

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".scala": "scala",
    ".rb": "ruby",
    ".php": "php",
    ".sh": "shell",
    ".sql": "sql",
    ".md": "markdown",
    ".rst": "rst",
    ".toml": "config",
    ".yaml": "config",
    ".yml": "config",
    ".json": "config",
    ".xml": "config",
}

DEFAULT_EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    ".conda",
    "node_modules",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".cache",
    ".parcel-cache",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "dist",
    "build",
    "target",
    "coverage",
    "__pycache__",
}


def _git_paths(root: Path) -> list[str] | None:
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [item for item in result.stdout.decode("utf-8", errors="replace").split("\0") if item]


def _walk_paths(root: Path) -> list[str]:
    paths: list[str] = []
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in DEFAULT_EXCLUDED_DIRS]
        current_path = Path(current)
        for filename in filenames:
            paths.append((current_path / filename).relative_to(root).as_posix())
    return paths


def _looks_binary(path: Path) -> bool:
    try:
        sample = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\x00" in sample


def discover_files(root: Path, *, max_file_bytes: int = 2_000_000) -> list[DiscoveredFile]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Repository does not exist or is not a directory: {root}")

    candidates = _git_paths(root) or _walk_paths(root)
    discovered: list[DiscoveredFile] = []
    for relative in sorted(set(candidates)):
        path = root / relative
        suffix = path.suffix.lower()
        language = LANGUAGE_BY_SUFFIX.get(suffix)
        if language is None or not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == 0 or size > max_file_bytes or _looks_binary(path):
            continue
        discovered.append(
            DiscoveredFile(
                absolute_path=path,
                relative_path=Path(relative).as_posix(),
                language=language,
                size_bytes=size,
            )
        )
    return discovered

