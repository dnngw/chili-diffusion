"""Resolve repository, experiment, and cache locations without ML dependencies."""

import hashlib
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def _configured_path(name, default):
    """Resolve relative environment paths against the repository, not the cwd."""
    value = os.environ.get(name, "").strip()
    path = Path(value).expanduser() if value else Path(default)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def configure_runtime():
    """Return (repository, experiment root, cache), mounting Drive only if needed.

    CHILI_ROOT defaults to the repository. CHILI_CACHE defaults to a directory
    keyed by experiment root under /content on Colab or .cache in the repository
    elsewhere. Set environment variables before calling this function.
    """
    root = _configured_path("CHILI_ROOT", REPO_ROOT)
    in_colab = "google.colab" in sys.modules
    namespace = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    cache_base = Path("/content/chili_cache") if in_colab else REPO_ROOT / ".cache"
    cache = _configured_path("CHILI_CACHE", cache_base / namespace)

    drive_mount = Path("/content/drive")
    uses_drive = any(path.is_relative_to(drive_mount) for path in (root, cache))
    if in_colab and uses_drive:
        from google.colab import drive

        drive.mount(str(drive_mount))

    for directory in (root / "data", root / "synth", root / "results_diffusion", cache):
        directory.mkdir(parents=True, exist_ok=True)

    return REPO_ROOT, root, cache
