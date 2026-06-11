"""CubeLib resolution and working-directory configuration.

Resolves the CubeLib install directory (so the subprocess-backed pycubetools
methods work) and provides cache / output directory helpers used across the
package.
"""

from __future__ import annotations

import os
from pathlib import Path

import pycubetools

#: Fallback install prefix used on this machine when nothing else is set.
DEFAULT_CUBE_INSTALL_DIR = Path("/Users/casch/Devel/cube/cube-install")


def resolve_cube(install_dir: str | Path | None = None) -> Path:
    """Configure pycubetools with a CubeLib install prefix.

    Resolution precedence: explicit ``install_dir`` argument, then the
    ``CUBE_INSTALL_DIR`` environment variable, then
    :data:`DEFAULT_CUBE_INSTALL_DIR`.

    Parameters
    ----------
    install_dir
        Explicit CubeLib prefix (the directory containing ``bin/cube_info``).

    Returns
    -------
    Path
        The resolved install prefix.

    Raises
    ------
    FileNotFoundError
        If the resolved prefix has no ``bin`` directory.

    """
    candidate = install_dir or os.environ.get("CUBE_INSTALL_DIR") or DEFAULT_CUBE_INSTALL_DIR
    prefix = Path(candidate)
    if not (prefix / "bin").is_dir():
        msg = (
            f"CubeLib not found at {prefix}; pass --cube-install or set "
            f"CUBE_INSTALL_DIR to the prefix containing bin/cube_info."
        )
        raise FileNotFoundError(msg)
    pycubetools.configure(install_dir=str(prefix))
    return prefix


def cache_dir(base: Path) -> Path:
    """Return (creating if needed) the parquet cache directory under ``base``."""
    path = Path(base) / ".cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_dir(base: Path, group_name: str) -> Path:
    """Return (creating if needed) the per-group output directory tree."""
    root = Path(base) / group_name
    for sub in ("figures", "tables"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root
