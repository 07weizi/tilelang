"""Select the TileLang checkout that owns these validation cases."""

import os
import sys
from pathlib import Path


def add_tilelang_source(case_dir: Path, explicit: Path | None = None) -> Path:
    roots = []
    if explicit is not None:
        roots.append(explicit.expanduser().resolve())
    elif os.environ.get("TILELANG_CASE_REPO"):
        roots.append(Path(os.environ["TILELANG_CASE_REPO"]).expanduser().resolve())
    else:
        roots.extend((case_dir, *case_dir.parents))
        roots.extend((case_dir / "isolation", case_dir / "complex" / "isolation"))
    for root in roots:
        if (root / "tilelang" / "__init__.py").is_file():
            sys.path.insert(0, str(root))
            return root
    raise RuntimeError(
        "Cannot locate TileLang sources. Run from a built checkout or pass --repo /path/to/tilelang-960adapt (or set TILELANG_CASE_REPO)."
    )
