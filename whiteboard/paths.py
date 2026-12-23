"""Every path the project needs, resolved from the repo and the environment.

Nothing in this repository hardcodes a site-specific absolute path. The three roots are:

``REPO_ROOT``  the checkout itself (so ``assets/`` travels with the code)
``DATA_ROOT``  where generated datasets live   -- ``$WBAI_DATA_ROOT``, default ``<repo>/data``
``OUTPUT_ROOT`` where runs write checkpoints   -- ``$WBAI_OUTPUT_ROOT``, default ``<repo>/runs``

Config YAMLs refer to data with two placeholders, ``{data_root}`` and ``{model_class}``:

    trace_polygons: "{data_root}/training_tasks/{model_class}/trace_polygon_randomCenter/train_indexes.json"

``resolve()`` fills both. ``{model_class}`` was already supported by the loaders; ``{data_root}``
is what makes a config portable.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"

DIGITS_DIR = ASSETS_DIR / "digits"
COMPLEX_FIGURES_DIR = ASSETS_DIR / "complex_figures"
EXAMPLES_DIR = ASSETS_DIR / "examples"

CONFIGS_DIR = REPO_ROOT / "configs"


def data_root() -> Path:
    """Root of the generated dataset trees. Override with ``$WBAI_DATA_ROOT``."""
    return Path(os.environ.get("WBAI_DATA_ROOT", REPO_ROOT / "data")).expanduser()


def output_root() -> Path:
    """Root for run outputs (checkpoints, predictions). Override with ``$WBAI_OUTPUT_ROOT``."""
    return Path(os.environ.get("WBAI_OUTPUT_ROOT", REPO_ROOT / "runs")).expanduser()


def resolve(template: str, model_class: str | None = None) -> str:
    """Fill ``{data_root}`` / ``{model_class}`` in a config path template.

    Templates that use neither placeholder are returned unchanged, so absolute paths still work
    for anyone who wants them.
    """
    values = {"data_root": str(data_root()).rstrip("/")}
    if model_class is not None:
        values["model_class"] = model_class
    try:
        return template.format(**values)
    except KeyError as exc:  # a placeholder we were not given a value for
        raise KeyError(
            f"path template {template!r} uses {exc} but it was not supplied "
            "(did the caller forget model_class?)"
        ) from None


def portable_asset_path(path) -> str:
    """Repo-relative string for an asset inside the checkout, else the absolute path.

    Generated records store a few paths that travel with the published dataset (the digit glyph
    bank, for one). Storing them relative to the repo keeps a record readable on someone else's
    machine; ``resolve_asset_path`` is the inverse.
    """
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def resolve_asset_path(path) -> Path:
    """Inverse of :func:`portable_asset_path`: relative paths resolve against the repo root.

    An absolute path that does not exist falls back to the bundled asset with the same file
    name, when exactly one asset has it. Records generated before the glyph bank moved into
    this repository stored an absolute path to the machine that made them, and the published
    dataset carries some of those in ``scoring_meta``. The bundled copy is the same file, so
    resolving to it keeps that data scoreable instead of raising FileNotFoundError on a
    directory that only existed on the machine that made them. An ambiguous name is left
    alone, so the caller
    still fails with the path it actually asked for.
    """
    p = Path(path)
    if not p.is_absolute():
        return REPO_ROOT / p
    if p.exists():
        return p
    bundled = sorted(ASSETS_DIR.rglob(p.name))
    return bundled[0] if len(bundled) == 1 else p
