from __future__ import annotations

import re

from tvm.target import Target

from tilelang.backend.target import (
    TargetLike,
    register_target_detector,
    register_target_execution_normalizer,
    register_target_normalizer,
)


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def _detect_ascend_arch() -> str | None:
    """Identify the current NPU family, without inferring it from core counts."""
    import acl

    name = acl.get_soc_name()
    if name is None:
        return None
    match = re.fullmatch(r"Ascend(950(?:DT|PR)?|960DT|960PR)(?:_[A-Za-z0-9]+)?", name)
    if match is None:
        raise ValueError(
            f"Unsupported Ascend device name {name!r}; expected Ascend950, Ascend960DT or Ascend960PR. "
            "Specify an explicit target arch for another device."
        )
    model = match.group(1)
    return {"960DT": "dav-9201", "960PR": "dav-9202"}.get(model, "dav-3510")


def target_is_ascend950(target: Target) -> bool:
    return target.kind.name == "ascend" and target.attrs.get("arch") == "dav-3510"


def target_is_ascend960(target: Target) -> bool:
    return target.kind.name == "ascend" and target.attrs.get("arch") in ("dav-9201", "dav-9202")


def aiv_count_deferred() -> bool:
    """Whether frontend AIV counts need checking against the build Target."""
    target = Target.current(allow_none=True)
    return target is None or target.attrs.get("arch") is None


def frontend_aiv_arch() -> str | None:
    """Use the active Target, or provisionally query the local SoC."""
    target = Target.current(allow_none=True)
    if target is not None and target.attrs.get("arch") is not None:
        return str(target.attrs["arch"])
    try:
        return _detect_ascend_arch()
    except ImportError:
        return None


def resolve_aiv_count(requested: int | None = None, *, arch: str | None = None) -> int:
    """Resolve a legal frontend request for the current provisional arch."""
    if requested is not None and (type(requested) is not int or requested not in (1, 2)):
        raise ValueError(f"Ascend AIV count must be 1 or 2, got {requested!r}")
    if arch is None:
        arch = frontend_aiv_arch()
    return 1 if arch in ("dav-9201", "dav-9202") else (2 if requested is None else requested)


def _make_ascend_target(target_dict: dict | None = None) -> Target:
    target_dict = dict(target_dict or {})
    target_dict["kind"] = "ascend"
    if target_dict.get("mcpu") is not None:
        raise ValueError("Ascend targets use 'arch', not 'mcpu'; replace mcpu with arch")
    # Never replace a caller's compilation target with the local device's arch.
    if target_dict.get("arch") is None:
        try:
            arch = _detect_ascend_arch()
        except ImportError:
            arch = None
        if arch is None:
            raise ValueError(
                "Ascend target has no arch and the SoC name could not be queried via acl.get_soc_name(). "
                "For offline compilation, specify target={'kind': 'ascend', 'arch': 'dav-3510'}, "
                "arch='dav-9201' (960DT) or arch='dav-9202' (960PR)."
            )
        target_dict["arch"] = arch
    return Target(target_dict)


def _with_pto_key(target: Target) -> Target:
    target_dict = dict(target.export())
    # The native kind supplies Ascend semantics; "pto" selects PTO codegen,
    # while "ascend" preserves the target kind's default feature key.
    target_dict["keys"] = list(dict.fromkeys(["pto", *target_dict.get("keys", ()), "ascend"]))
    return Target(target_dict)


def _make_pto_target() -> Target:
    return _with_pto_key(_make_ascend_target())


def target_is_ascend(target: Target) -> bool:
    """Return whether *target* uses the Ascend architecture."""
    return _target_ffi_api().TargetIsAscend(target)


def target_is_pto(target: Target) -> bool:
    """Return whether *target* selects PTO within the Ascend architecture."""
    return target_is_ascend(target) and "pto" in target.keys


def target_is_plain_ascend(target: Target) -> bool:
    """Return whether *target* selects AscendC rather than PTO codegen."""
    return target_is_ascend(target) and "pto" not in target.keys


def check_ascend_availability() -> bool:
    try:
        import torch

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def _detect_ascend_target() -> Target | None:
    if check_ascend_availability():
        return _make_ascend_target()
    return None


def normalize_ascend_target(target: TargetLike) -> Target | None:
    if isinstance(target, Target):
        if target.kind.name != "ascend":
            return None
        return _make_ascend_target(dict(target.export()))
    if isinstance(target, dict):
        if target.get("kind") != "ascend":
            return None
        return _make_ascend_target(target)
    if isinstance(target, str) and target.strip() == "ascend":
        return _make_ascend_target()
    return None


def normalize_pto_target(target: TargetLike) -> Target | None:
    if not isinstance(target, str) or target.strip() != "pto":
        return None

    return _make_pto_target()


def normalize_pto_execution_target(target: Target, execution_backend: str | None) -> Target | None:
    """Select the PTO target variant for an explicit PTO execution backend."""

    if execution_backend is None or str(execution_backend).lower() != "pto":
        return None
    if not target_is_ascend(target):
        return None
    if target_is_pto(target):
        return target
    return _with_pto_key(target)


def normalize_asc_target(target: TargetLike) -> Target | None:
    """Accept ``asc`` as the concise name for the AscendC backend."""
    if isinstance(target, str) and target.strip() == "asc":
        return normalize_ascend_target("ascend")
    return None


register_target_detector("ascend", _detect_ascend_target, override=True)
register_target_normalizer("ascend", normalize_ascend_target, override=True)
register_target_normalizer("asc", normalize_asc_target, override=True)
register_target_normalizer("pto", normalize_pto_target, override=True)
register_target_execution_normalizer("pto", normalize_pto_execution_target, override=True)
