"""Resolve the physical Ascend 960 variant before compiling a runtime case."""

import re


def detect_960_arch(device: int, requested: str) -> tuple[str, str | None]:
    import torch
    import torch_npu  # noqa: F401 - registers the NPU backend

    torch.npu.set_device(device)
    try:
        import acl

        soc_name = acl.get_soc_name()
    except (ImportError, AttributeError):
        soc_name = None

    detected = None
    if soc_name is not None:
        match = re.fullmatch(r"Ascend960(DT|PR)(?:_[A-Za-z0-9]+)?", soc_name)
        if match is None:
            raise ValueError(f"Expected an Ascend960DT/PR device, got SoC {soc_name!r}")
        detected = {"DT": "dav-9201", "PR": "dav-9202"}[match.group(1)]
    if requested == "auto":
        if detected is None:
            raise ValueError("Cannot query the 960 SoC name; specify --arch dav-9201 or dav-9202")
        return detected, soc_name
    if detected is not None and detected != requested:
        raise ValueError(f"--arch {requested} conflicts with device {soc_name} ({detected})")
    return requested, soc_name
