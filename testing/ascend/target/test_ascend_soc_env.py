"""Ascend hardware selection must be stable from tracing through codegen."""

import pytest

from tilelang.ascend import language as T
from tilelang.ascend.target import resolve_aiv_count, selected_ascend_arch
from tilelang.backend.target import determine_target


def _simple_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((16, 16), "float32"),
        O: T.Tensor((16, 16), "float32"),
    ):
        with T.Kernel(1):
            u = T.alloc_shared((16, 16), "float32")
            T.copy(A, u)
            T.copy(u, O)

    return main


@pytest.mark.parametrize(
    ("soc", "arch", "count"),
    [("dav-3510", "dav-3510", 2), ("dav-9201", "dav-9201", 1), ("dav-9202", "dav-9202", 1)],
)
def test_environment_selects_frontend_and_target_without_target_scope(monkeypatch, soc, arch, count):
    monkeypatch.setenv("ASCEND_NPU_ARCH", soc)
    assert selected_ascend_arch() == arch
    assert resolve_aiv_count() == count
    func = _simple_kernel()
    assert "tl.frontend_ascend_arch" not in str(func)
    target = determine_target("ascend", return_object=True)
    assert str(target.attrs["arch"]) == arch


def test_unset_environment_defaults_to_950(monkeypatch):
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    assert selected_ascend_arch() == "dav-3510"
    assert resolve_aiv_count() == 2
