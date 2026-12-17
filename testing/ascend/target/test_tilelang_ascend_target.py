import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ascend.codegen import PTO_CODEGEN
from tilelang.backend import create_backend_context, get_backend
from tilelang.backend.target import determine_target
from tilelang.ascend.target import (
    normalize_ascend_target,
    target_is_ascend,
    target_is_pto,
)
from tvm.target import Target


@tilelang.testing.requires_ascend(support_required="compile-only")
def test_ascend_lower_owns_target_context():
    @T.prim_func
    def main(A: T.Tensor((64,), T.float32), B: T.Tensor((1,), T.float32)):
        with T.Kernel(1):
            a_ub = T.alloc_shared((64,), T.float32)
            b_ub = T.alloc_shared((1,), T.float32)
            T.copy(A, a_ub)
            with T.SimtVF(threads=64):
                T.reduce_sum(a_ub, b_ub, dim=0)
            T.copy(b_ub, B)

    assert Target.current(allow_none=True) is None
    tilelang.lower(main, target="ascend")
    assert Target.current(allow_none=True) is None

    with Target("llvm") as ambient:
        tilelang.lower(main, target="ascend")
        assert Target.current().same_as(ambient)
    assert Target.current(allow_none=True) is None


def test_native_ascend_target_kind():
    assert "ascend" in Target.list_kinds()

    target = Target("ascend")
    assert target.kind.name == "ascend"
    assert list(target.keys) == ["ascend"]
    assert target.get_target_device_type() == 12
    assert target_is_ascend(target)


def test_ascend_normalizer_handles_supported_forms(monkeypatch):
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    target = normalize_ascend_target("ascend")
    assert target is not None
    assert target.kind.name == "ascend"

    for specification in (Target("ascend"), {"kind": "ascend"}):
        normalized = normalize_ascend_target(specification)
        assert normalized is not None
        assert str(normalized.attrs["arch"]) == "dav-3510"
        assert normalize_ascend_target(normalized).attrs["arch"] == normalized.attrs["arch"]


def test_ascend_target_options(monkeypatch):
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-9201")
    target = determine_target({"kind": "ascend", "mcpu": "dav-3510"}, return_object=True)
    assert str(target.attrs["arch"]) == "dav-9201"
    assert str(target.attrs["mcpu"]) == "dav-3510"


def test_legacy_mcpu_does_not_select_arch(monkeypatch):
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-9201")
    target = determine_target({"kind": "ascend", "mcpu": "dav-3510"}, return_object=True)
    assert str(target.attrs["arch"]) == "dav-9201"
    assert str(target.attrs["mcpu"]) == "dav-3510"


def test_target_kind_is_authoritative_for_ascend():
    with pytest.raises(AssertionError, match="Target c -keys=ascend is not supported"):
        determine_target("c -keys=ascend", return_object=True)

    c_target = Target({"kind": "c", "keys": ["ascend"]})
    assert not target_is_ascend(c_target)
    assert get_backend("cpu").get_pipeline(c_target).name == "c"
    assert get_backend("cpu").get_device_codegen(c_target).name == "c"


def test_ascend_backend_registries_use_native_kind():
    target = Target("ascend")
    assert get_backend("ascend").get_device_codegen(target).name == "ascend"
    assert set(get_backend("ascend").allowed_execution_backends(target)) == {"cython", "tvm_ffi"}
    assert get_backend("ascend").resolve_execution_backend("auto", target).name == "tvm_ffi"
    assert tvm.ffi.get_global_func("target.build.ascend", allow_missing=True) is not None


def test_native_ascend_kind_drives_backend_identity():
    target = determine_target({"kind": "ascend", "keys": ["custom"]}, return_object=True)
    assert list(target.keys) == ["custom"]
    assert target_is_ascend(target)
    assert get_backend("ascend").get_pipeline(target).name == "ascend"
    assert get_backend("ascend").get_device_codegen(target).name == "ascend"
    assert get_backend("ascend").resolve_execution_backend("auto", target).name == "tvm_ffi"


@pytest.mark.pto
def test_pto_execution_backend_selects_pto_target_variant():
    context = create_backend_context("ascend", "c", "pto")

    assert context.name == "pto"
    assert context.target.kind.name == "ascend"
    assert target_is_pto(context.target)
    assert context.execution_backend.name == "pto"
    assert context.module.get_device_codegen(context.target) is PTO_CODEGEN
    assert tvm.ffi.get_global_func("target.build.tilelang_pto_without_compile", allow_missing=True) is not None


@pytest.mark.pto
def test_pto_execution_backend_preserves_ascend_target_options(monkeypatch):
    monkeypatch.delenv("ASCEND_NPU_ARCH", raising=False)
    context = create_backend_context("ascend", "c", "pto")

    assert context.name == "pto"
    assert str(context.target.attrs["arch"]) == "dav-3510"
    assert target_is_pto(context.target)


def test_auto_execution_backend_keeps_plain_ascend_codegen():
    context = create_backend_context("ascend", "c", "auto")

    assert context.name == "ascend"
    assert not target_is_pto(context.target)
    assert context.execution_backend.name == "tvm_ffi"
    assert context.module.get_device_codegen(context.target).name == "ascend"



@pytest.mark.parametrize(
    ("soc", "arch"),
    [("dav-3510", "dav-3510"), ("dav-9201", "dav-9201"), ("dav-9202", "dav-9202")],
)
def test_soc_environment_selects_frontend_and_compile_arch(monkeypatch, soc, arch):
    from tilelang.ascend.target import resolve_aiv_count, selected_ascend_arch

    monkeypatch.setenv("ASCEND_NPU_ARCH", soc)
    assert selected_ascend_arch() == arch
    assert resolve_aiv_count() == (2 if soc == "dav-3510" else 1)
    assert str(determine_target("ascend", return_object=True).attrs["arch"]) == arch
    assert str(determine_target("pto", return_object=True).attrs["arch"]) == arch


def test_target_arch_is_ignored_in_favor_of_soc_environment(monkeypatch):
    monkeypatch.setenv("ASCEND_NPU_ARCH", "dav-9201")
    for supplied in ("dav-9201", "dav-3510"):
        target = determine_target({"kind": "ascend", "arch": supplied}, return_object=True)
        assert str(target.attrs["arch"]) == "dav-9201"
    target = determine_target(Target({"kind": "ascend", "arch": "dav-3510"}), return_object=True)
    assert str(target.attrs["arch"]) == "dav-9201"
    with pytest.raises(ValueError, match="Unsupported ASCEND_NPU_ARCH"):
        monkeypatch.setenv("ASCEND_NPU_ARCH", "960")
        determine_target("ascend", return_object=True)
