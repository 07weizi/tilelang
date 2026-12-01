"""Compile and numerically validate one complex case per process on Ascend 950."""

import fcntl
import importlib.util
import json
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from bootstrap import add_tilelang_source

add_tilelang_source(BASE)
import tilelang
import torch
import torch_npu  # noqa: F401
from tilelang import tvm

manifest = json.loads((BASE / "manifest.json").read_text())
name = sys.argv[1]
config = manifest[name]
automatic = config["modes"][0]
key = f"{name}__auto_{int(automatic)}"
result = {"case": name, "auto": automatic, "reference": config["ref"]}
target = tvm.target.Target({"kind": "ascend", "arch": "dav-3510", "keys": ["ascend"]})

try:
    with target:
        spec = importlib.util.spec_from_file_location("complex_" + name, BASE / "cases" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    kernel = tilelang.compile(
        module.main,
        target=target,
        out_idx=-1,
        execution_backend="cython",
        pass_configs={"tl.enable_auto_schedule": automatic},
    )
    result["compile"] = "ok"
    source = BASE / "codegen" / "dav-3510" / (name + f"__auto_{int(automatic)}.cpp")
    result["source_matches_codegen"] = source.exists() and kernel.get_kernel_source() == source.read_text()
    with open(BASE / "device_validation.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.npu.set_device(0)
        torch.manual_seed(319)
        A = torch.randn((128, 128), dtype=torch.float32, device="npu") + torch.arange(128, dtype=torch.float32, device="npu")[:, None] / 8
        q_row = torch.linspace(0.5, 1.5, 128, dtype=torch.float32, device="npu")
        k_row = torch.linspace(0.25, 1.25, 128, dtype=torch.float32, device="npu")
        Q = q_row[:, None].expand(128, 32).contiguous().to(torch.bfloat16)
        K = k_row[:, None].expand(128, 32).contiguous().to(torch.bfloat16)
        actual = kernel(A, Q, K)
        torch.npu.synchronize()
        if config["ref"] == "sum_a":
            expected = A.sum(dim=1)
        elif config["ref"] == "max_a":
            expected = A.max(dim=1).values
        elif config["ref"] == "sum_qk":
            expected = (Q.float() @ K.float().T).sum(dim=1)
        else:
            raise ValueError(config["ref"])
        diff = (actual - expected).abs()
        result["max_abs_error"] = float(diff.max().item())
        result["equal_reference"] = bool(torch.allclose(actual, expected, atol=0.35, rtol=0.003))
        result["run"] = "ok"
        result["observed_head"] = [float(v) for v in actual[:4].cpu()]
        result["expected_head"] = [float(v) for v in expected[:4].cpu()]
        fcntl.flock(lock, fcntl.LOCK_UN)
except Exception as exc:
    result["status"] = "error"
    result["error"] = type(exc).__name__ + ": " + str(exc).splitlines()[-1]
    err = BASE / "runtime_errors" / (key + ".txt")
    err.parent.mkdir(parents=True, exist_ok=True)
    err.write_text(traceback.format_exc())
    result["traceback"] = str(err)

summary_path = BASE / "runtime_950_summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
summary[key] = result
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps(result, ensure_ascii=False), flush=True)
