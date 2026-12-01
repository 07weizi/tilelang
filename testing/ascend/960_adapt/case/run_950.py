"""Compile and execute each candidate on the available Ascend 950."""

import fcntl
import importlib.util
import json
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
from bootstrap import add_tilelang_source

add_tilelang_source(BASE)
import torch
import torch_npu  # noqa: F401
import tilelang
from tilelang import tvm

manifest = json.loads((BASE / "manifest.json").read_text())
summary_path = BASE / "runtime_950_summary.json"
results = json.loads(summary_path.read_text()) if summary_path.exists() else {}
target = tvm.target.Target({"kind": "ascend", "arch": "dav-3510", "keys": ["ascend"]})
for name, config in manifest.items():
    for automatic in config["modes"]:
        key = f"{name}__auto_{int(automatic)}"
        if len(sys.argv) > 1 and sys.argv[1] != name:
            continue
        result = {"case": name, "auto": automatic, "reference": config["ref"]}
        try:
            with target:
                spec = importlib.util.spec_from_file_location("runtime_" + key, BASE / "cases" / (name + ".py"))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            kernel = tilelang.compile(
                module.main,
                target=target,
                out_idx=-1,
                execution_backend="tvm_ffi" if config["ref"] == "ss_sync" else "cython",
                pass_configs={"tl.enable_auto_schedule": automatic},
            )
            source = BASE / "codegen" / "dav-3510" / (name + f"__auto_{int(automatic)}.cpp")
            result["source_matches_codegen"] = source.exists() and kernel.get_kernel_source() == source.read_text()
            result["compile"] = "ok"
            with open(BASE / "device_validation.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                torch.npu.set_device(0)
                if config["ref"] == "ss_sync":
                    actual = kernel()
                    expected = torch.tensor(
                        [[(i + 1) * 100 + (((i + 1) * 101) << 32)] * 3 for i in range(4)],
                        dtype=torch.uint64,
                        device="npu",
                    )
                    torch.npu.synchronize()
                    good = bool(torch.equal(actual, expected))
                    result["max_abs_error"] = 0 if good else None
                else:
                    rows, cols = (32, 64) if config["ref"] == "sid_points" else (128, 128)
                    torch.manual_seed(319)
                    A = torch.randn((rows, cols), dtype=torch.float32, device="npu")
                    Q = torch.ones((rows, 32), dtype=torch.bfloat16, device="npu")
                    K = torch.ones((cols, 32), dtype=torch.bfloat16, device="npu")
                    actual = kernel(A, Q, K)
                    torch.npu.synchronize()
                    if config["ref"] in ("vf_rows", "vf4_rows"):
                        limit = 4 if config["ref"] == "vf4_rows" else 2
                        expected = A[:limit, :64] * 2
                        actual_slice = actual[:limit, :64]
                        max_error = float((actual_slice - expected).abs().max().item())
                        result["max_abs_error"] = max_error
                        good = bool(torch.allclose(actual_slice, expected, atol=1e-4, rtol=1e-4))
                    elif config["ref"] in ("sid_points", "sync_points"):
                        values = (
                            [float(actual[0, 0].item()), float(actual[16, 0].item())]
                            if config["ref"] == "sid_points"
                            else [
                                float(actual[0, 0].item()),
                                float(actual[1, 0].item()),
                            ]
                        )
                        good = values == ([10.0, 20.0] if config["ref"] == "sid_points" else [1.0, 2.0])
                        result["observed"] = values
                    else:
                        expected = (
                            A
                            if config["ref"] == "A"
                            else (
                                Q.float() @ K.float().T
                                if config["ref"] == "QK"
                                else (
                                    torch.cat(
                                        ((Q.float() @ K.float().T)[:64, :], A[64:, :]),
                                        dim=0,
                                    )
                                    if config["ref"] == "mixed_half"
                                    else A @ A.T
                                )
                            )
                        )
                        difference = (actual - expected).abs()
                        max_error = float(difference.max().item())
                        result["max_abs_error"] = max_error
                        tolerance = 0.2 if config["ref"] == "AAT" else 1e-4
                        good = bool(torch.allclose(actual, expected, atol=tolerance, rtol=tolerance))
                fcntl.flock(lock, fcntl.LOCK_UN)
            result.update({"run": "ok", "equal_reference": good})
        except Exception as exc:
            result.update(
                {
                    "status": "error",
                    "error": type(exc).__name__ + ": " + str(exc).splitlines()[-1],
                }
            )
            err = BASE / "runtime_errors" / (key + ".txt")
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(traceback.format_exc())
            result["traceback"] = str(err)
        results[key] = result
        summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(
            key,
            result.get("compile"),
            result.get("run"),
            result.get("equal_reference"),
            result.get("max_abs_error"),
            result.get("error"),
            flush=True,
        )
