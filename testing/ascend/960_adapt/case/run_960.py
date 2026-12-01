"""Compile and numerically validate one matrix case on a physical Ascend 960."""

import argparse
import fcntl
import importlib.util
import json
import sys
import traceback
from pathlib import Path

from target_960 import detect_960_arch
from bootstrap import add_tilelang_source

BASE = Path(__file__).resolve().parent
MANIFEST = json.loads((BASE / "manifest.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=MANIFEST, help="case name from manifest.json")
parser.add_argument("--arch", choices=("auto", "dav-9201", "dav-9202"), default="auto")
parser.add_argument("--device", type=int, default=0, help="NPU device index")
parser.add_argument(
    "--repo",
    type=Path,
    help="locally built tilelang-960adapt checkout; otherwise use the installed tilelang",
)
args = parser.parse_args()
add_tilelang_source(BASE, args.repo)

arch, soc_name = detect_960_arch(args.device, args.arch)
import tilelang  # noqa: E402
from tilelang import libinfo, tvm  # noqa: E402
import torch  # noqa: E402

lib_path = libinfo.find_lib_path("tilelang")
config = MANIFEST[args.case]
summary_path = BASE / f"runtime_960_{arch}_summary.json"
results = json.loads(summary_path.read_text()) if summary_path.exists() else {}
target = tvm.target.Target({"kind": "ascend", "arch": arch, "keys": ["ascend"]})

failed = False
for automatic in config["modes"]:
    key = f"{args.case}__auto_{int(automatic)}"
    result = {
        "case": args.case,
        "auto": automatic,
        "reference": config["ref"],
        "arch": arch,
        "soc_name": soc_name,
        "device": args.device,
        "tilelang_source": tilelang.__file__,
        "tilelang_lib": lib_path,
        "compile": "not_run",
        "run": "not_run",
    }
    try:
        with target:
            spec = importlib.util.spec_from_file_location("runtime_960_" + key, BASE / "cases" / (args.case + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        kernel = tilelang.compile(
            module.main,
            target=target,
            out_idx=-1,
            execution_backend="tvm_ffi" if config["ref"] == "ss_sync" else "cython",
            pass_configs={"tl.enable_auto_schedule": automatic},
        )
        result["compile"] = "ok"
        generated = kernel.get_kernel_source()
        source_path = BASE / "runtime_codegen" / arch / (args.case + f"__auto_{int(automatic)}.cpp")
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(generated)
        result["generated_source"] = str(source_path)
        old_source = BASE / "codegen" / arch / (args.case + f"__auto_{int(automatic)}.cpp")
        result["source_matches_saved_codegen"] = generated == old_source.read_text() if old_source.exists() else None

        with open(BASE / "device_validation.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if config["ref"] == "ss_sync":
                actual = kernel()
                expected = torch.tensor(
                    [[(i + 1) * 100 + (((i + 1) * 101) << 32)] * 3 for i in range(4)],
                    dtype=torch.uint64,
                    device=f"npu:{args.device}",
                )
                torch.npu.synchronize()
                good = bool(torch.equal(actual, expected))
                result["max_abs_error"] = 0 if good else None
            else:
                rows, cols = (32, 64) if config["ref"] == "sid_points" else (128, 128)
                torch.manual_seed(319)
                device = f"npu:{args.device}"
                A = torch.randn((rows, cols), dtype=torch.float32, device=device)
                Q = torch.ones((rows, 32), dtype=torch.bfloat16, device=device)
                K = torch.ones((cols, 32), dtype=torch.bfloat16, device=device)
                actual = kernel(A, Q, K)
                torch.npu.synchronize()
                if config["ref"] in ("vf_rows", "vf4_rows"):
                    limit = 4 if config["ref"] == "vf4_rows" else 2
                    observed = actual[:limit, :64]
                    expected = A[:limit, :64] * 2
                    good = bool(torch.allclose(observed, expected, atol=1e-4, rtol=1e-4))
                    result["max_abs_error"] = float((observed - expected).abs().max().item())
                elif config["ref"] in ("sid_points", "sync_points"):
                    values = (
                        [float(actual[0, 0].item()), float(actual[16, 0].item())]
                        if config["ref"] == "sid_points"
                        else [float(actual[0, 0].item()), float(actual[1, 0].item())]
                    )
                    result["observed"] = values
                    good = values == ([10.0, 20.0] if config["ref"] == "sid_points" else [1.0, 2.0])
                else:
                    ref = config["ref"]
                    if ref == "A":
                        expected = A
                    elif ref == "QK":
                        expected = Q.float() @ K.float().T
                    elif ref == "mixed_half":
                        expected = torch.cat(((Q.float() @ K.float().T)[:64, :], A[64:, :]), dim=0)
                    elif ref == "AAT":
                        expected = A @ A.T
                    else:
                        raise ValueError(f"Unsupported reference {ref!r}")
                    result["max_abs_error"] = float((actual - expected).abs().max().item())
                    tolerance = 0.2 if ref == "AAT" else 1e-4
                    good = bool(torch.allclose(actual, expected, atol=tolerance, rtol=tolerance))
            fcntl.flock(lock, fcntl.LOCK_UN)
        result["run"] = "ok"
        result["equal_reference"] = good
        result["status"] = "pass" if good else "mismatch"
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[-1]}"
        error_path = BASE / "runtime_errors" / arch / (key + ".txt")
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(traceback.format_exc())
        result["traceback"] = str(error_path)
    results[key] = result
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    failed |= result["status"] != "pass"
if failed:
    sys.exit(1)
