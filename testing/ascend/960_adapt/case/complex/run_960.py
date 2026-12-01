"""Compile and numerically validate one complex case on a physical Ascend 960."""

import argparse
import fcntl
import importlib.util
import json
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from target_960 import detect_960_arch  # noqa: E402
from bootstrap import add_tilelang_source  # noqa: E402

MANIFEST = json.loads((BASE / "manifest.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=MANIFEST, help="full case name from manifest.json")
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
automatic = config["modes"][0]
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
target = tvm.target.Target({"kind": "ascend", "arch": arch, "keys": ["ascend"]})
try:
    with target:
        spec = importlib.util.spec_from_file_location("complex_960_" + args.case, BASE / "cases" / (args.case + ".py"))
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
    generated = kernel.get_kernel_source()
    source_path = BASE / "runtime_codegen" / arch / (args.case + f"__auto_{int(automatic)}.cpp")
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(generated)
    result["generated_source"] = str(source_path)
    old_source = BASE / "codegen" / arch / (args.case + f"__auto_{int(automatic)}.cpp")
    result["source_matches_saved_codegen"] = generated == old_source.read_text() if old_source.exists() else None

    with open(BASE / "device_validation.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = f"npu:{args.device}"
        torch.manual_seed(319)
        A = torch.randn((128, 128), dtype=torch.float32, device=device) + torch.arange(128, dtype=torch.float32, device=device)[:, None] / 8
        q_row = torch.linspace(0.5, 1.5, 128, dtype=torch.float32, device=device)
        k_row = torch.linspace(0.25, 1.25, 128, dtype=torch.float32, device=device)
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
            raise ValueError(f"Unsupported reference {config['ref']!r}")
        result["max_abs_error"] = float((actual - expected).abs().max().item())
        good = bool(torch.allclose(actual, expected, atol=0.35, rtol=0.003))
        result["observed_head"] = [float(v) for v in actual[:4].cpu()]
        result["expected_head"] = [float(v) for v in expected[:4].cpu()]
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
summary_path = BASE / f"runtime_960_{arch}_summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
summary[key] = result
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps(result, ensure_ascii=False), flush=True)
if result["status"] != "pass":
    sys.exit(1)
