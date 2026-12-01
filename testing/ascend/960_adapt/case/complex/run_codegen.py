"""Generate AscendC sources from each literal front-end case on 950/960 targets."""

import hashlib
import importlib.util
import os
import json
import sys
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
from bootstrap import add_tilelang_source

add_tilelang_source(BASE)
import tilelang
from tilelang import tvm

manifest = json.loads((BASE / "manifest.json").read_text())
results = json.loads((BASE / "codegen_summary.json").read_text()) if (BASE / "codegen_summary.json").exists() else {}
for name, config in manifest.items():
    if os.environ.get("CASE_FILTER") and name != os.environ["CASE_FILTER"]:
        continue
    for arch in ("dav-3510", "dav-9201", "dav-9202"):
        for automatic in config["modes"]:
            key = f"{name}__{arch}__auto_{int(automatic)}"
            target = tvm.target.Target({"kind": "ascend", "arch": arch, "keys": ["ascend"]})
            try:
                with target:
                    spec = importlib.util.spec_from_file_location("case_" + key.replace("-", "_"), BASE / "cases" / (name + ".py"))
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                with tvm.transform.PassContext(config={"tl.enable_auto_schedule": automatic}):
                    output = tilelang.lower(module.main, target=target)
                source = output.kernel_source
                path = BASE / "codegen" / arch / (name + f"__auto_{int(automatic)}.cpp")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
                results[key] = {
                    "status": "ok",
                    "source": str(path),
                    "sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "bytes": len(source),
                    "launch": [line.strip() for line in source.splitlines() if "__global__" in line],
                }
            except Exception as exc:
                path = BASE / "errors" / arch / (name + f"__auto_{int(automatic)}.txt")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(traceback.format_exc())
                results[key] = {
                    "status": "error",
                    "error": type(exc).__name__ + ": " + str(exc).splitlines()[-1],
                    "traceback": str(path),
                }
            print(
                key,
                results[key]["status"],
                results[key].get("launch", results[key].get("error")),
                flush=True,
            )
            (BASE / "codegen_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
