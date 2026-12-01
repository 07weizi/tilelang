import sys

sys.path.insert(0, "/home/g00559402/tilelang-960adapt")
import tilelang
from tilelang import tvm
from tilelang.ascend import language as T

print("before definition target", tvm.target.Target.current(allow_none=True), flush=True)
try:

    @T.prim_func
    def main(A: T.Tensor((16,), "float32"), O: T.Tensor((16,), "float32")):
        with T.Kernel(1):
            u = T.alloc_shared((16,), "float32")
            T.annotate_buffer_versions({u: 1})
            T.annotate_buffer_addresses({u: 0})
            T.copy(A, u)
            T.copy(u, O)

    print("definition ok", flush=True)
    target = tvm.target.Target({"kind": "ascend", "arch": "dav-3510", "keys": ["ascend"]})
    with tvm.transform.PassContext(config={"tl.enable_auto_schedule": True}):
        out = tilelang.lower(main, target=target)
    print("lower ok", len(out.kernel_source), flush=True)
except Exception as e:
    print("error", type(e).__name__, str(e).splitlines()[-1], flush=True)
