from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64,), "float32")
        v = T.alloc_shared((64,), "float32")
        with T.Vector() as sid:
            T.copy(A[sid, 0:64], u)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                x = T.simd.vld(u[0])
                y = T.simd.vadd(x, x)
                T.simd.vsts(v[0], y)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(v, O[sid, 0:64])
