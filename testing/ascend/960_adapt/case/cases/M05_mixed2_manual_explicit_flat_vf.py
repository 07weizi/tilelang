from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u1 = T.alloc_shared((64,), "float32")
        v1 = T.alloc_shared((64,), "float32")
        u2 = T.alloc_shared((64,), "float32")
        v2 = T.alloc_shared((64,), "float32")
        with T.Vector():
            T.copy(A[sid, 0:64], u1)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                x = T.simd.vld(u1[0])
                y = T.simd.vadd(x, x)
                T.simd.vsts(v1[0], y)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(v1, O[sid, 0:64])
        T.copy(A[sid + 2, 0:64], u2)
        T.ascend_set_flag("MTE2_V", 1)
        T.ascend_wait_flag("MTE2_V", 1)
        with T.SimdVF():
            x = T.simd.vld(u2[0])
            y = T.simd.vadd(x, x)
            T.simd.vsts(v2[0], y)
        T.ascend_set_flag("V_MTE3", 1)
        T.ascend_wait_flag("V_MTE3", 1)
        T.copy(v2, O[sid + 2, 0:64])
