from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
        with T.Cube():
            T.copy(Q, q)
            T.copy(K, k)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.dual_copy(acc, u)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
        with T.Vector():
            T.ascend_cross_core_wait_flag(4, "PIPE_V", sid * 16)
            with T.SimdVF():
                T.reduce_sum(u, row_sum, dim=1)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(row_sum, O[sid * 64 : (sid + 1) * 64])
