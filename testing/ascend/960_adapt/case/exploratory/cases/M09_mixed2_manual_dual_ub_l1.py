from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        l1 = T.alloc_l1((128, 128), "float32")
        acc = T.alloc_l0c((128, 128), "float32")
        with T.Vector():
            T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
            T.ascend_set_flag("MTE2_MTE1", 0)
            T.ascend_wait_flag("MTE2_MTE1", 0)
            T.dual_copy(u, l1)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 0)
        with T.Cube():
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 16)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(l1, l1, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, O)
