from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=1) as (bx, sid):
        q = T.alloc_l1((64, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((64, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        T.copy(Q[0:64, :], q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O[0:64, :])
        T.copy(A[64:128, :], u)
        T.copy(u, O[64:128, :])
