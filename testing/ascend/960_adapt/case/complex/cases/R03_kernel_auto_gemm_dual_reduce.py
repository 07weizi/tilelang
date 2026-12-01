from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.dual_copy(acc, u)
        with T.SimdVF():
            T.reduce_sum(u, row_sum, dim=1)
        T.dual_copy(row_sum, O)
