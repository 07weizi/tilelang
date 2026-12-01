from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((128, 128), "float32")
        row_sum = T.alloc_shared((128,), "float32")
        T.copy(A, u)
        with T.SimdVF():
            T.reduce_sum(u, row_sum, dim=1)
        T.copy(row_sum, O)
