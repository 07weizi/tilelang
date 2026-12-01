from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        row_max = T.alloc_shared((64,), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
        with T.SimdVF():
            T.reduce_max(u, row_max, dim=1)
        T.copy(row_max, O[sid * 64 : (sid + 1) * 64])
