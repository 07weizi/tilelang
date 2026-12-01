from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        w = T.alloc_shared((128, 128), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], w[sid * 64 : (sid + 1) * 64, :])
        T.copy(w[sid * 64 : (sid + 1) * 64, :], O[sid * 64 : (sid + 1) * 64, :])
