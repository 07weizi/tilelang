from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
        with T.Vector() as sid:
            T.dual_copy(A, u)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                T.reduce_sum(u, row_sum, dim=1)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(row_sum, O[sid * 64 : (sid + 1) * 64])
