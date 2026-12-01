from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64, 128), "float32")
        with T.Vector() as sid:
            T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.dual_copy(u, O)
