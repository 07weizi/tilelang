from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        with T.Cube():
            T.copy(Q, q)
            T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
            T.ascend_cross_core_set_flag(4, "PIPE_S", 16)
        with T.Vector() as sid:
            T.ascend_cross_core_wait_flag(4, "PIPE_S", 0)
            O[sid, 0] = T.Cast("float32", sid + 1)
