from tilelang.ascend import language as T


@T.prim_func
def main(O: T.Tensor((4, 3), "uint64")):
    with T.Kernel(1):
        words = T.alloc_ss((2,), "uint32")
        packed = T.view(words, shape=(1,), dtype="uint64")
        for i in T.serial(4):
            with T.Cube():
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 0)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 16)
                O[i, 2] = packed[0]
                T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                T.ascend_cross_core_set_flag(4, "PIPE_S", 16)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 17)
                T.ascend_cross_core_set_flag(4, "PIPE_S", 1)
                T.ascend_cross_core_set_flag(4, "PIPE_S", 17)
            with T.Vector() as sid:
                words[sid] = T.Cast("uint32", (i + 1) * (100 + sid))
                T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 0)
                O[i, sid] = packed[0]
                T.ascend_cross_core_set_flag(4, "PIPE_S", 1)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", 1)
