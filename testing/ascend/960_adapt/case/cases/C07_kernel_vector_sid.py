from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((32, 64), "float32"), Q: T.Tensor((32, 32), "bfloat16"), K: T.Tensor((64, 32), "bfloat16"), O: T.Tensor((32, 64), "float32")
):
    with T.Kernel(1):  # noqa: SIM117
        with T.Vector() as sid:
            if sid == 0:
                O[0, 0] = 10.0
            if sid == 1:
                O[16, 0] = 20.0
