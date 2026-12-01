#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  int32_t sid = 0;
  __cbuf__ bfloat16_t *q = (__cbuf__ bfloat16_t *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)q), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_intra_arrive(PIPE_S, 0);
    asc_sync_intra_arrive(PIPE_S, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_S, 0);
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1p+0f/*1.000000e+00*/));
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 128), float(0x1p+1f/*2.000000e+00*/));
  }
}
