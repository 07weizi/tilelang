#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 64, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<64, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), ((__cbuf__ bfloat16_t*)buf_dyn_l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 64, 128, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    if (asc_get_sub_block_id() == 0) {
      int32_t sid = asc_get_sub_block_id();
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    }
  }
}
