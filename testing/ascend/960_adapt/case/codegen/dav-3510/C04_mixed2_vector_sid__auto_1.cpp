#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(w[8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    }
  }
}
