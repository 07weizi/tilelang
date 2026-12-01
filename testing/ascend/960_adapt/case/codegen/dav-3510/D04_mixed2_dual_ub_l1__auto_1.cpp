#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/nd2nz_copy.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cbuf__ float *l1 = (__cbuf__ float *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_sync_intra_wait(PIPE_MTE1, 16);
    asc_sync_intra_wait(PIPE_MTE1, 0);
    ascend_gemm_l1<128, 128, 128, 64, true, float>(((__cc__ float*)acc), ((__cbuf__ float*)l1), ((__cbuf__ float*)l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), 16, 64, 1, 64);
      asc_sync_intra_arrive(PIPE_MTE3, 0);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1 + 512)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), 16, 64, 1, 64);
      asc_sync_intra_arrive(PIPE_MTE3, 0);
    }
  }
}
