#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat) + (int64_t)64)])), 0, mask);
  }
}

extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 1);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_V, 1);
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_sync_intra_wait(PIPE_V, 0);
    main_kernel_simd_vf_0_1(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
  }
}
