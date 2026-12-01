#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ uint64_t* O) {
  asc_init();
  volatile __ssbuf__ uint32_t *packed = (volatile __ssbuf__ uint32_t *)0;
  for (int32_t i = 0; i < 4; ++i) {
    if ASC_IS_AIC {
      asc_sync_intra_wait(PIPE_S, 0);
      asc_sync_intra_wait(PIPE_S, 16);
      tl::write_gm_bypass_dcache(((__gm__ uint64_t*)O + ((i * 3) + 2)), ((volatile __ssbuf__ uint64_t*)packed)[0]);
      asc_sync_intra_arrive(PIPE_S, 0);
      asc_sync_intra_arrive(PIPE_S, 16);
      asc_sync_intra_wait(PIPE_S, 1);
      asc_sync_intra_wait(PIPE_S, 17);
      asc_sync_intra_arrive(PIPE_S, 1);
      asc_sync_intra_arrive(PIPE_S, 17);
    }
    if ASC_IS_AIV {
      int32_t sid = asc_get_sub_block_id();
      packed[sid] = ((uint32_t)((i + 1) * (sid + 100)));
      asc_sync_intra_arrive(PIPE_S, 0);
      asc_sync_intra_wait(PIPE_S, 0);
      tl::write_gm_bypass_dcache(((__gm__ uint64_t*)O + ((i * 3) + sid)), ((volatile __ssbuf__ uint64_t*)packed)[0]);
      asc_sync_intra_arrive(PIPE_S, 1);
      asc_sync_intra_wait(PIPE_S, 1);
    }
  }
}
