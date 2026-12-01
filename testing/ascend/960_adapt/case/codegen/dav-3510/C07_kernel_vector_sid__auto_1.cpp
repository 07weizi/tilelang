#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* O) {
  asc_init();
  if ASC_IS_AIV {
    if ASC_IS_AIV {
      int32_t sid = asc_get_sub_block_id();
      if (sid == 0) {
        tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
      }
      if (sid == 1) {
        tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
      }
    }
  }
}
