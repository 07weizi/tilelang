#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* O) {
  asc_init();
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
}
