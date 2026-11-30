/*!
 * \file tl/ascend/target_utils.h
 * \brief Ascend target attribute helpers.
 */

#ifndef TVM_TL_ASCEND_TARGET_UTILS_H_
#define TVM_TL_ASCEND_TARGET_UTILS_H_

#include <cstdint>

#include "support/check.h"
#include <tvm/runtime/data_type.h>
#include <tvm/target/target.h>

namespace tvm {
namespace tl {

constexpr int64_t kAscendUBMemoryBytes = 248 * 1024;
constexpr int64_t kAscendSimtContextBytes = 32 * 1024;
constexpr int64_t kAscendL1MemoryBytes = 512 * 1024;
constexpr int64_t kAscendL0ABMemoryBytes = 64 * 1024;
constexpr int64_t kAscendL0CMemoryBytes = 256 * 1024;
constexpr int64_t kAscendSSMemoryBytes = 3 * 1024;

// Host-side specifications selected at kernel compilation time. Sizes are
// bytes and rates are bytes/cycle; all profiles are compiled into libtilelang.
struct AscendHardwareConfig {
  int64_t ub_bytes{kAscendUBMemoryBytes};
  int64_t l1_bytes{kAscendL1MemoryBytes};
  int64_t l0ab_bytes{kAscendL0ABMemoryBytes};
  int64_t l0c_bytes{kAscendL0CMemoryBytes};
  int64_t ss_bytes{kAscendSSMemoryBytes};
  int cube_m{16};
  int cube_n{16};
  int cube_k{16};
  int64_t l1_to_l0a_bytes_per_cycle{256};
  int64_t l1_to_l0b_bytes_per_cycle{256};
  int64_t l0c_to_ub_bytes_per_cycle{128};
  int64_t ub_to_l1_bytes_per_cycle{256};
  int64_t ub_to_gm_bytes_per_cycle{115};
};

inline constexpr AscendHardwareConfig kAscend950Hardware{};
inline constexpr AscendHardwareConfig kAscend960DTHardware = [] {
  auto config = kAscend950Hardware;
  config.ub_bytes = 376 * 1024;
  config.ub_to_l1_bytes_per_cycle = 128;
  config.ub_to_gm_bytes_per_cycle = 128;
  // Confirmed unchanged: L1/L0A/L0B/L0C, M/N/K and L1->L0A/B, L0C->UB.
  // Other limits (SS, SIMT reservation, alignment) provisionally inherit 950.
  return config;
}();
inline constexpr AscendHardwareConfig kAscend960PRHardware = [] {
  auto config = kAscend960DTHardware;
  config.l0c_bytes = 512 * 1024;
  return config;
}();

inline ffi::String GetAscendArch(Target target) {
  if (!target.defined())
    return "";
  return target->GetAttr<ffi::String>("arch").value_or(
      target->GetAttr<ffi::String>("mcpu").value_or(""));
}
inline bool TargetIsAscend960(Target target) {
  auto arch = GetAscendArch(target);
  return arch == "dav-9201" || arch == "dav-9202";
}

inline const AscendHardwareConfig &GetAscendHardwareConfig(Target target) {
  ICHECK(target.defined() && target->kind->name == "ascend")
      << "Ascend hardware queries require an explicit Ascend Target";
  auto arch = GetAscendArch(target);
  if (arch == "dav-9201")
    return kAscend960DTHardware;
  if (arch == "dav-9202")
    return kAscend960PRHardware;
  ICHECK(arch == "dav-3510") << "Unsupported or missing Ascend arch: " << arch
                             << "; specify dav-3510, dav-9201 or dav-9202";
  return kAscend950Hardware;
}
inline int64_t GetAscendMemoryBytes(const std::string &scope, Target target) {
  const auto &config = GetAscendHardwareConfig(target);
  if (scope == "shared.dyn" || scope == "shared")
    return config.ub_bytes;
  if (scope == "shared.l1")
    return config.l1_bytes;
  if (scope == "shared.l0a" || scope == "shared.l0b")
    return config.l0ab_bytes;
  if (scope == "shared.l0c")
    return config.l0c_bytes;
  if (scope == "shared.ss")
    return config.ss_bytes;
  return 0;
}

bool TargetIsAscend(Target target);
// Whether the target selects PTO codegen within the Ascend architecture
// ("ascend" kind + "pto" in target keys). Mirrors Python target_is_pto.
bool TargetIsPTO(Target target);
bool IsAscendVectorizableFP8(DataType dtype);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TARGET_UTILS_H_
