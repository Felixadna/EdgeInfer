#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>

#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
  // Obtain input at runtime so the compiler cannot constant-fold the instructions.
  const int8_t value = argc == 2 ? static_cast<int8_t>(std::atoi(argv[1])) : 3;
  const int8x16_t a = vdupq_n_s8(value);
  const int8x16_t b = vdupq_n_s8(-2);
  const int32x4_t zero = vdupq_n_s32(0);
  const auto hwcap = getauxval(AT_HWCAP);
  const auto hwcap2 = getauxval(AT_HWCAP2);
  std::cout << "HWCAP=" << hwcap << " HWCAP2=" << hwcap2 << std::endl;
  bool valid = (hwcap & HWCAP_ASIMD) != 0;
  if (hwcap & HWCAP_ASIMDDP) {
    const int32_t dot = vgetq_lane_s32(vdotq_s32(zero, a, b), 0);
    std::cout << "SDOT=" << dot << '\n';
    valid = valid && dot == -8 * value;
  }
  if (hwcap2 & HWCAP2_I8MM) {
    const int32_t matmul = vgetq_lane_s32(vmmlaq_s32(zero, a, b), 0);
    std::cout << "SMMLA=" << matmul << '\n';
    valid = valid && matmul == -16 * value;
  }
  return valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
