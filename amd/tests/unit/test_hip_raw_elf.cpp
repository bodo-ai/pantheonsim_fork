// Issue #772: a program (rocBLAS's Tensile libraries, ROCm 10.2) can register one raw ELF code object with __hipRegisterFatBinary instead of
// a clang offload bundle. The simulator refused it ("not a clang offload bundle", hipErrorInvalidImage) though hipModuleLoadData reads the
// same image. The code object is amd/tests/data/asm_dot2.gfx1030.o (kernel dot2: v_dot2_f32_f16 and v_dot2c_f32_f16 on a, b, c at in + 16 t, results at
// out + 16 t). Registered on a gfx1030 device it launches and gives the card's sums; on a gfx942 device it is refused by name, as a bundle with no
// code for the device is (hipErrorNoBinaryForGpu), and no longer called a non-bundle.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#include "vgpu_hip.h"

struct Dim3 { uint32_t x, y, z; };
extern "C" {
void** __hipRegisterFatBinary(const void* data);
void __hipRegisterFunction(void** modules, const void* host_function, char* device_function, const char* device_name, unsigned int thread_limit, void* tid,
                           void* bid, void* block_dim, void* grid_dim, int* wsize);
hipError_t hipLaunchKernel(const void* host_function, Dim3 grid, Dim3 block, void** args, size_t shared, hipStream_t stream);
}

namespace {
struct Wrapper { uint32_t magic, version; const void* binary; const void* unused; };
int failures = 0;
void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) ++failures;
}
char g_host_function;   // its address stands for the kernel
}  // namespace

int main() {
  const std::string path = std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/asm_dot2.gfx1030.o";
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::printf("FAIL no code object at %s\n", path.c_str());
    return 1;
  }
  static const std::string image((std::istreambuf_iterator<char>(in)), {});
  static const Wrapper wrapper{0x48495046, 1, image.data(), nullptr};
  void** handle = __hipRegisterFatBinary(&wrapper);
  check(handle != nullptr, "a raw ELF code object registers");
  __hipRegisterFunction(handle, &g_host_function, const_cast<char*>("dot2"), "dot2", 0xffffffffu, nullptr, nullptr, nullptr, nullptr, nullptr);

  // 64 work-items: a = (1.0, 1.0), b = (1.0, 2.0), c = 0.5 + t: 1 + 2 + c.
  uint32_t host_in[64 * 4], host_out[64 * 4] = {};
  for (uint32_t t = 0; t < 64; ++t) {
    const float c = 0.5f + static_cast<float>(t);
    std::memcpy(&host_in[4 * t + 2], &c, 4);
    host_in[4 * t] = 0x3c003c00u;
    host_in[4 * t + 1] = 0x40003c00u;
    host_in[4 * t + 3] = 0;
  }
  void *din = nullptr, *dout = nullptr;
  check(hipMalloc(&din, sizeof host_in) == hipSuccess && hipMalloc(&dout, sizeof host_out) == hipSuccess, "device buffers");
  check(hipMemcpy(din, host_in, sizeof host_in, hipMemcpyHostToDevice) == hipSuccess, "copy in");
  void* args[2] = {&din, &dout};
  const hipError_t launched = hipLaunchKernel(&g_host_function, Dim3{1, 1, 1}, Dim3{64, 1, 1}, args, 0, nullptr);
  const char* want_launch = std::getenv("VGPU_GPU") && std::string(std::getenv("VGPU_GPU")).find("rx6800") != std::string::npos ? "gfx1030" : "other";
  if (std::string(want_launch) == "gfx1030") {
    check(launched == hipSuccess && hipDeviceSynchronize() == hipSuccess, "it launches on a gfx1030 device");
    check(hipMemcpy(host_out, dout, sizeof host_out, hipMemcpyDeviceToHost) == hipSuccess, "copy out");
    bool same = true;
    for (uint32_t t = 0; t < 64; ++t) {
      const float want = 3.0f + (0.5f + static_cast<float>(t));
      float got0, got1;
      std::memcpy(&got0, &host_out[4 * t], 4);
      std::memcpy(&got1, &host_out[4 * t + 1], 4);
      same = same && got0 == want && got1 == want;
    }
    check(same, "v_dot2_f32_f16 and v_dot2c_f32_f16 give 3 + c on every work-item");
  } else {
    std::printf("launch returned %d\n", static_cast<int>(launched));
    check(launched == hipErrorNoBinaryForGpu, "on another architecture it is refused as having no code for the device, not as a non-bundle");
  }
  return failures ? 1 : 0;
}
