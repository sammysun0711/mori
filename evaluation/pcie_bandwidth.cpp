// CPU <-> GPU PCIe benchmark, using explicitly NUMA-bound, pinned host memory.
// Like hip_peer_reference.cpp: 64 streams, one copy/event/spin-wait at a time.
#include <hip/hip_runtime.h>
#include <numaif.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define HIP(call) do { hipError_t e = (call); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
  try {
    if (argc < 3 || argc > 7) {
      std::fprintf(stderr, "Usage: %s GPU h2d|d2h [iterations=1000] [warmup=100] [streams=64] [numa=0]\n", argv[0]);
      return 2;
    }
    const int gpu = std::stoi(argv[1]);
    const std::string direction = argv[2];
    const int iters = argc > 3 ? std::stoi(argv[3]) : 1000;
    const int warmup = argc > 4 ? std::stoi(argv[4]) : 100;
    const int nstreams = argc > 5 ? std::stoi(argv[5]) : 64;
    const int node = argc > 6 ? std::stoi(argv[6]) : 0;
    if ((direction != "h2d" && direction != "d2h") || gpu < 0 || iters < 1 ||
        warmup < 0 || nstreams < 1 || node < 0 || node >= int(8 * sizeof(unsigned long)))
      throw std::invalid_argument("Invalid benchmark arguments");
    constexpr size_t max_size = 256ul << 20;
    const bool h2d = direction == "h2d";
    const long page_size = sysconf(_SC_PAGESIZE);

    // Bind this exact anonymous mapping before touching it, then verify every page.
    void* host = mmap(nullptr, max_size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host == MAP_FAILED) throw std::runtime_error(std::strerror(errno));
    const unsigned long mask = 1ul << node;
    if (mbind(host, max_size, MPOL_BIND, &mask, 8 * sizeof(mask), 0) != 0)
      throw std::runtime_error(std::string("mbind: ") + std::strerror(errno));
    // Keep placement and registration predictable across repetitions.
    if (madvise(host, max_size, MADV_NOHUGEPAGE) != 0)
      throw std::runtime_error(std::string("madvise: ") + std::strerror(errno));
    std::vector<unsigned char> expected(max_size), actual(h2d ? max_size : 0);
    for (size_t i = 0; i < max_size; ++i) expected[i] = (i * 13 + i / 251) % 251;
    std::memcpy(host, expected.data(), max_size);
    const size_t npages = max_size / page_size;
    std::vector<void*> pages(npages);
    std::vector<int> locations(npages, -1);
    for (size_t i = 0; i < npages; ++i)
      pages[i] = static_cast<unsigned char*>(host) + i * page_size;
    if (move_pages(0, npages, pages.data(), nullptr, locations.data(), 0) != 0)
      throw std::runtime_error(std::string("move_pages query: ") + std::strerror(errno));
    if (std::any_of(locations.begin(), locations.end(), [node](int n) { return n != node; }))
      throw std::runtime_error("Host pages are not all on the requested NUMA node");
    std::fprintf(stderr, "Host allocation: %zu B, %zu pages, all on NUMA node %d, page size %ld\n",
                 max_size, npages, node, page_size);

    HIP(hipSetDevice(gpu));
    char bus[32]{};
    HIP(hipDeviceGetPCIBusId(bus, sizeof(bus), gpu));
    std::fprintf(stderr, "HIP GPU %d, PCI %s, direction %s, pinned with hipHostRegister\n",
                 gpu, bus, direction.c_str());
    HIP(hipHostRegister(host, max_size, hipHostRegisterDefault));
    void* device;
    HIP(hipMalloc(&device, max_size));
    std::vector<hipStream_t> streams(nstreams);
    for (auto& s : streams) HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t event;
    HIP(hipEventCreateWithFlags(&event, hipEventDisableTiming));

    using Clock = std::chrono::steady_clock;
    size_t seq = 0;
    std::puts("gpu,direction,streams,numa_node,verified_host_pages,size_bytes,iters,warmup,total_us,avg_bw_gbs,latency_us,validation");
    for (size_t size : {size_t(1024), size_t(65536), size_t(1048576),
                       size_t(16777216), size_t(67108864), max_size}) {
      // Opposite source/destination patterns ensure validation catches a no-op.
      std::memcpy(host, expected.data(), size);
      if (h2d) {
        HIP(hipMemset(device, 255, size));
      } else {
        HIP(hipMemcpy(device, host, size, hipMemcpyHostToDevice));
        std::memset(host, 255, size);
      }
      auto transfer = [&] {
        auto stream = streams[seq++ % streams.size()];
        HIP(hipMemcpyAsync(h2d ? device : host, h2d ? host : device, size,
                           h2d ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost, stream));
        HIP(hipEventRecord(event, stream));
        hipError_t status;
        while ((status = hipEventQuery(event)) == hipErrorNotReady) {}
        HIP(status);
      };
      for (int i = 0; i < warmup; ++i) transfer();
      double min_us = 1e99;
      const auto start = Clock::now();
      for (int i = 0; i < iters; ++i) {
        const auto t = Clock::now();
        transfer();
        min_us = std::min(min_us, std::chrono::duration<double, std::micro>(Clock::now() - t).count());
      }
      const double total_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
      const double us = total_us / iters;
      if (h2d) HIP(hipMemcpy(actual.data(), device, size, hipMemcpyDeviceToHost));
      if (std::memcmp(h2d ? actual.data() : host, expected.data(), size) != 0)
        throw std::runtime_error("Data validation failed at size " + std::to_string(size));
      std::printf("%d,%s,%d,%d,%zu,%zu,%d,%d,%.6f,%.6f,%.6f,OK\n",
                  gpu, direction.c_str(), nstreams, node, npages, size, iters, warmup,
                  total_us, size / us / 1000, us);
      std::fflush(stdout);
      if (min_us < 0) return 4;  // Retain the same per-iteration clocks as the XGMI reference.
    }
    HIP(hipEventDestroy(event));
    for (auto s : streams) HIP(hipStreamDestroy(s));
    HIP(hipFree(device));
    HIP(hipHostUnregister(host));
    if (munmap(host, max_size) != 0) throw std::runtime_error(std::strerror(errno));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
