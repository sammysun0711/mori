// Direct HIP reference: same stop-and-wait copy/event/query mechanism as MORI.
// This is a single-process reference, not a measurement of IPC setup overhead.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP(call) do { hipError_t e = (call); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--help") == 0) {
    std::printf("Usage: %s [source=0] [destination=1] [streams=64] [iters=1000] [warmup=100]\n", argv[0]);
    return 0;
  }
  const int src = argc > 1 ? std::atoi(argv[1]) : 0;
  const int dst = argc > 2 ? std::atoi(argv[2]) : 1;
  const int nstreams = argc > 3 ? std::atoi(argv[3]) : 64;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 1000;
  const int warmup = argc > 5 ? std::atoi(argv[5]) : 100;
  if (argc > 6 || src < 0 || dst < 0 || src == dst || nstreams < 1 || iters < 1 || warmup < 0) {
    std::fprintf(stderr, "Invalid benchmark arguments; use --help\n");
    return 2;
  }
  constexpr size_t max_size = 256ul << 20;
  void *source, *target;
  HIP(hipSetDevice(src));
  HIP(hipMalloc(&source, max_size));
  HIP(hipSetDevice(dst));
  HIP(hipMalloc(&target, max_size));
  for (int a : {src, dst}) {
    HIP(hipSetDevice(a));
    int peer = a == src ? dst : src;
    int access = 0;
    HIP(hipDeviceCanAccessPeer(&access, a, peer));
    if (!access) return 2;
    HIP(hipDeviceEnablePeerAccess(peer, 0));
  }
  HIP(hipSetDevice(dst));
  std::vector<hipStream_t> streams(nstreams);
  for (auto& s : streams) HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  hipEvent_t event;
  HIP(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  std::vector<unsigned char> expected(max_size), actual(max_size);
  for (size_t i = 0; i < max_size; ++i) expected[i] = (i * 13 + i / 251) % 251;
  HIP(hipMemcpy(source, expected.data(), max_size, hipMemcpyHostToDevice));
  using Clock = std::chrono::steady_clock;
  size_t seq = 0;
  std::puts("source,destination,streams,size_bytes,iters,avg_bw_gbs,batch_latency_us,validation");
  for (size_t size : {size_t(1024), size_t(65536), size_t(1048576), size_t(67108864), max_size}) {
    HIP(hipMemset(target, 255, size));
    auto transfer = [&] {
      auto stream = streams[seq++ % streams.size()];
      HIP(hipMemcpyPeerAsync(target, dst, source, src, size, stream));
      HIP(hipEventRecord(event, stream));
      hipError_t status;
      while ((status = hipEventQuery(event)) == hipErrorNotReady) {}
      HIP(status);
    };
    for (int i = 0; i < warmup; ++i) transfer();
    double min_us = 1e99;
    auto start = Clock::now();
    for (int i = 0; i < iters; ++i) {
      auto t = Clock::now();
      transfer();
      min_us = std::min(min_us, std::chrono::duration<double, std::micro>(Clock::now()-t).count());
    }
    double us = std::chrono::duration<double, std::micro>(Clock::now()-start).count() / iters;
    HIP(hipMemcpy(actual.data(), target, size, hipMemcpyDeviceToHost));
    if (!std::equal(expected.begin(), expected.begin()+size, actual.begin())) return 3;
    std::printf("%d,%d,%d,%zu,%d,%.6f,%.6f,OK\n", src, dst, nstreams, size, iters, size/us/1000, us);
    std::fflush(stdout);
    // Keep the same two per-iteration clock reads used by bench_engine.
    if (min_us < 0) return 4;
  }
  HIP(hipEventDestroy(event));
  for (auto s : streams) HIP(hipStreamDestroy(s));
  HIP(hipFree(target));
  HIP(hipSetDevice(src));
  HIP(hipFree(source));
}
