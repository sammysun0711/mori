# Host-side HIP reference copies; the MORI benchmark is defined in tests/cpp/.
add_executable(hip_peer_reference hip_peer_reference.cpp)
target_link_libraries(hip_peer_reference PRIVATE hip::host)

find_path(MORI_EVAL_NUMA_INCLUDE_DIR numaif.h REQUIRED)
find_library(MORI_EVAL_NUMA_LIBRARY numa REQUIRED)
add_executable(pcie_bandwidth pcie_bandwidth.cpp)
target_include_directories(pcie_bandwidth PRIVATE ${MORI_EVAL_NUMA_INCLUDE_DIR})
target_link_libraries(pcie_bandwidth PRIVATE hip::host ${MORI_EVAL_NUMA_LIBRARY})

add_custom_target(mori_io_evaluation
                  DEPENDS bench_engine hip_peer_reference pcie_bandwidth)
