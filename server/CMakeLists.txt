cmake_minimum_required(VERSION 3.24)
project(depth3d_server LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090 (Ada)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")  # exe sem dependencia do VC++ redist

# Apenas headers sao necessarios: TensorRT e NVENC sao carregados em tempo de execucao.
set(TENSORRT_INCLUDE "${CMAKE_SOURCE_DIR}/third_party/TensorRT/include" CACHE PATH "headers do TensorRT 10")
set(NVCODEC_INCLUDE  "${CMAKE_SOURCE_DIR}/third_party/nv-codec-headers/include" CACHE PATH "nv-codec-headers")

find_package(CUDAToolkit REQUIRED)

add_executable(depth3d_server
    src/main.cpp src/capture.cpp src/depth_trt.cpp
    src/encoder_nvenc.cpp src/net_udp.cpp src/kernels.cu)

target_include_directories(depth3d_server PRIVATE
    ${CMAKE_SOURCE_DIR}/../shared ${TENSORRT_INCLUDE} ${NVCODEC_INCLUDE})
target_compile_definitions(depth3d_server PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(depth3d_server PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
set_target_properties(depth3d_server PROPERTIES CUDA_RUNTIME_LIBRARY Static)

target_link_libraries(depth3d_server PRIVATE
    CUDA::cudart_static CUDA::cuda_driver d3d11 dxgi ws2_32 winmm)
