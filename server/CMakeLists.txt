cmake_minimum_required(VERSION 3.24)
project(depth3d_server LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090 (Ada)

set(TENSORRT_DIR    "C:/TensorRT-10"              CACHE PATH "Pasta raiz do TensorRT 10.x")
set(NVCODEC_SDK_DIR "C:/Video_Codec_SDK_12.2"     CACHE PATH "Pasta raiz do NVIDIA Video Codec SDK 12.2+")

find_package(CUDAToolkit REQUIRED)

add_executable(depth3d_server
    src/main.cpp
    src/capture.cpp
    src/depth_trt.cpp
    src/encoder_nvenc.cpp
    src/net_udp.cpp
    src/kernels.cu
)

target_include_directories(depth3d_server PRIVATE
    ${CMAKE_SOURCE_DIR}/../shared
    ${TENSORRT_DIR}/include
    ${NVCODEC_SDK_DIR}/Interface
)
target_link_directories(depth3d_server PRIVATE
    ${TENSORRT_DIR}/lib
    ${NVCODEC_SDK_DIR}/Lib/x64
)
target_compile_definitions(depth3d_server PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(depth3d_server PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)

target_link_libraries(depth3d_server PRIVATE
    CUDA::cudart CUDA::cuda_driver
    nvinfer_10
    nvencodeapi
    d3d11 dxgi ws2_32 winmm
)
