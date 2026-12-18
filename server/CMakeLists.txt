cmake_minimum_required(VERSION 3.24)
project(depth3d_server LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090 (Ada)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")  # exe sem dependencia do VC++ redist

# Apenas headers sao necessarios: TensorRT e NVENC sao carregados em tempo de execucao.
set(TENSORRT_INCLUDE "${CMAKE_SOURCE_DIR}/third_party/TensorRT/include" CACHE PATH "headers do TensorRT 10")
set(NVCODEC_INCLUDE  "${CMAKE_SOURCE_DIR}/third_party/nv-codec-headers/include" CACHE PATH "nv-codec-headers")
set(NVOF_INCLUDE     "${CMAKE_SOURCE_DIR}/third_party/nvof" CACHE PATH "NVIDIA Optical Flow SDK (headers)")
set(FFMPEG_DIR       "${CMAKE_SOURCE_DIR}/third_party/ffmpeg" CACHE PATH "FFmpeg shared (include/ lib/ bin/)")

find_package(CUDAToolkit REQUIRED)

add_executable(depth3d_server
    src/main.cpp src/capture.cpp src/depth_trt.cpp
    src/encoder_nvenc.cpp src/net_udp.cpp src/kernels.cu src/splat.cu src/splat_load.cpp
    vendor/miniz/miniz.c
    src/audio_loopback.cpp src/video_source.cpp src/optical_flow.cpp src/game_source.cpp)

target_include_directories(depth3d_server PRIVATE
    ${CMAKE_SOURCE_DIR}/../shared ${CMAKE_SOURCE_DIR}/vendor/miniz ${TENSORRT_INCLUDE} ${NVCODEC_INCLUDE} ${FFMPEG_DIR}/include ${NVOF_INCLUDE})
target_link_directories(depth3d_server PRIVATE ${FFMPEG_DIR}/lib)
target_compile_definitions(depth3d_server PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(depth3d_server PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>)
set_target_properties(depth3d_server PROPERTIES CUDA_RUNTIME_LIBRARY Static)

target_link_libraries(depth3d_server PRIVATE
    CUDA::cudart_static CUDA::cuda_driver d3d11 dxgi ws2_32 winmm ole32 shell32 uuid d3dcompiler d3d12
    avformat avcodec avutil swresample swscale)
