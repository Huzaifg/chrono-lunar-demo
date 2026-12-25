cmake_minimum_required(VERSION 3.22)
project(ChronoLunarDemo LANGUAGES CXX)

find_package(Chrono CONFIG REQUIRED COMPONENTS FSI_SPH)
find_package(CUDAToolkit REQUIRED)

add_executable(demo_VIPER_Moon src/demo_VIPER_Moon.cpp)
target_compile_features(demo_VIPER_Moon PRIVATE cxx_std_17)
target_compile_definitions(demo_VIPER_Moon PRIVATE VIPER_DATA_DIR="${CHRONO_DATA_DIR}")
target_link_libraries(demo_VIPER_Moon PRIVATE ${CHRONO_TARGETS} CUDA::cudart)

# Let the optional Blender renderer use the same robot assets as this build.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/viper-data.txt" "${CHRONO_DATA_DIR}/robot/viper/obj")
