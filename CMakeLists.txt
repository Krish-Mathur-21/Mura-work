cmake_minimum_required(VERSION 3.20)

# If you really want to fix the vcpkg toolchain here, it must be
# set BEFORE project(). Normally you'd pass this from the command line.
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake")

project(main)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# LibTorch location
list(APPEND CMAKE_PREFIX_PATH "C:/Libandtools/libtorch")

# Dependencies
find_package(Torch REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(OpenCV CONFIG REQUIRED)
find_package(Matplot++ CONFIG REQUIRED)  # provides Matplot++::cimg and Matplot++::matplot
find_package(DataFrame CONFIG REQUIRED)

# ---- Main training pipeline ----
add_executable(${PROJECT_NAME} src/main.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE
    "C:/vcpkg/installed/x64-windows/include"
    "C:/vcpkg/installed/x64-windows/include/opencv4"
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    ${TORCH_LIBRARIES}
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
    Matplot++::matplot
    DataFrame::DataFrame
)

# ---- Lightweight CPU inference tester (no training, no GPU needed) ----
# Usage after build:
#   test_predict.exe <image_path> [checkpoint_path]
add_executable(test_predict src/test_predict.cpp)

target_include_directories(test_predict PRIVATE
    "C:/vcpkg/installed/x64-windows/include"
    "C:/vcpkg/installed/x64-windows/include/opencv4"
)

target_link_libraries(test_predict PRIVATE
    ${TORCH_LIBRARIES}
    nlohmann_json::nlohmann_json
    ${OpenCV_LIBS}
)

# Copy DLLs (Windows/MSVC)
if(MSVC)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")

    # main executable
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS}
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
    )
    add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:${PROJECT_NAME}>
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
        COMMAND_EXPAND_LISTS
    )

    # test_predict executable — copy DLLs into its output directory too
    add_custom_command(TARGET test_predict POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS}
        $<TARGET_FILE_DIR:test_predict>
    )
    add_custom_command(TARGET test_predict POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:test_predict>
        $<TARGET_FILE_DIR:test_predict>
        COMMAND_EXPAND_LISTS
    )
endif()
