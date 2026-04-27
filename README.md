# MURA X-Ray Classification (C++17, LibTorch, OpenCV)

This project trains and evaluates a ResNet-based fracture classifier using:
- LibTorch (PyTorch C++ API)
- OpenCV
- nlohmann-json
- matplot++
- DataFrame (Hossein Moein DataFrame)
- CMake + vcpkg

These instructions are for setting up on a different Windows machine from scratch.

## 1) Prerequisites

Install the following first:

1. Visual Studio 2022 with C++ workload
	- Workload: Desktop development with C++
	- Include MSVC toolchain and Windows SDK
2. CMake 3.20+
3. Git
4. (Optional for GPU) NVIDIA driver + CUDA-compatible GPU

## 2) Get the project

```powershell
git clone <your-repo-url> opencv_cpp
cd opencv_cpp
```

## 3) Install vcpkg and project dependencies

If vcpkg is not installed:

```powershell
git clone https://github.com/microsoft/vcpkg C:/vcpkg
cd C:/vcpkg
.\bootstrap-vcpkg.bat
.\vcpkg.exe integrate install
```

Install required libraries:

```powershell
cd C:/vcpkg
.\vcpkg.exe install nlohmann-json:x64-windows dataframe:x64-windows matplotplusplus:x64-windows opencv4[core,imgproc,imgcodecs,highgui,png,jpeg,tiff,webp]:x64-windows
```

## 4) Install LibTorch

This project uses `find_package(Torch REQUIRED)` and expects a LibTorch folder.

1. Download LibTorch from PyTorch official site:
	- CPU build if you only need CPU
	- CUDA build if you want GPU
2. Extract it to a known path, for example:

```text
C:/Libandtools/libtorch
```

Important:
- CUDA LibTorch requires matching NVIDIA driver/CUDA runtime support.
- CPU LibTorch will run on CPU only.

## 5) Update machine-specific paths in CMakeLists

Your current `CMakeLists.txt` has hardcoded paths. On a new machine, update these lines:

```cmake
set(CMAKE_TOOLCHAIN_FILE "C:/vcpkg/scripts/buildsystems/vcpkg.cmake")
list(APPEND CMAKE_PREFIX_PATH "C:/Libandtools/libtorch")
```

If your vcpkg or LibTorch location is different, change them accordingly.

Also update these include paths if your vcpkg path is different:

```cmake
"C:/vcpkg/installed/x64-windows/include"
"C:/vcpkg/installed/x64-windows/include/opencv4"
```

## 6) Configure and build

From project root:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target main test_predict
```

Executables are generated under:

```text
build/Release/main.exe
build/Release/test_predict.exe
```

## 7) Configure dataset/output paths

In `src/main.cpp`, edit the `Config` struct paths for your machine:
- `train_dir`
- `valid_dir`
- `checkpoint_dir`
- `results_dir`
- `cam_output_dir`
- `final_output_dir`

Example expected dataset layout:

```text
MURA-v1.1/
  train/
	 XR_ELBOW/
	 XR_FINGER/
	 ...
  valid/
	 XR_ELBOW/
	 XR_FINGER/
	 ...
```

## 8) Run

Training pipeline:

```powershell
.\build\Release\main.exe
```

Lightweight predictor:

```powershell
.\build\Release\test_predict.exe <image_path> [checkpoint_path]
```

## 9) CPU vs GPU behavior

The program automatically does:
- GPU if `torch::cuda::is_available()` is true
- otherwise CPU

You can verify at runtime from console output:
- `CUDA is available. Using GPU.`
- or `CUDA is not available. Using CPU.`

## 10) Common issues

1. `Could not find TorchConfig.cmake`
	- `CMAKE_PREFIX_PATH` is wrong. Point it to LibTorch root.
2. Missing DLL at runtime
	- Build in Visual Studio config you compiled (`Release` or `Debug`).
	- The CMake script already copies Torch/runtime DLLs post-build on MSVC.
3. OpenCV/JSON/matplot/DataFrame not found
	- Re-run vcpkg install command.
	- Verify `CMAKE_TOOLCHAIN_FILE` points to your vcpkg.
4. GPU expected but CPU is used
	- Wrong LibTorch variant (CPU-only package).
	- CUDA/driver mismatch.

## 11) Recommended cleanup for portability (optional)

To make this project portable without editing `CMakeLists.txt` on every machine:
- Remove hardcoded absolute paths from `CMakeLists.txt`.
- Pass paths via configure command or `CMakePresets.json`.

If you want, I can do that refactor next and add a ready-to-use `CMakePresets.json`.
