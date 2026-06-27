@echo off
REM ============================================================================
REM  build_and_run.bat  -  One-click build & run on Windows (no IDE needed).
REM ----------------------------------------------------------------------------
REM  This script:
REM    1. Locates your Visual Studio installation with vswhere.
REM    2. Loads the MSVC x64 build environment (vcvars64.bat) so nvcc can find
REM       the host compiler cl.exe and the Windows headers/libraries.
REM    3. Compiles the demo and the test suite directly with nvcc into
REM       .\build_bat\ (kept separate from CMake's .\build\ tree to avoid mixing
REM       loose nvcc binaries with CMake-generated files in one folder).
REM    4. Runs the test suite, then the demo.
REM
REM  Requirements: CUDA Toolkit on PATH (provides nvcc) and Visual Studio with
REM  the C++ workload. If your GPU is not Turing (sm_75), change ARCH below to
REM  match (sm_86 = RTX 30, sm_89 = RTX 40, sm_61 = GTX 10, etc.).
REM ============================================================================

setlocal enabledelayedexpansion

REM ---- The CUDA virtual architecture to compile for. ----
set ARCH=sm_75

REM ---- 1. Find Visual Studio via vswhere (shipped with every modern VS). ----
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [ERROR] vswhere.exe not found. Is Visual Studio installed?
    exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -property installationPath`) do set "VSPATH=%%i"
if "%VSPATH%"=="" (
    echo [ERROR] Could not locate a Visual Studio installation.
    exit /b 1
)

REM ---- 2. Load the 64-bit MSVC build environment. ----
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo [ERROR] Failed to initialise the MSVC environment.
    exit /b 1
)

REM ---- 3. Compile. The library .cu files are shared by both executables. ----
if not exist build_bat mkdir build_bat
set SRC=src\rng.cu src\lwe.cu src\ntt.cu src\ringlwe.cu

echo [build] Compiling test suite...
nvcc -std=c++17 -arch=%ARCH% -I include %SRC% tests\tests.cu -o build_bat\tests.exe
if errorlevel 1 ( echo [ERROR] test build failed & exit /b 1 )

echo [build] Compiling demo...
nvcc -std=c++17 -arch=%ARCH% -I include %SRC% demo\demo.cu -o build_bat\demo.exe
if errorlevel 1 ( echo [ERROR] demo build failed & exit /b 1 )

REM ---- 4. Run. ----
echo.
echo [run] === TEST SUITE ===
build_bat\tests.exe
if errorlevel 1 ( echo [ERROR] tests reported failures & exit /b 1 )

echo.
echo [run] === DEMO ===
build_bat\demo.exe

endlocal
