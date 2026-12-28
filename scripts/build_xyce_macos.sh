#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build Xyce 7.10.0 against Trilinos 16.1.0 on macOS Apple Silicon.
# Uses keg-only Homebrew libomp, bison, flex, plus FFTW and OpenMPI.
set -euo pipefail

DEPS_DIR="${DEPS_DIR:-/Users/okamura/Local_build/zyce-deps}"
XYCE_SRC="${XYCE_SRC:-${DEPS_DIR}/Xyce}"
XYCE_BUILD="${XYCE_BUILD:-${DEPS_DIR}/build-xyce}"
XYCE_INSTALL="${XYCE_INSTALL:-${DEPS_DIR}/install-xyce}"
TRILINOS_INSTALL="${TRILINOS_INSTALL:-${DEPS_DIR}/install-trilinos}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"

LIBOMP_PREFIX="${LIBOMP_PREFIX:-/opt/homebrew/opt/libomp}"
BISON_PREFIX="${BISON_PREFIX:-/opt/homebrew/opt/bison}"
FLEX_PREFIX="${FLEX_PREFIX:-/opt/homebrew/opt/flex}"
FFTW_PREFIX="${FFTW_PREFIX:-/opt/homebrew/opt/fftw}"
MPI_CC="${MPI_CC:-/opt/homebrew/bin/mpicc}"
MPI_CXX="${MPI_CXX:-/opt/homebrew/bin/mpicxx}"

if [[ "${CLEAN:-0}" == "1" ]]; then
  rm -rf "${XYCE_BUILD}"
fi

mkdir -p "${XYCE_BUILD}" "${XYCE_INSTALL}"

echo "=== Configuring Xyce ==="
echo "  SRC      : ${XYCE_SRC}"
echo "  BUILD    : ${XYCE_BUILD}"
echo "  INSTALL  : ${XYCE_INSTALL}"
echo "  TRILINOS : ${TRILINOS_INSTALL}"
echo "  JOBS     : ${JOBS}"

cmake -S "${XYCE_SRC}" -B "${XYCE_BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${XYCE_INSTALL}" \
  -DCMAKE_C_COMPILER="${MPI_CC}" \
  -DCMAKE_CXX_COMPILER="${MPI_CXX}" \
  -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DCMAKE_CXX_EXTENSIONS=OFF \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DTrilinos_ROOT="${TRILINOS_INSTALL}" \
  -DTrilinos_DIR="${TRILINOS_INSTALL}/lib/cmake/Trilinos" \
  -DBISON_EXECUTABLE="${BISON_PREFIX}/bin/bison" \
  -DFLEX_EXECUTABLE="${FLEX_PREFIX}/bin/flex" \
  -DFLEX_INCLUDE_DIR="${FLEX_PREFIX}/include" \
  -DXyce_USE_FFT=ON \
  -DXyce_USE_FFTW=ON \
  -DFFTW_ROOT="${FFTW_PREFIX}" \
  -DXyce_TEST_BINARIES=OFF \
  -DBUILD_TESTING=OFF \
  -DXyce_USE_CURL=OFF \
  -DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
  -DOpenMP_C_LIB_NAMES="omp" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="${LIBOMP_PREFIX}/lib/libomp.dylib"

echo "=== Building & Installing Xyce ==="
cmake --build "${XYCE_BUILD}" -j "${JOBS}"
cmake --install "${XYCE_BUILD}"
echo "=== Xyce build complete: ${XYCE_INSTALL} ==="
