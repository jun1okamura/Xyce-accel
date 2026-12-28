#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build Trilinos 16.1.0 for Xyce 7.10.0 on macOS Apple Silicon.
# Uses Apple Accelerate (BLAS/LAPACK), SuiteSparse AMD, Homebrew libomp (Kokkos OpenMP),
# and OpenMPI. All build/install artifacts stay under /Users/okamura/Local_build/zyce-deps/.
set -euo pipefail

DEPS_DIR="${DEPS_DIR:-/Users/okamura/Local_build/zyce-deps}"
TRILINOS_SRC="${TRILINOS_SRC:-${DEPS_DIR}/Trilinos}"
TRILINOS_BUILD="${TRILINOS_BUILD:-${DEPS_DIR}/build-trilinos}"
TRILINOS_INSTALL="${TRILINOS_INSTALL:-${DEPS_DIR}/install-trilinos}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"

LIBOMP_PREFIX="${LIBOMP_PREFIX:-/opt/homebrew/opt/libomp}"
SUITESPARSE_PREFIX="${SUITESPARSE_PREFIX:-/opt/homebrew/opt/suite-sparse}"
MPI_CC="${MPI_CC:-/opt/homebrew/bin/mpicc}"
MPI_CXX="${MPI_CXX:-/opt/homebrew/bin/mpicxx}"
MPI_FC="${MPI_FC:-/opt/homebrew/bin/mpifort}"
ACCEL_FW="/System/Library/Frameworks/Accelerate.framework"
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"

if [[ "${CLEAN:-0}" == "1" ]]; then
  rm -rf "${TRILINOS_BUILD}"
fi

mkdir -p "${TRILINOS_BUILD}" "${TRILINOS_INSTALL}"

echo "=== Configuring Trilinos ==="
echo "  SRC     : ${TRILINOS_SRC}"
echo "  BUILD   : ${TRILINOS_BUILD}"
echo "  INSTALL : ${TRILINOS_INSTALL}"
echo "  JOBS    : ${JOBS}"

cmake -S "${TRILINOS_SRC}" -B "${TRILINOS_BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${TRILINOS_INSTALL}" \
  -DCMAKE_C_COMPILER="${MPI_CC}" \
  -DCMAKE_CXX_COMPILER="${MPI_CXX}" \
  -DCMAKE_Fortran_COMPILER="${MPI_FC}" \
  -DCMAKE_Fortran_FLAGS="-fallow-argument-mismatch -std=legacy" \
  -DF77_FUNC_="(name,NAME) name ## _" \
  -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DCMAKE_CXX_EXTENSIONS=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DCMAKE_INSTALL_NAME_DIR="${TRILINOS_INSTALL}/lib" \
  -DBUILD_SHARED_LIBS=ON \
  -DTrilinos_ENABLE_Fortran=ON \
  -DTrilinos_ENABLE_TESTS=OFF \
  -DTrilinos_ENABLE_EXAMPLES=OFF \
  -DTrilinos_ENABLE_ALL_OPTIONAL_PACKAGES=OFF \
  -DTrilinos_ENABLE_ALL_FORWARD_DEP_PACKAGES=OFF \
  -DTrilinos_ENABLE_COMPLEX_DOUBLE=ON \
  -DTrilinos_ENABLE_OpenMP=ON \
  -DTrilinos_ENABLE_Kokkos=ON \
  -DKokkos_ENABLE_OPENMP=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DTrilinos_ENABLE_Teuchos=ON \
  -DTrilinos_ENABLE_Sacado=ON \
  -DTrilinos_ENABLE_Epetra=ON \
  -DTrilinos_ENABLE_EpetraExt=ON \
  -DEpetraExt_BUILD_BTF=ON \
  -DEpetraExt_BUILD_EXPERIMENTAL=ON \
  -DEpetraExt_BUILD_GRAPH_REORDERINGS=ON \
  -DTrilinos_ENABLE_Triutils=ON \
  -DTrilinos_ENABLE_Ifpack=ON \
  -DTrilinos_ENABLE_AztecOO=ON \
  -DTrilinos_ENABLE_Belos=ON \
  -DTrilinos_ENABLE_NOX=ON \
  -DNOX_ENABLE_LOCA=ON \
  -DTrilinos_ENABLE_TrilinosCouplings=ON \
  -DTrilinos_ENABLE_Zoltan=ON \
  -DTrilinos_ENABLE_Isorropia=ON \
  -DTrilinos_ENABLE_Amesos=ON \
  -DAmesos_ENABLE_KLU=ON \
  -DTrilinos_ENABLE_Amesos2=ON \
  -DAmesos2_ENABLE_KLU2=ON \
  -DAmesos2_ENABLE_Accelerate=ON \
  -DAmesos2_ENABLE_Basker=ON \
  -DTrilinos_ENABLE_ShyLU_NodeBasker=ON \
  -DTrilinos_ENABLE_Stokhos=OFF \
  -DTrilinos_ENABLE_ROL=OFF \
  -DTPL_ENABLE_MPI=ON \
  -DTPL_ENABLE_METIS=OFF \
  -DTPL_ENABLE_BLAS=ON \
  -DTPL_BLAS_LIBRARIES="${ACCEL_FW}" \
  -DTPL_ENABLE_LAPACK=ON \
  -DTPL_LAPACK_LIBRARIES="${ACCEL_FW}" \
  -DTPL_ENABLE_AMD=ON \
  -DAMD_INCLUDE_DIRS="${SUITESPARSE_PREFIX}/include/suitesparse" \
  -DAMD_LIBRARY_DIRS="${SUITESPARSE_PREFIX}/lib" \
  -DTPL_AMD_LIBRARIES="${SUITESPARSE_PREFIX}/lib/libamd.dylib;${SUITESPARSE_PREFIX}/lib/libsuitesparseconfig.dylib" \
  -DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include" \
  -DOpenMP_C_LIB_NAMES="omp" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="${LIBOMP_PREFIX}/lib/libomp.dylib" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L${LIBOMP_PREFIX}/lib -lomp" \
  -DCMAKE_EXE_LINKER_FLAGS="-L${LIBOMP_PREFIX}/lib -lomp"

echo "=== Building & Installing Trilinos ==="
cmake --build "${TRILINOS_BUILD}" -j "${JOBS}"
cmake --install "${TRILINOS_BUILD}"
echo "=== Trilinos build complete: ${TRILINOS_INSTALL} ==="
