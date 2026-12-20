#!/bin/bash
# Full CMake build of ggml-mars on Mars HTHPCC via cu-bridge (virtual CUDA toolkit).
# Produces libggml* shared libraries (incl. dynamic CUDA backend) + test-backend-ops.
# Requires: /opt/hpcc SDK (with tools/cu-bridge), cmake + ninja on PATH.
# The CUDA backend is built through the GGML_USE_HIP + GGML_USE_HPCC vendor shim
# (see mars/ggml-hpcc-shim.patch), so no separate HPCC backend is written.
# Usage: bash mars/build_cmake.sh [extra cmake args...]
set -u

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
HP=/opt/hpcc
CU=$HP/tools/cu-bridge
MOCK=$CU/tools/mock
TKIT=${TKIT:-$REPO/cuda-toolkit}
CUBRIDGE_HOME=${CUBRIDGE_HOME:-$REPO/cubridge-home}
BUILD=${BUILD:-$REPO/build-cmake}
CMAKE=${CMAKE:-cmake}
NINJA=${NINJA:-ninja}

# ---- 1. virtual CUDA toolkit ($TKIT), mappings per cu-bridge tools/link.json ----
mkdir -p "$TKIT"/{bin,lib64/stubs,extras/CUPTI,nvvm/libdevice,targets/x86_64-linux} "$CUBRIDGE_HOME"
ln -sfn "$CU/include"                 "$TKIT/include"
ln -sfn "$CU/extras/CUPTI/include"    "$TKIT/extras/CUPTI/include"
ln -sfn "$CU/bin/conf.json"           "$TKIT/bin/conf.json"
ln -sfn "$MOCK/a.out"                 "$TKIT/bin/a.out"
cp -f "$MOCK/CMakeCUDACompilerABI.cpp" "$MOCK/CMakeCompilerABI.h" "$TKIT/bin/" 2>/dev/null
for t in cc c++ gcc g++ gfortran; do ln -sfn /usr/bin/$t "$TKIT/bin/$t"; done
touch "$TKIT/nvvm/libdevice/libdevice.bc"
ln -sfn "$TKIT/lib64"   "$TKIT/targets/x86_64-linux/lib"
ln -sfn "$TKIT/include" "$TKIT/targets/x86_64-linux/include"
ln -sfn "$TKIT/lib64"   "$TKIT/lib"
L() { ln -sfn "$HP/lib/$2" "$TKIT/lib64/$1"; }
L libcublas.so        libhcblas.so
L libcublasLt.so      libhcblasLt.so
L libcurand.so        libhcrand.so
L libcudnn.so         libhcdnn.so
L libcusolver.so      libhcsolver.so
# cucc-renamed runtime (wcuda* API): link against libruntime_cu, not libhcruntime
L libcudart.so        libruntime_cu.so
L libcudart.so.11.0   libruntime_cu.so
L libcudart.so.11.7.60 libruntime_cu.so
L libcudart_static.a  libruntime_cu.so
L libcudadevrt.a      libruntime_cu.so
L libnvrtc.so         libhcruntime.so
L libcufft.so         libhcfft.so
L libnccl.so          libhccl.so
L libcuda.so          libsymbol_cu.so
L libcuda.so.1        libsymbol_cu.so
L libcusparse.so      libhcsparse.so
L libcupti.so         libhcpti.so
L libnvToolsExt.so    libhcToolsExt.so
ln -sfn "$HP/lib/libsymbol_cu.so" "$TKIT/lib64/stubs/libcuda.so"

# ---- 2. nvcc shim: cmake probe protocol -> mock_nvcc.py; real compiles -> cucc ----
cat > "$TKIT/bin/nvcc" <<'EOF'
#!/bin/bash
joined="$*"
case "$joined" in
  *CMakeCUDACompilerId.cu*|*CMakeCUDACompilerABI.cu*|*__cmake_determine_cuda*)
    exec python3 /opt/hpcc/tools/cu-bridge/tools/mock/mock_nvcc.py "$@" ;;
esac
if [ "$1" = "--version" ] || [ "$1" = "-V" ]; then
  exec python3 /opt/hpcc/tools/cu-bridge/tools/mock/mock_nvcc.py "$@"
fi
# host-compiler version probes (GGML_ALL_WARNINGS): answer with g++ directly
if [[ "$joined" == *-Xcompiler* ]]; then
  case "$joined" in
    *--version*)       exec /usr/bin/g++ --version ;;
    *dumpfullversion*) exec /usr/bin/g++ -dumpfullversion ;;
    *dumpversion*)     exec /usr/bin/g++ -dumpversion ;;
  esac
fi
exec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"
EOF
chmod +x "$TKIT/bin/nvcc"

# ---- 3. environment ----
export HPCC_PATH=$HP
export CUDA_PATH=$TKIT
export CUCC_PATH=$CU
export CUBRIDGE_HOME
export CPATH=$TKIT/include
export PATH=$TKIT/bin:$HP/htgpu_llvm/bin:$HP/bin:$PATH
export LD_LIBRARY_PATH=$HP/lib:$HP/ompi/lib:$HP/htgpu_llvm/lib:${LD_LIBRARY_PATH:-}
# NOTE: do NOT set CUCC_CMAKE_ENTRY=2 (mock mode would skip real .cu compiles)

# ---- 4. configure ----
SHIM_DEFS="-DGGML_USE_HIP -DGGML_USE_HPCC -DGGML_HIP_NO_VMM"
SHIM_INCS="-I$REPO/src/ggml-cuda/vendors/hpcc_include -I$HP/include -I$HP/include/hcblas"

"$CMAKE" -S "$REPO" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$TKIT/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
    -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DCUDAToolkit_ROOT="$TKIT" \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_CUDA=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_ALL_WARNINGS=OFF \
    -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_NO_VMM=ON \
    -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_FA_QUANTS=f16-f16 \
    -DGGML_BUILD_TESTS=ON \
    -DCMAKE_CUDA_FLAGS="$SHIM_DEFS $SHIM_INCS" \
    "$@" || exit 1

# ---- 5. build ----
"$CMAKE" --build "$BUILD" -j "${JOBS:-16}"
rc=$?
echo "cmake build rc=$rc"
echo "--- artifacts ---"
find "$BUILD" -maxdepth 3 \( -name "libggml*.so*" -o -name "test-backend-ops" \) -type f 2>/dev/null | sort
exit $rc