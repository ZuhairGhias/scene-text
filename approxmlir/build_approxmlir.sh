#!/usr/bin/env bash
# Build ApproxMLIR's compiler tool (approx-opt) from source.
#
# Usage, from a folder with about 25 GB free and no spaces in its path:
#     bash build_approxmlir.sh
#     JOBS=8 bash build_approxmlir.sh     # use fewer cores on a small machine
#
# Needs git, cmake, ninja and a C++ compiler. On DeltaAI:
#     module load cmake && pip3 install --user ninja
#
# The upstream repository does not build as checked in. This script applies
# three fixes, each marked "Fix" below, and adds our precision_reduce
# transform (S4, marked "Add").
set -euo pipefail

APPROXMLIR_COMMIT=2bb01c471951857b2cb97f9857d8bc2b9aa96a49  # April 23, 2026
JOBS=${JOBS:-$(nproc)}
ROOT="$PWD/approxMLIR"
PATCHES="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches"

# Download one exact commit of a repository without its full history.
fetch_commit() {  # arguments: folder, repository URL, commit
    if [ ! -d "$1/.git" ]; then
        mkdir -p "$1"
        git -C "$1" init -q
        git -C "$1" remote add origin "$2"
        git -C "$1" fetch -q --depth 1 origin "$3"
        git -C "$1" checkout -q FETCH_HEAD
    fi
}

echo "== 1/4 Download ApproxMLIR, StableHLO and LLVM"
fetch_commit "$ROOT" https://github.com/uiuc-arc/approxMLIR.git "$APPROXMLIR_COMMIT"
cd "$ROOT"

STABLEHLO_COMMIT=$(git ls-tree HEAD external-dialects/stablehlo | awk '{print $3}')
fetch_commit external-dialects/stablehlo https://github.com/iree-org/stablehlo.git "$STABLEHLO_COMMIT"

# Fix 1: ApproxMLIR pins an LLVM commit from June 2025, but its StableHLO needs
# a newer one and fails to compile against the pinned one ("PropertyRef has
# not been declared"). Use the LLVM commit that StableHLO itself asks for.
LLVM_COMMIT=$(cat external-dialects/stablehlo/build_tools/llvm_version.txt)
fetch_commit llvm-project https://github.com/llvm/llvm-project.git "$LLVM_COMMIT"

echo "== 2/4 Build LLVM and MLIR with $JOBS jobs (the slow part)"
cmake -G Ninja -S llvm-project/llvm -B llvm-project/build \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_TARGETS_TO_BUILD=host \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_INSTALL_UTILS=ON \
    -DLLVM_PARALLEL_LINK_JOBS=2
ninja -C llvm-project/build -j"$JOBS"

echo "== 3/4 Patch and build approx-opt"
# Fix 2: approx-opt.cpp includes the dialect's generated code a second time,
# which is already in the MLIRapprox library ("multiple definition of
# approxDialect" when linking). Comment the include out.
sed -i 's|^#include "approx/approxOpsDialect.cpp.inc"|// &|' approx-opt/approx-opt.cpp

# Fix 3: newer MLIR moved registerAllDialects/Passes/Extensions into their own
# libraries ("undefined reference to mlir::registerAllPasses"). Link them.
if ! grep -q MLIRRegisterAllDialects approx-opt/CMakeLists.txt; then
    sed -i 's|^\( *\)MLIROptLib|\1MLIROptLib\n\1MLIRRegisterAllDialects\n\1MLIRRegisterAllPasses\n\1MLIRRegisterAllExtensions|' \
        approx-opt/CMakeLists.txt
fi

# Add: the precision_reduce transform, which generates the FP16 version of a
# knob function (lib/approx/Passes/TransformApprox.cpp) plus its lit test.
# Skipped if already applied, so the script can be rerun.
if git apply --check "$PATCHES/precision_reduce.patch" 2>/dev/null; then
    git apply "$PATCHES/precision_reduce.patch"
elif ! git apply --reverse --check "$PATCHES/precision_reduce.patch" 2>/dev/null; then
    echo "precision_reduce.patch does not apply to $ROOT" >&2
    exit 1
fi

cmake -G Ninja -S . -B build \
    -DMLIR_DIR="$ROOT/llvm-project/build/lib/cmake/mlir" \
    -DLLVM_EXTERNAL_LIT="$ROOT/llvm-project/build/bin/llvm-lit" \
    -DCMAKE_BUILD_TYPE=Release
ninja -C build -j"$JOBS" approx-opt

echo "== 4/4 Check the tool"
"$ROOT/build/bin/approx-opt" --help | grep -E "emit-approx|transform-approx|finalize-approx"
"$ROOT/llvm-project/build/bin/llvm-lit" -v "$ROOT/build/test/approxMLIR/precision_reduce.mlir"

echo
echo "Built: $ROOT/build/bin/approx-opt"
echo "Before running approxmlir/run_knob.py:"
echo "    export APPROX_OPT_ML=$ROOT/build/bin/approx-opt"
