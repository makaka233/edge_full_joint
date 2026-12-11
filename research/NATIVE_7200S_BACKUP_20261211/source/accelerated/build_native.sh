#!/usr/bin/env bash
# Rebuild the optimized 7200s native exact simulator from source.
# SciPy's packaged OpenBLAS is optional, but needed for demonstrated S24 speed.
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
PORTABLE_FLAGS=(-O3 -std=c++17 -fPIC)
if [ "${FAST_SCALAR_ONLY:-0}" != 1 ]; then
    SCIPY_BLAS="$(python - <<'PY'
try:
    import glob,os,scipy
    options=glob.glob(os.path.join(os.path.dirname(scipy.__file__), '..', 'scipy.libs', 'libscipy_openblas*.so'))
    print(options[0] if options else '')
except Exception:
    print('')
PY
)"
else
    SCIPY_BLAS=""
fi
if [ -n "$SCIPY_BLAS" ]; then
    echo "Building SciPy BLAS accelerated exact S24 engine: $SCIPY_BLAS"
    "$CXX" "${PORTABLE_FLAGS[@]}" -DFAST_USE_SCIPY_BLAS -shared native_api.cpp \
        -o libfast_exact.so "$SCIPY_BLAS" -Wl,-rpath,"$(dirname "$SCIPY_BLAS")"
else
    echo 'WARNING: SciPy BLAS not found or FAST_SCALAR_ONLY=1; slower scalar S24 inference' >&2
    "$CXX" "${PORTABLE_FLAGS[@]}" -shared native_api.cpp -o libfast_exact.so
fi
"$CXX" -O3 -std=c++17 native_exact.cpp -o native_exact
python - <<'PY'
from native_bridge import Runner
r=Runner('A')
print('Native exact C++ library ready:',r.verify())
r.close()
PY
