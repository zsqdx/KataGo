#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPP_DIR="${ROOT_DIR}/cpp"
OUT_BASE="${CPP_DIR}/tools/libkatago_afterstate"

SRCS=(
  "${CPP_DIR}/tools/afterstate_lib.cpp"
  "${CPP_DIR}/core/bsearch.cpp"
  "${CPP_DIR}/core/global.cpp"
  "${CPP_DIR}/core/hash.cpp"
  "${CPP_DIR}/core/md5.cpp"
  "${CPP_DIR}/core/rand.cpp"
  "${CPP_DIR}/core/sha2.cpp"
  "${CPP_DIR}/core/timer.cpp"
  "${CPP_DIR}/game/board.cpp"
  "${CPP_DIR}/game/boardhistory.cpp"
  "${CPP_DIR}/game/graphhash.cpp"
  "${CPP_DIR}/game/rules.cpp"
  "${CPP_DIR}/neuralnet/nninputs.cpp"
)

UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  OUT_LIB="${OUT_BASE}.dylib"
  CXX="${CXX:-clang++}"
  FLAGS=(-O3 -std=c++17 -shared -fPIC -I"${CPP_DIR}" -I"${CPP_DIR}/external")
else
  OUT_LIB="${OUT_BASE}.so"
  CXX="${CXX:-g++}"
  FLAGS=(-O3 -march=native -std=c++17 -fopenmp -shared -fPIC -I"${CPP_DIR}" -I"${CPP_DIR}/external")
fi

echo "Building ${OUT_LIB} with ${CXX}..."
"${CXX}" "${FLAGS[@]}" "${SRCS[@]}" -o "${OUT_LIB}"
echo "Built ${OUT_LIB}"
