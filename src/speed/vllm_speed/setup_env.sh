#!/usr/bin/env bash
# Prepare one conda environment for SPEED training, HF evaluation, and patched vLLM.

set -euo pipefail

resolve_speed_root() {
  local candidate
  for candidate in \
    "${SPEED_ROOT:-}" \
    "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" \
    "$(pwd)"
  do
    if [[ -n "${candidate}" && -f "${candidate}/src/speed/vllm_speed/inference.py" && -f "${candidate}/src/speed/eval_qa.py" ]]; then
      cd "${candidate}" && pwd
      return
    fi
  done
  echo "[setup_speed_env] ERROR: could not locate SPEED root." >&2
  return 1
}

readonly release_checkout="$(resolve_speed_root)"
SPEED_ROOT="${release_checkout}"
REPO_DIR="${SPEED_ROOT}"
SCRIPT_DIR="${REPO_DIR}/scripts"
export SPEED_ROOT REPO_DIR SCRIPT_DIR

if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
  source "${CONDA_SH}"
elif [[ -n "${HOME:-}" && -f "${HOME}/conda/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/conda/etc/profile.d/conda.sh"
elif [[ -n "${HOME:-}" && -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -n "${HOME:-}" && -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
elif [[ -n "${HOME:-}" && -f "${HOME}/.bashrc" ]]; then
  source "${HOME}/.bashrc" >/dev/null 2>&1 || true
  if ! command -v conda >/dev/null 2>&1; then
    echo "[setup_speed_env] ERROR: conda not found" >&2
    exit 2
  fi
else
  echo "[setup_speed_env] ERROR: conda not found" >&2
  exit 2
fi

if [[ -f "${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "${SCRIPT_DIR}/cache_defaults.sh"
elif [[ -f "${REPO_DIR}/env.sh" ]]; then
  export SPEED_LOCAL_ENV_SOURCED=1
  source "${REPO_DIR}/env.sh"
fi

DEFAULT_SETUP_TMPDIR="${SPEED_CACHE_USER_ROOT:-${SPEED_CACHE_ROOT:-${HOME:-/tmp}/.cache/speed}/users/${USER:-user}}/tmp"
case "${TMPDIR:-}" in
  ""|"/tmp"|"/var/tmp")
    SETUP_TMPDIR="${DEFAULT_SETUP_TMPDIR}"
    ;;
  *)
    SETUP_TMPDIR="${TMPDIR}"
    ;;
esac
mkdir -p "${SETUP_TMPDIR}"
export TMPDIR="${SETUP_TMPDIR}"
export TMP="${TMPDIR}"
export TEMP="${TMPDIR}"

ENV_NAME="${SPEED_CONDA_ENV:-speed}"
PYTHON_VERSION="${SPEED_PYTHON_VERSION:-${SPEED_VLLM_PYTHON_VERSION:-3.12}}"
TORCH_VERSION="${SPEED_TORCH_VERSION:-${SPEED_VLLM_TORCH_VERSION:-2.11.0}}"
TORCHAUDIO_VERSION="${SPEED_TORCHAUDIO_VERSION:-${SPEED_VLLM_TORCHAUDIO_VERSION:-2.11.0}}"
TORCHVISION_VERSION="${SPEED_TORCHVISION_VERSION:-${SPEED_VLLM_TORCHVISION_VERSION:-0.26.0}}"
TORCH_LOCAL_VERSION="${SPEED_TORCH_LOCAL_VERSION:-${SPEED_VLLM_TORCH_LOCAL_VERSION:-cu129}}"
TORCH_INDEX_URL="${SPEED_TORCH_INDEX_URL:-${SPEED_VLLM_TORCH_INDEX_URL:-https://download.pytorch.org/whl/${TORCH_LOCAL_VERSION}}}"
CUDA_NVCC_VERSION="${SPEED_CUDA_NVCC_VERSION:-12.9.86}"
case "${TORCH_LOCAL_VERSION}" in
  cu129)
    DEFAULT_CUDA_REQUIRED_VERSION="12.9"
    DEFAULT_CUDA_MIN_VERSION="12.9"
    ;;
  cu128)
    DEFAULT_CUDA_REQUIRED_VERSION="12.8"
    DEFAULT_CUDA_MIN_VERSION="12.8"
    ;;
  *)
    DEFAULT_CUDA_REQUIRED_VERSION=""
    DEFAULT_CUDA_MIN_VERSION=""
    ;;
esac
CUDA_REQUIRED_VERSION="${SPEED_CUDA_REQUIRED_VERSION:-${DEFAULT_CUDA_REQUIRED_VERSION}}"
CUDA_MIN_VERSION="${SPEED_CUDA_MIN_VERSION:-${DEFAULT_CUDA_MIN_VERSION}}"
target_arches="${SPEED_TORCH_CUDA_ARCH_LIST:-${TORCH_CUDA_ARCH_LIST:-}}"
if [[ -z "$target_arches" ]] && command -v nvidia-smi >/dev/null; then
  target_arches=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u | paste -sd ';' -) || true
fi
TORCH_CUDA_ARCH_LIST="${target_arches:-12.0}"
FLASH_ATTN_VERSION="${SPEED_FLASH_ATTN_VERSION:-2.8.3}"
SPEED_FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION}"
SPEED_REQUIRE_FLASH_ATTN="${SPEED_REQUIRE_FLASH_ATTN:-1}"
SPEED_BASE_CMAKE_ARGS="${SPEED_BASE_CMAKE_ARGS:-${CMAKE_ARGS:-}}"
SPEED_INSTALL_ALPACA_EVAL="${SPEED_INSTALL_ALPACA_EVAL:-1}"
ALPACA_EVAL_INSTALL_SPEC="${SPEED_ALPACA_EVAL_INSTALL_SPEC:-alpaca_eval @ git+https://github.com/tatsu-lab/alpaca_eval.git@cd543a149df89434d8a54582c0151c0b945c3d20}"
SPEED_INSTALL_LONGBENCH_DEPS="${SPEED_INSTALL_LONGBENCH_DEPS:-1}"
SPEED_VLLM_MAX_JOBS="${SPEED_VLLM_MAX_JOBS:-${MAX_JOBS:-1}}"
SPEED_VLLM_NVCC_THREADS="${SPEED_VLLM_NVCC_THREADS:-${NVCC_THREADS:-1}}"
export SPEED_REQUIRE_FLASH_ATTN SPEED_FLASH_ATTN_VERSION SPEED_BASE_CMAKE_ARGS SPEED_INSTALL_ALPACA_EVAL SPEED_INSTALL_LONGBENCH_DEPS
export SPEED_VLLM_MAX_JOBS SPEED_VLLM_NVCC_THREADS
CONDA_PACKAGE_BIN="${SPEED_CONDA_PACKAGE_BIN:-}"
if [[ -z "${CONDA_PACKAGE_BIN}" ]]; then
  if command -v mamba >/dev/null 2>&1; then
    CONDA_PACKAGE_BIN="mamba"
  else
    CONDA_PACKAGE_BIN="conda"
  fi
fi
if ! command -v "${CONDA_PACKAGE_BIN}" >/dev/null 2>&1; then
  echo "[setup_speed_env] ERROR: conda package command not found: ${CONDA_PACKAGE_BIN}" >&2
  exit 2
fi
echo "[setup_speed_env] using ${CONDA_PACKAGE_BIN} for conda package installs"

run_conda_package() {
  set +u
  set +e
  "${CONDA_PACKAGE_BIN}" "$@"
  local status=$?
  set -e
  set -u
  return "${status}"
}

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  run_conda_package create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi

set +u
conda activate "${ENV_NAME}"
set -u
# An existing environment can have a hook pointing to a different checkout.
export SPEED_ROOT="${release_checkout}" REPO_DIR="${release_checkout}" SCRIPT_DIR="${release_checkout}/scripts"
export OPEN_INSTRUCT_DIR="${release_checkout}/open-instruct" OLMES_DIR="${release_checkout}/olmes"
export PYTHONPATH="${release_checkout}/src:${release_checkout}/vllm:${release_checkout}/open-instruct:${release_checkout}/olmes${PYTHONPATH:+:${PYTHONPATH}}"
cd "${release_checkout}"

resolve_cuda_home() {
  local candidate nvcc_bin

  if [[ -n "${SPEED_CUDA_HOME:-}" ]]; then
    if [[ -x "${SPEED_CUDA_HOME}/bin/nvcc" ]]; then
      printf '%s\n' "${SPEED_CUDA_HOME}"
      return 0
    fi
    return 1
  fi

  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/nvcc" && -f "${CONDA_PREFIX}/targets/x86_64-linux/include/cuda.h" ]]; then
    printf '%s\n' "${CONDA_PREFIX}"
    return 0
  fi

  for candidate in \
    "${CONDA_PREFIX:-}" \
    "${CUDA_HOME:-}" \
    "/usr/local/cuda"
  do
    if [[ -n "${candidate}" && -x "${candidate}/bin/nvcc" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  if nvcc_bin="$(command -v nvcc 2>/dev/null)"; then
    (cd "$(dirname "${nvcc_bin}")/.." && pwd)
    return 0
  fi
  return 1
}

cuda_home_version() {
  local cuda_home="$1"
  if [[ -x "${cuda_home}/bin/nvcc" ]]; then
    "${cuda_home}/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p' | head -n 1
  fi
}

version_ge() {
  python - "$1" "$2" <<'PY'
import re
import sys

def parse(value):
    parts = [int(x) for x in re.findall(r"\d+", value)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)

raise SystemExit(0 if parse(sys.argv[1]) >= parse(sys.argv[2]) else 1)
PY
}

version_same_major_minor() {
  python - "$1" "$2" <<'PY'
import re
import sys

def parse(value):
    parts = [int(x) for x in re.findall(r"\d+", value)[:2]]
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts)

raise SystemExit(0 if parse(sys.argv[1]) == parse(sys.argv[2]) else 1)
PY
}

version_lt() {
  python - "$1" "$2" <<'PY'
import re
import sys

def parse(value):
    parts = [int(x) for x in re.findall(r"\d+", value)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)

raise SystemExit(0 if parse(sys.argv[1]) < parse(sys.argv[2]) else 1)
PY
}

cuda_home_satisfies_min() {
  local cuda_home="$1"
  local version=""
  if [[ -z "${CUDA_MIN_VERSION}" ]]; then
    return 0
  fi
  version="$(cuda_home_version "${cuda_home}")"
  [[ -n "${version}" ]] && version_ge "${version}" "${CUDA_MIN_VERSION}"
}

cuda_home_matches_required() {
  local cuda_home="$1"
  local version=""

  version="$(cuda_home_version "${cuda_home}")"
  [[ -n "${version}" ]] || return 1
  if [[ -n "${CUDA_REQUIRED_VERSION}" ]]; then
    version_same_major_minor "${version}" "${CUDA_REQUIRED_VERSION}"
    return $?
  fi
  cuda_home_satisfies_min "${cuda_home}"
}

cuda_requirement_label() {
  if [[ -n "${CUDA_REQUIRED_VERSION}" ]]; then
    printf 'CUDA %s.x' "${CUDA_REQUIRED_VERSION}"
  elif [[ -n "${CUDA_MIN_VERSION}" ]]; then
    printf 'CUDA >= %s' "${CUDA_MIN_VERSION}"
  else
    printf 'a CUDA toolkit compatible with %s' "${TORCH_LOCAL_VERSION}"
  fi
}

export_cuda_home() {
  local cuda_home="$1"
  local cuda_lib_dir=""
  local cuda_toolkit_root=""
  local nvidia_cuda_dir=""
  local nvrtc_candidate=""
  local nvrtc_dir=""
  local nvrtc_lib=""
  export CUDA_HOME="${cuda_home}"
  export CUDACXX="${CUDA_HOME}/bin/nvcc"
  export CUDA_BIN_PATH="${CUDA_HOME}/bin"
  export PATH="${CUDA_HOME}/bin:${PATH}"

  if [[ -d "${CUDA_HOME}/targets/x86_64-linux/include" && -d "${CUDA_HOME}/targets/x86_64-linux/lib" ]]; then
    cuda_toolkit_root="${CUDA_HOME}/targets/x86_64-linux"
  else
    cuda_toolkit_root="${CUDA_HOME}"
  fi
  export CUDA_PATH="${cuda_toolkit_root}"
  export CUDA_TOOLKIT_ROOT="${cuda_toolkit_root}"
  export CUDA_INC_PATH="${cuda_toolkit_root}/include"

  if [[ -d "${cuda_toolkit_root}/lib64" ]]; then
    cuda_lib_dir="${cuda_toolkit_root}/lib64"
  elif [[ -d "${cuda_toolkit_root}/lib" ]]; then
    cuda_lib_dir="${cuda_toolkit_root}/lib"
  elif [[ -d "${CUDA_HOME}/lib64" ]]; then
    cuda_lib_dir="${CUDA_HOME}/lib64"
  elif [[ -d "${CUDA_HOME}/lib" ]]; then
    cuda_lib_dir="${CUDA_HOME}/lib"
  fi
  if [[ -n "${cuda_lib_dir}" ]]; then
    export CUDA_LIB_PATH="${cuda_lib_dir}"
    export LD_LIBRARY_PATH="${cuda_lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    if [[ -d "${cuda_lib_dir}/stubs" ]]; then
      export LIBRARY_PATH="${cuda_lib_dir}/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    fi
  fi
  for nvidia_cuda_dir in "${CONDA_PREFIX:-${CUDA_HOME}}"/lib/python*/site-packages/nvidia/*/include; do
    if [[ -d "${nvidia_cuda_dir}" ]]; then
      export CPATH="${nvidia_cuda_dir}${CPATH:+:${CPATH}}"
    fi
  done
  for nvidia_cuda_dir in "${CONDA_PREFIX:-${CUDA_HOME}}"/lib/python*/site-packages/nvidia/*/lib; do
    if [[ -d "${nvidia_cuda_dir}" ]]; then
      export LIBRARY_PATH="${nvidia_cuda_dir}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
      export LD_LIBRARY_PATH="${nvidia_cuda_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
  done
  for nvrtc_candidate in \
    "${cuda_toolkit_root}/lib64/libnvrtc.so"* \
    "${cuda_toolkit_root}/lib/libnvrtc.so"* \
    "${CONDA_PREFIX:-${CUDA_HOME}}"/lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*
  do
    if [[ -f "${nvrtc_candidate}" ]]; then
      nvrtc_lib="${nvrtc_candidate}"
      nvrtc_dir="$(dirname "${nvrtc_lib}")"
      export LD_LIBRARY_PATH="${nvrtc_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
      break
    fi
  done

  local cuda_cmake_args="-DCMAKE_CUDA_COMPILER=${CUDACXX} -DCUDA_TOOLKIT_ROOT_DIR=${cuda_toolkit_root} -DCUDA_TOOLKIT_TARGET_DIR=${cuda_toolkit_root} -DCUDAToolkit_ROOT=${cuda_toolkit_root} -DCUDA_NVCC_EXECUTABLE=${CUDACXX}${nvrtc_lib:+ -DCUDA_nvrtc_LIBRARY=${nvrtc_lib}}"
  export CMAKE_ARGS="${SPEED_BASE_CMAKE_ARGS:+${SPEED_BASE_CMAKE_ARGS} }${cuda_cmake_args}"
}

install_activation_hook() {
  local activate_dir="${CONDA_PREFIX}/etc/conda/activate.d"
  local deactivate_dir="${CONDA_PREFIX}/etc/conda/deactivate.d"
  mkdir -p "${activate_dir}" "${deactivate_dir}"

  cat > "${activate_dir}/speed.sh" <<EOF
# Generated by SPEED scripts/setup_env.sh.
export _SPEED_OLD_PYTHONPATH="\${PYTHONPATH-}"
export SPEED_ROOT="${REPO_DIR}"
export REPO_DIR="${REPO_DIR}"
export SCRIPT_DIR="${REPO_DIR}/scripts"
if [[ -f "\${SCRIPT_DIR}/cache_defaults.sh" ]]; then
  source "\${SCRIPT_DIR}/cache_defaults.sh"
fi
_speed_prepend_pythonpath() {
  case ":\${PYTHONPATH:-}:" in
    *":\$1:"*) ;;
    *) export PYTHONPATH="\$1\${PYTHONPATH:+:\${PYTHONPATH}}" ;;
  esac
}
_speed_prepend_pythonpath "${REPO_DIR}/vllm"
_speed_prepend_pythonpath "${REPO_DIR}/src/speed"
_speed_prepend_pythonpath "${REPO_DIR}/src"
_speed_prepend_pythonpath "${REPO_DIR}/open-instruct"
unset -f _speed_prepend_pythonpath
EOF

  cat > "${deactivate_dir}/speed.sh" <<'EOF'
# Generated by SPEED scripts/setup_env.sh.
if [[ "${_SPEED_OLD_PYTHONPATH+x}" == "x" ]]; then
  export PYTHONPATH="${_SPEED_OLD_PYTHONPATH}"
  unset _SPEED_OLD_PYTHONPATH
fi
unset SPEED_ROOT REPO_DIR SCRIPT_DIR
EOF
}

install_cuda_toolchain() {
  local cuda_home
  local cuda_libraries_dev_spec
  local cuda_toolkit_root

  if [[ -n "${SPEED_CUDA_HOME:-}" && ! -x "${SPEED_CUDA_HOME}/bin/nvcc" ]]; then
    if [[ "${SPEED_INSTALL_CUDA_NVCC:-1}" == "1" && -n "${CONDA_PREFIX:-}" && "${SPEED_CUDA_HOME}" == "${CONDA_PREFIX}" ]]; then
      unset SPEED_CUDA_HOME
    else
      echo "[setup_speed_env] ERROR: SPEED_CUDA_HOME does not contain bin/nvcc: ${SPEED_CUDA_HOME}" >&2
      exit 2
    fi
  fi
  if [[ -n "${SPEED_CUDA_HOME:-}" ]]; then
    if ! cuda_home_matches_required "${SPEED_CUDA_HOME}"; then
      echo "[setup_speed_env] ERROR: SPEED_CUDA_HOME has nvcc $(cuda_home_version "${SPEED_CUDA_HOME}") but ${TORCH_VERSION}+${TORCH_LOCAL_VERSION} requires $(cuda_requirement_label)." >&2
      exit 2
    fi
  fi

  if [[ "${SPEED_INSTALL_CUDA_NVCC:-1}" == "1" ]]; then
    if [[ -z "${SPEED_CUDA_HOME:-}" ]] && {
      [[ -z "${CONDA_PREFIX:-}" ]] || [[ ! -x "${CONDA_PREFIX}/bin/nvcc" ]] || ! cuda_home_matches_required "${CONDA_PREFIX}"
    }; then
      echo "[setup_speed_env] installing cuda-nvcc=${CUDA_NVCC_VERSION} for ${TORCH_LOCAL_VERSION}"
      run_conda_package install -y -c nvidia "cuda-nvcc=${CUDA_NVCC_VERSION}"
    fi
  fi

  if ! cuda_home="$(resolve_cuda_home)"; then
    echo "[setup_speed_env] ERROR: nvcc was not found." >&2
    echo "[setup_speed_env]        Keep SPEED_INSTALL_CUDA_NVCC=1, or set SPEED_CUDA_HOME to $(cuda_requirement_label)." >&2
    exit 2
  fi
  if ! cuda_home_matches_required "${cuda_home}"; then
    echo "[setup_speed_env] ERROR: found nvcc $(cuda_home_version "${cuda_home}") at ${cuda_home}, but ${TORCH_VERSION}+${TORCH_LOCAL_VERSION} requires $(cuda_requirement_label)." >&2
    echo "[setup_speed_env]        Unset CUDA_HOME/SPEED_CUDA_HOME and keep SPEED_INSTALL_CUDA_NVCC=1, or provide a matching toolkit." >&2
    exit 2
  fi
  if [[ -d "${cuda_home}/targets/x86_64-linux/include" ]]; then
    cuda_toolkit_root="${cuda_home}/targets/x86_64-linux"
  else
    cuda_toolkit_root="${cuda_home}"
  fi
  if [[ "${SPEED_INSTALL_CUDA_LIBRARIES_DEV:-1}" == "1" && "${cuda_home}" == "${CONDA_PREFIX:-}" && ! -f "${cuda_toolkit_root}/include/cublas_v2.h" ]]; then
    cuda_libraries_dev_spec="cuda-libraries-dev"
    if [[ -n "${CUDA_REQUIRED_VERSION}" ]]; then
      cuda_libraries_dev_spec="cuda-libraries-dev=${CUDA_REQUIRED_VERSION}.*"
    fi
    echo "[setup_speed_env] installing ${cuda_libraries_dev_spec} for vLLM CUDA headers"
    run_conda_package install -y -c nvidia "${cuda_libraries_dev_spec}"
  fi
  echo "[setup_speed_env] CUDA toolkit: ${cuda_home} (nvcc $(cuda_home_version "${cuda_home}"))"
  export_cuda_home "${cuda_home}"
}

remove_conflicting_vendor_editables() {
  if [[ "${SPEED_REGISTER_VENDOR_EDITABLES:-0}" != "1" ]]; then
    python -m pip uninstall -y open-instruct speed-olmes >/dev/null 2>&1 || true
  fi
}

install_build_tools() {
  python -m pip install \
    --upgrade \
    pip \
    "setuptools>=77.0.3,<80.0.0" \
    wheel \
    packaging \
    cmake \
    ninja \
    setuptools-scm
}

alpaca_eval_imports() {
  python - <<'PY' >/dev/null 2>&1
import importlib

importlib.import_module("alpaca_eval")
PY
}

install_alpaca_eval_runtime() {
  if [[ "${SPEED_INSTALL_ALPACA_EVAL}" != "1" ]]; then
    return 0
  fi
  if alpaca_eval_imports; then
    echo "[setup_speed_env] alpaca_eval already installed"
    return 0
  fi

  echo "[setup_speed_env] installing alpaca_eval runtime"
  python -m pip install "${ALPACA_EVAL_INSTALL_SPEC}"
}

longbench_metric_deps_import() {
  python - <<'PY' >/dev/null 2>&1
import importlib

for name in ("jieba", "fuzzywuzzy", "rouge"):
    importlib.import_module(name)
PY
}

install_longbench_metric_deps() {
  if [[ "${SPEED_INSTALL_LONGBENCH_DEPS}" != "1" ]]; then
    return 0
  fi
  if longbench_metric_deps_import; then
    echo "[setup_speed_env] LongBench metric deps already installed"
    return 0
  fi

  echo "[setup_speed_env] installing LongBench metric deps"
  python -m pip install rouge jieba fuzzywuzzy
}

torch_stack_matches() {
  python - <<PY >/dev/null 2>&1
import torch
import torchaudio
import torchvision

expected = {
    "torch": "${TORCH_VERSION}+${TORCH_LOCAL_VERSION}",
    "torchaudio": "${TORCHAUDIO_VERSION}+${TORCH_LOCAL_VERSION}",
    "torchvision": "${TORCHVISION_VERSION}+${TORCH_LOCAL_VERSION}",
}
actual = {
    "torch": torch.__version__,
    "torchaudio": torchaudio.__version__,
    "torchvision": torchvision.__version__,
}
raise SystemExit(0 if actual == expected else 1)
PY
}

install_torch_stack() {
  if torch_stack_matches; then
    echo "[setup_speed_env] torch stack already installed: ${TORCH_VERSION}+${TORCH_LOCAL_VERSION}"
    return 0
  fi

  python -m pip install \
    --force-reinstall \
    --index-url "${TORCH_INDEX_URL}" \
    "torch==${TORCH_VERSION}+${TORCH_LOCAL_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}+${TORCH_LOCAL_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}+${TORCH_LOCAL_VERSION}"
}

compiler_version() {
  local compiler="$1"
  "${compiler}" --version 2>/dev/null | head -n 1 | grep -Eo '[0-9]+([.][0-9]+)+' | head -n 1
}

compiler_supports_cuda_host_builds() {
  local compiler="$1"
  local version=""

  [[ -x "${compiler}" ]] || compiler="$(command -v "${compiler}" 2>/dev/null || true)"
  [[ -n "${compiler}" && -x "${compiler}" ]] || return 1
  version="$(compiler_version "${compiler}")"
  [[ -n "${version}" ]] || return 1
  version_ge "${version}" "6.0" && version_lt "${version}" "14.0"
}

resolve_flash_attn_cxx() {
  local candidate
  for candidate in \
    "${SPEED_FLASH_ATTN_CXX:-}" \
    "${CXX:-}" \
    g++-13 \
    g++-12 \
    g++-11 \
    /usr/bin/g++-13 \
    /usr/bin/g++-12 \
    /usr/bin/g++-11 \
    g++ \
    c++
  do
    [[ -n "${candidate}" ]] || continue
    if compiler_supports_cuda_host_builds "${candidate}"; then
      command -v "${candidate}" 2>/dev/null || printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

cc_for_cxx() {
  local cxx="$1"
  local cc=""
  case "${cxx}" in
    *g++*) cc="${cxx%g++*}gcc${cxx##*g++}" ;;
    *c++*) cc="${cxx%c++*}cc${cxx##*c++}" ;;
  esac
  if [[ -n "${cc}" && -x "${cc}" ]]; then
    printf '%s\n' "${cc}"
  else
    printf '%s\n' "${CC:-cc}"
  fi
}

install_flash_attn() {
  local flash_attn_cxx=""
  local flash_attn_cc=""

  if flash_attn_cxx="$(resolve_flash_attn_cxx)"; then
    flash_attn_cc="$(cc_for_cxx "${flash_attn_cxx}")"
    echo "[setup_speed_env] flash-attn host compiler: ${flash_attn_cxx} ($(compiler_version "${flash_attn_cxx}"))"
    CC="${flash_attn_cc}" CXX="${flash_attn_cxx}" CUDAHOSTCXX="${flash_attn_cxx}" \
      python -m pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation
    return $?
  fi

  echo "[setup_speed_env] WARNING: no CUDA-compatible C++ host compiler found for flash-attn source builds." >&2
  echo "[setup_speed_env]          CUDA ${CUDA_REQUIRED_VERSION:-${CUDA_MIN_VERSION:-12}} rejects GCC >= 14; set SPEED_FLASH_ATTN_CXX=/path/to/g++-13 if needed." >&2
  python -m pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation
}

remove_stale_vllm_cuda_artifacts() {
  local ext_path="${REPO_DIR}/vllm/vllm/_C.abi3.so"

  case "${TORCH_CUDA_ARCH_LIST}" in
    *12.0*) ;;
    *) return 0 ;;
  esac
  [[ -f "${ext_path}" ]] || return 0
  command -v strings >/dev/null 2>&1 || return 0
  if (set +o pipefail; strings "${ext_path}" 2>/dev/null | grep -qE 'sm_120|\.target sm_120'); then
    return 0
  fi

  echo "[setup_speed_env] removing stale local vLLM CUDA artifacts without sm_120"
  rm -f \
    "${REPO_DIR}/vllm/vllm/_C.abi3.so" \
    "${REPO_DIR}/vllm/vllm/_C_stable_libtorch.abi3.so" \
    "${REPO_DIR}/vllm/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so" \
    "${REPO_DIR}/vllm/vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so"
  rm -rf "${REPO_DIR}/vllm/build"
}

install_cuda_toolchain
remove_conflicting_vendor_editables
install_activation_hook
install_build_tools
install_torch_stack
export_cuda_home "$(resolve_cuda_home)"
export TORCH_CUDA_ARCH_LIST
export VLLM_VERSION_OVERRIDE="0.20.2rc1.dev140+${TORCH_LOCAL_VERSION}"
echo "[setup_speed_env] TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
remove_stale_vllm_cuda_artifacts
export MAX_JOBS="${SPEED_VLLM_MAX_JOBS}"
export NVCC_THREADS="${SPEED_VLLM_NVCC_THREADS}"
echo "[setup_speed_env] vLLM build parallelism: MAX_JOBS=${MAX_JOBS} NVCC_THREADS=${NVCC_THREADS}"
python -m pip install \
  --no-build-isolation \
  --extra-index-url "${TORCH_INDEX_URL}" \
  -r "${REPO_DIR}/requirements.txt"
install_alpaca_eval_runtime
install_longbench_metric_deps

# Vendored open-instruct and OLMES are loaded from source by the Slurm scripts
# through PYTHONPATH. Do not register them as editable packages here: their
# upstream metadata still conflicts with the torch/numpy pins required by the
# patched vLLM runtime.
if [[ "${SPEED_REGISTER_VENDOR_EDITABLES:-0}" == "1" ]]; then
  python -m pip install --no-deps -e "${REPO_DIR}/open-instruct"
  python -m pip install --no-deps -e "${REPO_DIR}/olmes"
fi

if [[ "${SPEED_INSTALL_FLASH_ATTN:-1}" == "1" ]]; then
  if ! install_flash_attn; then
    if [[ "${SPEED_REQUIRE_FLASH_ATTN}" == "1" ]]; then
      echo "[setup_speed_env] ERROR: flash-attn==${FLASH_ATTN_VERSION} install failed." >&2
      echo "[setup_speed_env]        If the log mentions GCC >= 14, install/use GCC 13 and rerun with SPEED_FLASH_ATTN_CXX=/path/to/g++-13." >&2
      echo "[setup_speed_env]        Rerun with SPEED_REQUIRE_FLASH_ATTN=0 only for CPU/debug installs that will use USE_FLASH_ATTN=0." >&2
      exit 2
    fi
    echo "[setup_speed_env] WARNING: flash-attn install failed. Training can still run with USE_FLASH_ATTN=0." >&2
  fi
fi

export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}/vllm${PYTHONPATH:+:${PYTHONPATH}}"

python - <<'PY'
import os
from pathlib import Path
import cloudpickle
import datasets
import huggingface_hub
import ray
import torch
import transformers
import vllm

repo_vllm = (Path(os.environ["REPO_DIR"]) / "vllm").resolve()
if not getattr(vllm, "__file__", None):
    raise RuntimeError(
        "Imported vllm as a namespace package. Ensure REPO_DIR/vllm appears "
        "before REPO_DIR on PYTHONPATH."
    )
loaded_vllm = Path(vllm.__file__).resolve()
if repo_vllm not in loaded_vllm.parents:
    raise RuntimeError(
        f"Expected patched local vLLM from {repo_vllm}, but imported {loaded_vllm}"
    )
print(f"[setup_speed_env] cloudpickle={cloudpickle.__version__}")
print(f"[setup_speed_env] datasets={datasets.__version__}")
print(f"[setup_speed_env] transformers={transformers.__version__}")
print(f"[setup_speed_env] huggingface_hub={huggingface_hub.__version__}")
print(f"[setup_speed_env] ray={ray.__version__}")
print(f"[setup_speed_env] torch={torch.__version__}")
print(f"[setup_speed_env] torch_cuda={torch.version.cuda}")
print(f"[setup_speed_env] torch_cuda_arch_list={','.join(torch.cuda.get_arch_list())}")
print(f"[setup_speed_env] vllm={getattr(vllm, '__version__', 'unknown')}")
print(f"[setup_speed_env] vllm_path={loaded_vllm}")
print(f"[setup_speed_env] CUDA_HOME={os.environ.get('CUDA_HOME', '')}")
if os.environ.get("SPEED_INSTALL_FLASH_ATTN", "1") == "1":
    try:
        import flash_attn
    except Exception:
        if os.environ.get("SPEED_REQUIRE_FLASH_ATTN", "1") == "1":
            raise
    else:
        print(f"[setup_speed_env] flash_attn={getattr(flash_attn, '__version__', 'unknown')}")

target_arches = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
if "12.0" in target_arches:
    import shutil
    import subprocess

    strings = shutil.which("strings")
    ext_path = repo_vllm / "vllm" / "_C.abi3.so"
    if strings and ext_path.exists():
        result = subprocess.run(
            [strings, str(ext_path)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        if "sm_120" not in result.stdout and ".target sm_120" not in result.stdout:
            raise RuntimeError(
                "patched vLLM extension was not built for sm_120. "
                "Remove stale local vLLM build artifacts and rerun setup with "
                "SPEED_TORCH_CUDA_ARCH_LIST including 12.0."
            )
        print("[setup_speed_env] vllm_cuda_arch_check=sm_120")
PY

echo "[setup_speed_env] ready: conda activate ${ENV_NAME}"
