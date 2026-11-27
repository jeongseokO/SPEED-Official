#!/usr/bin/env bash

speed_torch_cuda_arch_preflight() {
  local label="${1:-[SPEED]}"
  local python_bin="${2:-python}"
  local require_cuda="${3:-1}"

  case "${SPEED_CUDA_PREFLIGHT:-1}" in
    0|false|False|FALSE|no|No|NO|off|Off|OFF)
      return 0
      ;;
  esac

  "${python_bin}" - "${label}" "${require_cuda}" <<'PY'
import os
import sys

label = sys.argv[1]
require_cuda = sys.argv[2] not in {"0", "false", "False", "no", "off"}

try:
    import torch
except Exception as exc:
    print(f"{label} ERROR: cannot import torch for CUDA preflight: {type(exc).__name__}: {exc}", file=sys.stderr)
    raise SystemExit(2)

print(f"{label} CUDA preflight")
print(f"  torch={torch.__version__} | torch_cuda={torch.version.cuda}")
print(f"  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")

arch_list = list(getattr(torch.cuda, "get_arch_list", lambda: [])())
print(f"  torch_arch_list={','.join(arch_list) if arch_list else '<empty>'}")

def version_tuple(value):
    if not value:
        return ()
    out = []
    for part in value.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            out.append(int(digits))
    return tuple(out)

if not torch.cuda.is_available():
    if require_cuda:
        print(f"{label} ERROR: CUDA is not visible to this runtime.", file=sys.stderr)
        print(f"{label}        Submit through a GPU Slurm allocation or check CUDA_VISIBLE_DEVICES.", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(0)

unsupported = []
cuda_too_old = []
torch_cuda = version_tuple(torch.version.cuda)
for idx in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(idx)
    sm = f"sm_{props.major}{props.minor}"
    compute = f"compute_{props.major}{props.minor}"
    total_gib = props.total_memory / (1024 ** 3)
    print(f"  GPU[{idx}]={props.name} | capability={sm} | total_memory={total_gib:.2f} GiB")
    if props.major >= 12 and torch_cuda < (12, 9):
        cuda_too_old.append(sm)
    if sm not in arch_list and compute not in arch_list:
        # A compatible lower-minor cubin or PTX can run on this GPU.
        try:
            (torch.ones(1, device=f"cuda:{idx}") + 1).cpu()
        except RuntimeError as exc:
            print(f"{label} CUDA probe failed for {sm}: {exc}", file=sys.stderr)
            unsupported.append(sm)

if cuda_too_old:
    uniq = ",".join(sorted(set(cuda_too_old)))
    print(
        f"{label} ERROR: allocated GPU capability {uniq} requires a PyTorch CUDA >= 12.9 runtime.",
        file=sys.stderr,
    )
    print(f"{label}        Current torch={torch.__version__} reports torch_cuda={torch.version.cuda}.", file=sys.stderr)
    print(f"{label}        Recreate the environment with scripts/setup_env.sh or install the cu129 torch stack.", file=sys.stderr)
    raise SystemExit(2)

if unsupported:
    uniq = ",".join(sorted(set(unsupported)))
    supported = ",".join(arch_list) if arch_list else "<empty>"
    print(
        f"{label} ERROR: allocated GPU capability {uniq} is not supported by this PyTorch CUDA wheel.",
        file=sys.stderr,
    )
    print(f"{label}        Supported wheel architectures: {supported}", file=sys.stderr)
    print(
        f"{label}        Request a compatible Slurm GPU or rebuild/reinstall torch/vLLM/FlashAttention with this architecture.",
        file=sys.stderr,
    )
    print(f"{label}        Re-run setup for that GPU or submit to a supported GPU type.", file=sys.stderr)
    raise SystemExit(2)
PY
}
