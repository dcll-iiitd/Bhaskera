#!/usr/bin/env bash
# =============================================================================
# Bhaskera — one-command setup
# Works on: a GPU workstation or cloud VM, an HPC login/compute node (module,
# spack or SLURM), or a CPU-only machine (development / tests).
#
# Usage:
#   bash setup.sh [options]
#
# Options (each also settable as an environment variable):
#   --venv PATH       virtualenv location            (BHASKERA_VENV, default ./.venv)
#   --cuda X.Y        skip detection, use this CUDA  (BHASKERA_CUDA)
#   --cpu             CPU-only install: tests, configs, HF inference
#   --no-vllm         skip vLLM; inference falls back to HF generate (BHASKERA_NO_VLLM=1)
#   --no-flash-attn   skip flash-attn; use attn_impl: sdpa      (BHASKERA_NO_FLASH_ATTN=1)
#   --ssm             also build mamba-ssm + causal-conv1d (Mamba / hybrid
#                     state-space models need their kernels to train) (BHASKERA_SSM=1)
#   --dev             also install pytest + ruff
#   -h, --help        show this help
# =============================================================================
set -euo pipefail

usage() { sed -n '3,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }
BHASKERA_DEV=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)          BHASKERA_VENV="$2"; shift 2 ;;
        --cuda)          BHASKERA_CUDA="$2"; shift 2 ;;
        --cpu)           BHASKERA_CUDA=cpu; shift ;;
        --no-vllm)       BHASKERA_NO_VLLM=1; shift ;;
        --no-flash-attn) BHASKERA_NO_FLASH_ATTN=1; shift ;;
        --ssm)           BHASKERA_SSM=1; shift ;;
        --dev)           BHASKERA_DEV=1; shift ;;
        -h|--help)       usage ;;
        *) echo "Unknown option: $1 (see bash setup.sh --help)" >&2; exit 2 ;;
    esac
done

PROBE_TIMEOUT=120

# Log helpers. All four write to stderr so that functions like detect_cuda
# and spack_load_cuda — which return a value by echoing to stdout — don't
# pollute their return value with progress messages when called inside
# `$(...)` command substitution.
die()  { echo "❌  $*" >&2; exit 1; }
info() { echo "ℹ️   $*" >&2; }
ok()   { echo "✅  $*" >&2; }
warn() { echo "⚠️   $*" >&2; }

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: pure-bash version comparison (no bc needed)
# ver_to_int "12.4" → 1204
# ─────────────────────────────────────────────────────────────────────────────
ver_to_int() {
    local major minor
    major=$(echo "$1" | cut -d. -f1)
    minor=$(echo "$1" | cut -d. -f2)
    printf "%d%02d" "${major:-0}" "${minor:-0}"
}

ver_lt() { [[ $(ver_to_int "$1") -lt $(ver_to_int "$2") ]]; }

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: map CUDA version → PyTorch wheel tag
# ─────────────────────────────────────────────────────────────────────────────
cuda_to_torch_tag() {
    local ver="$1"
    [[ "$ver" == "cpu" ]] && echo "cpu" && return

    local f; f=$(echo "$ver" | grep -oP '^\d+\.\d+' || echo "0.0")

    # nvidia-smi reports the newest CUDA the *driver* supports; pick the
    # newest PyTorch wheel tag that driver can run.
    if   ver_lt "$f" "12.1"; then echo "cu118"
    elif ver_lt "$f" "12.4"; then echo "cu121"
    elif ver_lt "$f" "12.6"; then echo "cu124"
    elif ver_lt "$f" "12.8"; then echo "cu126"
    elif ver_lt "$f" "13.0"; then echo "cu128"
    else                          echo "cu130"
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: try to load CUDA via Spack and return version
# Picks the newest stable CUDA (12.4.x with gcc) automatically
# ─────────────────────────────────────────────────────────────────────────────
spack_load_cuda() {
    # Check if spack is available (either already on PATH or via setup script)
    local spack_setup="${BHASKERA_SPACK_SETUP:-${SPACK_ROOT:+$SPACK_ROOT/share/spack/setup-env.sh}}"

    if ! command -v spack &>/dev/null; then
        if [[ -n "$spack_setup" && -f "$spack_setup" ]]; then
            info "Sourcing Spack from $spack_setup"
            # shellcheck disable=SC1090
            source "$spack_setup"
        else
            return 1
        fi
    fi

    command -v spack &>/dev/null || return 1

    info "Spack found — finding best CUDA..."

    # List all available cuda specs, pick newest 12.x compiled with gcc
    # Output format: hash cuda@version ...%compiler...
    local best_hash best_ver
    best_hash=""
    best_ver="0.0"

    while IFS= read -r line; do
        local hash ver
        hash=$(echo "$line" | grep -oP '^\s*\K[a-z0-9]+')
        ver=$(echo  "$line" | grep -oP 'cuda@\K[0-9]+\.[0-9]+\.[0-9]+')
        [[ -z "$hash" || -z "$ver" ]] && continue

        # Only consider CUDA 12.x built with gcc (most compatible for PyTorch)
        echo "$line" | grep -q '%gcc' || continue
        echo "$ver"  | grep -q '^12\.' || continue

        local major_minor; major_minor=$(echo "$ver" | grep -oP '^\d+\.\d+')
        if ver_lt "$best_ver" "$major_minor"; then
            best_ver="$major_minor"
            best_hash="$hash"
        fi
    done < <(spack find --format "{hash:7} cuda@{version} %{compiler}" 2>/dev/null || true)

    # Fall back: any 12.x if no gcc build found
    if [[ -z "$best_hash" ]]; then
        while IFS= read -r line; do
            local hash ver
            hash=$(echo "$line" | grep -oP '^\s*\K[a-z0-9]+')
            ver=$(echo  "$line" | grep -oP 'cuda@\K[0-9]+\.[0-9]+\.[0-9]+')
            [[ -z "$hash" || -z "$ver" ]] && continue
            echo "$ver" | grep -q '^12\.' || continue

            local major_minor; major_minor=$(echo "$ver" | grep -oP '^\d+\.\d+')
            if ver_lt "$best_ver" "$major_minor"; then
                best_ver="$major_minor"
                best_hash="$hash"
            fi
        done < <(spack find --format "{hash:7} cuda@{version} %{compiler}" 2>/dev/null || true)
    fi

    if [[ -z "$best_hash" ]]; then
        warn "No suitable CUDA 12.x found in Spack"
        return 1
    fi

    info "Loading Spack CUDA $best_ver (hash /$best_hash)..."
    spack load "/$best_hash" 2>/dev/null || {
        warn "spack load /$best_hash failed"
        return 1
    }

    echo "$best_ver"
}

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: SLURM probe — fallback if everything else fails
# ─────────────────────────────────────────────────────────────────────────────
slurm_probe_cuda() {
    local probe_dir; probe_dir=$(mktemp -d)
    local out="$probe_dir/cuda_ver.txt"

    cat > "$probe_dir/probe.sh" <<PROBE
#!/usr/bin/env bash
#SBATCH --job-name=bhaskera-probe
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:02:00
#SBATCH --output=$out
nvidia-smi 2>/dev/null | grep -oP "CUDA Version: \\K[0-9]+\\.[0-9]+" | head -1 || echo "cpu"
PROBE

    local jid
    jid=$(sbatch "$probe_dir/probe.sh" 2>/dev/null | grep -oP '\d+$' || true)

    if [[ -z "$jid" ]]; then
        # Try to find a GPU partition and retry
        local gpu_partition
        gpu_partition=$(sinfo -h -o "%P %G" 2>/dev/null \
            | grep -v "null" | grep "gpu" | head -1 \
            | awk '{print $1}' | tr -d '*' || true)

        if [[ -n "$gpu_partition" ]]; then
            info "Retrying probe on partition: $gpu_partition"
            sed -i "s|#SBATCH --gres=gpu:1|#SBATCH --gres=gpu:1\n#SBATCH --partition=$gpu_partition|" \
                "$probe_dir/probe.sh"
            jid=$(sbatch "$probe_dir/probe.sh" 2>/dev/null | grep -oP '\d+$' || true)
        fi

        if [[ -z "$jid" ]]; then
            warn "Could not submit SLURM probe job"
            rm -rf "$probe_dir"
            echo "cpu"; return
        fi
    fi

    info "Probe job $jid submitted — waiting up to ${PROBE_TIMEOUT}s..."
    local elapsed=0
    while [[ ! -f "$out" ]]; do
        sleep 5; elapsed=$(( elapsed + 5 ))
        if (( elapsed >= PROBE_TIMEOUT )); then
            warn "Probe job timed out"
            scancel "$jid" 2>/dev/null || true
            rm -rf "$probe_dir"
            echo "cpu"; return
        fi
        local state
        state=$(squeue -j "$jid" -h -o "%T" 2>/dev/null || echo "DONE")
        if [[ "$state" == "FAILED" || "$state" == "CANCELLED" ]]; then
            rm -rf "$probe_dir"; echo "cpu"; return
        fi
    done

    local result; result=$(cat "$out" | tr -d '[:space:]')
    rm -rf "$probe_dir"
    echo "$result"
}

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: detect CUDA — full layered strategy
# ─────────────────────────────────────────────────────────────────────────────
detect_cuda() {
    # Layer 0: manual override
    if [[ -n "${BHASKERA_CUDA:-}" ]]; then
        info "Manual override: CUDA $BHASKERA_CUDA"
        echo "$BHASKERA_CUDA"; return
    fi

    # Layer 1: env vars set by module load / spack load already done by user
    for var in CUDA_VERSION CUDA_VER; do
        if [[ -n "${!var:-}" ]]; then
            info "Found \$$var = ${!var}"
            echo "${!var}"; return
        fi
    done

    # Layer 2: CUDA_HOME path encodes version
    if [[ -n "${CUDA_HOME:-}" ]]; then
        local v; v=$(echo "$CUDA_HOME" | grep -oP '(?<=cuda-)\d+\.\d+' | head -1 || true)
        if [[ -n "$v" ]]; then
            info "Parsed CUDA $v from CUDA_HOME=$CUDA_HOME"
            echo "$v"; return
        fi
    fi

    # Layer 3: nvcc already on PATH (spack/module already loaded)
    if command -v nvcc &>/dev/null; then
        local v; v=$(nvcc --version 2>/dev/null \
            | grep -oP "release \K[0-9]+\.[0-9]+" | head -1 || true)
        if [[ -n "$v" ]]; then
            info "nvcc reports CUDA $v"
            echo "$v"; return
        fi
    fi

    # Layer 4: nvidia-smi (works on local machines and compute nodes)
    if command -v nvidia-smi &>/dev/null; then
        local v; v=$(nvidia-smi 2>/dev/null \
            | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" | head -1 || true)
        if [[ -n "$v" ]]; then
            info "nvidia-smi reports CUDA $v"
            echo "$v"; return
        fi
    fi

    # Layer 5: Spack — auto-load best available CUDA 12.x
    if command -v spack &>/dev/null || [[ -n "${BHASKERA_SPACK_SETUP:-}" || -n "${SPACK_ROOT:-}" ]]; then
        local v; v=$(spack_load_cuda || true)
        if [[ -n "$v" && "$v" != "cpu" ]]; then
            # After spack load, nvcc is now on PATH — confirm
            if command -v nvcc &>/dev/null; then
                local confirmed
                confirmed=$(nvcc --version 2>/dev/null \
                    | grep -oP "release \K[0-9]+\.[0-9]+" | head -1 || true)
                [[ -n "$confirmed" ]] && { echo "$confirmed"; return; }
            fi
            echo "$v"; return
        fi
    fi

    # Layer 6: SLURM probe (last resort — submits a mini job)
    if command -v sbatch &>/dev/null && [[ -z "${SLURM_JOB_ID:-}" ]]; then
        info "Falling back to SLURM compute node probe..."
        local v; v=$(slurm_probe_cuda)
        if [[ -n "$v" && "$v" != "cpu" ]]; then
            echo "$v"; return
        fi
    fi

    warn "No CUDA detected anywhere — falling back to CPU-only"
    echo "cpu"
}

# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION: pick best venv path
# ─────────────────────────────────────────────────────────────────────────────
pick_venv_path() {
    [[ -n "${BHASKERA_VENV:-}" ]] && echo "$BHASKERA_VENV" && return

    echo "$PWD/.venv"
}

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "══════════════════════════════════════════"
echo "  Bhaskera Setup"
echo "══════════════════════════════════════════"
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CUDA_VER=$(detect_cuda)
TORCH_TAG=$(cuda_to_torch_tag "$CUDA_VER")
TORCH_INDEX="https://download.pytorch.org/whl/${TORCH_TAG}"
VENV=$(pick_venv_path)

echo ""
info "CUDA version  : $CUDA_VER"
info "PyTorch tag   : $TORCH_TAG"
info "Index URL     : $TORCH_INDEX"
info "Venv location : $VENV"
echo ""

# ── ensure uv is available ───────────────────────────────────────────────────
if ! command -v uv &>/dev/null; then
    info "uv not found — installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# ── create venv pinned to Python 3.12 ───────────────────────────────────────
uv venv "$VENV" --python 3.12 --allow-existing   # re-running updates in place

source "$VENV/bin/activate"

# ── torch: via vLLM on GPU nodes, plain wheel otherwise ──────────────────────
# vLLM (the preferred inference backend, also the RL rollout engine) pins an
# exact torch build; installing it first lets it choose torch, and the
# training stack runs on that same torch (one environment for train + serve).
# BHASKERA_NO_VLLM=1 (or a CPU-only node) installs plain torch instead and
# inference uses the HF generate fallback.
if [[ "$CUDA_VER" != "cpu" && "${BHASKERA_NO_VLLM:-0}" != "1" ]]; then
    info "Installing vLLM (brings its pinned CUDA torch build)..."
    uv pip install vllm --torch-backend=auto --quiet
else
    uv pip install torch torchvision torchaudio \
        --index-url "$TORCH_INDEX" \
        --quiet
fi

# ── install bhaskera ────────────────────────────────────────────────────────
# This pulls in liger-kernel (declared in pyproject.toml) too — it's a pure
# Python package on top of the torch+triton we just installed, so it slots
# in without any CUDA-compiler dance.
EXTRAS="wandb,mlflow"
[[ "$BHASKERA_DEV" == "1" ]] && EXTRAS="$EXTRAS,dev"
uv pip install -e "$SCRIPT_DIR[$EXTRAS]" --quiet

# torch's extension builder refuses an nvcc whose CUDA major version differs
# from torch's; used by the flash-attn and --ssm builds below.
TORCH_CUDA=$(python -c "import torch; print(torch.version.cuda or '')")
match_cuda_home() {
    local want="${TORCH_CUDA%%.*}" best="" best_minor=-1 c v
    for c in "${CUDA_HOME:-}" "$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo /x/x)")")" /usr/local/cuda /usr/local/cuda-*; do
        [[ -x "$c/bin/nvcc" ]] || continue
        v=$("$c/bin/nvcc" --version | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1)
        [[ "${v%%.*}" == "$want" ]] || continue
        if (( ${v#*.} > best_minor )); then best="$c"; best_minor=${v#*.}; fi
    done
    echo "$best"
}

# ── install flash-attn (GPU only, post-torch, out-of-band) ──────────────────
# flash-attn ships a CUDA extension whose setup.py imports torch at build
# time. PEP-517 build isolation hides the torch we just installed, so we
# must pass --no-build-isolation. We also pre-install its build-time deps
# (packaging, ninja, wheel) into the same env so the build sees them.
#
# This step is intentionally:
#   * skipped on CPU-only setups (nothing to build against)
#   * capped at MAX_JOBS=4 to avoid OOM-ing the login node during compile
#   * non-fatal — if the build fails (e.g. nvcc missing on a login node,
#     or an unsupported GPU arch), the rest of the framework still works
#     with attn_impl=sdpa or eager. We surface a clear message so the user
#     can retry on a compute node.
if [[ "$CUDA_VER" != "cpu" && "${BHASKERA_NO_FLASH_ATTN:-0}" == "1" ]]; then
    info "Skipping flash-attn (--no-flash-attn) — set model.attn_impl: sdpa"
elif [[ "$CUDA_VER" != "cpu" ]]; then
    echo ""
    info "Installing flash-attn (CUDA extension — may take several minutes on first build)..."

    # Build-time prerequisites for flash-attn's setup.py.
    # setuptools is explicit: `uv venv` creates minimal environments without
    # it, and `--no-build-isolation` means the build sees exactly this env
    # (no isolated build backend to pull setuptools in behind the scenes).
    uv pip install setuptools packaging ninja wheel --quiet

    # Cap build parallelism — flash-attn's nvcc jobs are memory-hungry
    export MAX_JOBS="${MAX_JOBS:-4}"

    # torch's extension builder refuses an nvcc whose CUDA major version
    # differs from the one torch was built with (vLLM may pull e.g. a cu13x
    # torch while /usr/local/cuda still points at 12.x). Find a matching
    # toolkit among CUDA_HOME, nvcc on PATH and /usr/local/cuda-*.
    FA_CUDA_HOME=$(match_cuda_home)
    if [[ -n "$FA_CUDA_HOME" ]]; then
        export CUDA_HOME="$FA_CUDA_HOME" PATH="$FA_CUDA_HOME/bin:$PATH"
        info "Using CUDA toolkit $FA_CUDA_HOME for a flash-attn build (torch built with CUDA $TORCH_CUDA)"
    fi

    # Wheels built here are cached per torch build, so other machines that
    # share this home directory install in seconds instead of recompiling.
    TORCH_TAG_FULL=$(python -c "import torch; print(torch.__version__)")
    WHEEL_CACHE="${BHASKERA_WHEEL_CACHE:-$HOME/.cache/bhaskera/wheels}/torch-$TORCH_TAG_FULL"

    # Prebuilt wheels exist only for older torch builds; newer torch headers
    # need C++20, which flash-attn 2.x's setup.py does not request — so on a
    # failed default install, build the sdist with -std=c++20 for this GPU's
    # architecture only (much faster than all archs).
    build_flash_attn_cxx20() {
        [[ -n "$FA_CUDA_HOME" ]] || { warn "No CUDA toolkit with major version ${TORCH_CUDA%%.*} found (torch is built with CUDA $TORCH_CUDA) — cannot compile flash-attn. Install that toolkit or point CUDA_HOME at it, then rerun."; return 1; }
        local work arch
        work=$(mktemp -d)
        arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
        local url
        url=$(python -c "import json,urllib.request as u; d=json.load(u.urlopen('https://pypi.org/pypi/flash-attn/json')); print([x['url'] for x in d['urls'] if x['packagetype']=='sdist'][0])") || return 1
        curl -sL -o "$work/fa.tar.gz" "$url" && tar xzf "$work/fa.tar.gz" -C "$work" || return 1
        local src; src=$(ls -d "$work"/flash_attn-*/ | head -1)
        sed -i 's/std=c++17/std=c++20/g' "$src/setup.py"
        mkdir -p "$WHEEL_CACHE"
        info "Compiling flash-attn for sm_${arch:-90} (MAX_JOBS=$MAX_JOBS) — this takes a while..."
        FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-${arch:-90}}" FLASH_ATTENTION_FORCE_BUILD=TRUE \
            uv build --wheel --no-build-isolation -q -o "$WHEEL_CACHE" "$src" || return 1
        uv pip install "$WHEEL_CACHE"/flash_attn-*.whl --quiet
    }
    cached_flash_attn() {
        [[ -n "${BHASKERA_FLASH_ATTN_WHEEL:-}" ]] && { uv pip install "$BHASKERA_FLASH_ATTN_WHEEL" --quiet; return; }
        ls "$WHEEL_CACHE"/flash_attn-*.whl &>/dev/null || return 1
        info "Using cached flash-attn wheel from $WHEEL_CACHE"
        uv pip install "$WHEEL_CACHE"/flash_attn-*.whl --quiet
    }
    # Default attempt: a matching prebuilt wheel (flash-attn's setup.py
    # downloads one when it exists) — only worth trying when nvcc matches.
    default_flash_attn() {
        [[ -n "$FA_CUDA_HOME" ]] || return 1
        uv pip install flash-attn --no-build-isolation --quiet
    }

    if cached_flash_attn || default_flash_attn || build_flash_attn_cxx20; then
        ok "flash-attn installed (MAX_JOBS=$MAX_JOBS)"
    else
        warn "flash-attn install failed — training will still work with"
        warn "  attn_impl: sdpa  (or null/eager) in your config."
        warn "To retry manually on a GPU/compute node with nvcc on PATH:"
        warn "  MAX_JOBS=4 uv pip install flash-attn --no-build-isolation"
    fi
else
    info "Skipping flash-attn (CPU-only setup — nothing to build against)"
fi

# ── state-space kernels (opt-in: --ssm) ─────────────────────────────────────
# mamba-ssm / causal-conv1d: without them, remote-code Mamba layers fall back
# to slow reference paths that often cannot be trained. Same recipe as
# flash-attn: wheel cache, else the default install, else the sdist built with
# -std=c++20 (newer torch headers need it) for this GPU's architecture only.
if [[ "${BHASKERA_SSM:-0}" == "1" && "$CUDA_VER" == "cpu" ]]; then
    warn "--ssm needs a CUDA install — skipped"
elif [[ "${BHASKERA_SSM:-0}" == "1" ]]; then
    echo ""
    info "Installing state-space kernels (causal-conv1d, mamba-ssm)..."
    uv pip install setuptools packaging ninja wheel --quiet
    export MAX_JOBS="${MAX_JOBS:-4}"
    [[ -z "${FA_CUDA_HOME:-}" ]] && FA_CUDA_HOME=$(match_cuda_home)
    [[ -n "${FA_CUDA_HOME:-}" ]] && export CUDA_HOME="$FA_CUDA_HOME" PATH="$FA_CUDA_HOME/bin:$PATH"
    TORCH_TAG_FULL=$(python -c "import torch; print(torch.__version__)")
    WHEEL_CACHE="${BHASKERA_WHEEL_CACHE:-$HOME/.cache/bhaskera/wheels}/torch-$TORCH_TAG_FULL"
    build_cxx20() {   # $1 = PyPI name, $2 = wheel file prefix, $3 = FORCE_BUILD variable
        [[ -n "${FA_CUDA_HOME:-}" ]] || { warn "no CUDA toolkit matching torch — cannot compile $1"; return 1; }
        local work arch url src
        work=$(mktemp -d)
        arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
        url=$(python -c "import json,sys,urllib.request as u; d=json.load(u.urlopen('https://pypi.org/pypi/'+sys.argv[1]+'/json')); print([x['url'] for x in d['urls'] if x['packagetype']=='sdist'][0])" "$1") || return 1
        curl -sL -o "$work/src.tar.gz" "$url" && tar xzf "$work/src.tar.gz" -C "$work" || return 1
        src=$(ls -d "$work"/*/ | head -1)
        sed -i 's/std=c++17/std=c++20/g' "$src/setup.py"
        mkdir -p "$WHEEL_CACHE"
        info "Compiling $1 for compute capability ${arch:-9.0} (MAX_JOBS=$MAX_JOBS)..."
        env "$3=TRUE" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-${arch:-9.0}}" \
            uv build --wheel --no-build-isolation -q -o "$WHEEL_CACHE" "$src" || return 1
        uv pip install --no-deps "$WHEEL_CACHE/$2"-*.whl --quiet
    }
    install_ssm_pkg() {   # $1 = PyPI name, $2 = wheel prefix, $3 = FORCE_BUILD variable
        if ls "$WHEEL_CACHE/$2"-*.whl &>/dev/null; then
            info "Using cached $1 wheel from $WHEEL_CACHE"
            uv pip install --no-deps "$WHEEL_CACHE/$2"-*.whl --quiet && return 0
        fi
        { [[ -n "${FA_CUDA_HOME:-}" ]] && uv pip install "$1" --no-build-isolation --no-deps --quiet; } \
            || build_cxx20 "$1" "$2" "$3"
    }
    if install_ssm_pkg causal-conv1d causal_conv1d CAUSAL_CONV1D_FORCE_BUILD \
       && install_ssm_pkg mamba-ssm mamba_ssm MAMBA_FORCE_BUILD \
       && python -c "import torch, causal_conv1d_cuda, selective_scan_cuda" 2>/dev/null; then
        ok "mamba-ssm + causal-conv1d installed"
    else
        warn "state-space kernels not installed — Mamba / hybrid models will not train efficiently"
        warn "  (or at all). Retry on a GPU node with a CUDA toolkit matching torch: bash setup.sh --ssm"
    fi
fi

# ── smoke test ───────────────────────────────────────────────────────────────
echo ""
echo "🔬 Smoke test:"
python - <<EOF
import importlib, sys, torch
print(f"   python       : {sys.version.split()[0]}")
print(f"   torch        : {torch.__version__}")
print(f"   CUDA built   : {torch.version.cuda}")
print(f"   CUDA visible : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPUs         : {torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}")
else:
    print("   (no GPU visible — expected on a CPU machine or a cluster login node)")

# Report optional accelerators — absence is not a failure.
try:
    lk = importlib.import_module("liger_kernel")
    print(f"   liger-kernel : {getattr(lk, '__version__', 'installed')}")
except Exception as e:
    print(f"   liger-kernel : NOT available ({type(e).__name__})")

try:
    fa = importlib.import_module("flash_attn")
    print(f"   flash-attn   : {getattr(fa, '__version__', 'installed')}")
except Exception as e:
    print(f"   flash-attn   : NOT available ({type(e).__name__})")

import transformers
print(f"   transformers : {transformers.__version__}")
try:
    vl = importlib.import_module("vllm")
    print(f"   vllm         : {vl.__version__}  (inference backend: vllm, HF fallback)")
except Exception as e:
    print(f"   vllm         : NOT available ({type(e).__name__}) — inference uses HF generate")
EOF

# ── write portable activate helper ───────────────────────────────────────────
ACTIVATE_SCRIPT="$PWD/bhaskera-activate.sh"
CUDA_MAJOR_MINOR=$(echo "$CUDA_VER" | grep -oP '^\d+\.\d+' || echo "")
SPACK_SETUP="${BHASKERA_SPACK_SETUP:-${SPACK_ROOT:+$SPACK_ROOT/share/spack/setup-env.sh}}"

# Capture the spack hash that was loaded (if any) for reproducibility
SPACK_CUDA_HASH=""
if command -v spack &>/dev/null; then
    SPACK_CUDA_HASH=$(spack find --loaded --format "/{hash:7}" cuda 2>/dev/null \
        | head -1 || true)
fi

cat > "$ACTIVATE_SCRIPT" <<ACTIVATE
#!/usr/bin/env bash
# Auto-generated by bhaskera/setup.sh - do not edit manually (machine-specific, not tracked)
# Source this at the top of your SLURM job scripts

# Load CUDA via spack or module
if [[ -n "$SPACK_SETUP" && -f "$SPACK_SETUP" ]] && [[ -n "$SPACK_CUDA_HASH" ]]; then
    source "$SPACK_SETUP" 2>/dev/null || true
    spack load $SPACK_CUDA_HASH 2>/dev/null || true
elif command -v module &>/dev/null && [[ -n "$CUDA_MAJOR_MINOR" ]]; then
    module load cuda/${CUDA_MAJOR_MINOR} 2>/dev/null || true
fi

source "${VENV}/bin/activate"
ACTIVATE

chmod +x "$ACTIVATE_SCRIPT"

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)
echo ""
ok "Setup complete!"
echo ""
echo "  Activate:          source $VENV/bin/activate"
echo "  Run the tests:     pytest src/bhaskera/tests src/bhaskera/inference/tests -q"
if [[ "$NGPU" -gt 0 && "$CUDA_VER" != "cpu" ]]; then
echo "  Train (this box):  bhaskera-train --config <config.yaml> --num-workers $NGPU"
fi
echo "  Several machines:  ray start --head  (then ray start --address=<head>:6379 on the others),"
echo "                     then RAY_ADDRESS=<head>:6379 bhaskera-train --config ... --num-workers <total GPUs>"
echo "  SLURM job scripts: source $ACTIVATE_SCRIPT   then see scripts/submit.sh"
echo ""
