#!/usr/bin/env bash
# Start with ./run.sh smoke on Linux. All generated files stay under build/, data/ and runs/.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
mode=${1:-help}
case "$mode" in
    prepare|smoke|drive|record|render) ;;
    *)
        cat <<'HELP'
Usage: ./run.sh prepare | smoke | drive | record | render RUN_DIR

  prepare   Download and verify LROC NOBILE04 (686 MiB), then crop Mons Mouton.
  smoke     Build and drive through the crater for 26 simulated seconds.
  drive     Drive the 160 s loop, save telemetry and check the reloaded tracks.
  record    Drive the same loop and save all particle positions (16.6 GB).
  render    Render a recorded run with Blender Cycles and encode a telemetry MP4.

Linux prerequisites: Git, Python 3.10+ with venv, CMake 3.22+, Ninja, Eigen3,
a CUDA-compatible C++ compiler, NVIDIA driver and CUDA toolkit. Rendering
also needs Blender 4.3, FFmpeg with libx264, and the DejaVu Sans fonts.

The default build fetches a pinned public Chrono revision. Set Chrono_DIR
to a compatible build or installation to reuse it. DEM may name a cached
NAC_DTM_NOBILE04.TIF. JOBS controls compilation. Set BLENDER to override
the Blender executable or CPU=1 to render without OptiX.
HELP
        [[ "$mode" == help || "$mode" == --help || "$mode" == -h ]] && exit 0
        exit 2
        ;;
esac

# Use a project environment unless a prepared interpreter is supplied.
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON="$root/.venv/bin/python"
    if [[ ! -x "$PYTHON" ]]; then
        python3 -m venv "$root/.venv"
    fi
    if [[ ! -f "$root/.venv/requirements.txt" ]] || ! cmp -s "$root/requirements.txt" "$root/.venv/requirements.txt"; then
        "$PYTHON" -m pip install -r "$root/requirements.txt"
        cp "$root/requirements.txt" "$root/.venv/requirements.txt"
    fi
fi
PYTHON=$("$PYTHON" -c 'import sys; print(sys.executable)')

if [[ "$mode" == render ]]; then
    cd "${2:?Pass the directory printed by ./run.sh record}"
    "$PYTHON" "$root/scripts/check_run.py" drive record
    if [[ -z "${VIPER_DATA:-}" ]]; then
        VIPER_DATA=$(cat "$root/build/demo/viper-data.txt")
    fi
    export VIPER_DATA
    "${BLENDER:-blender}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/scene.py"
    "$PYTHON" "$root/scripts/cut.py"
    exit
fi

"$PYTHON" "$root/scripts/terrain.py" --dem "${DEM:-$root/data/NAC_DTM_NOBILE04.TIF}" --output "$root/data"
[[ "$mode" != prepare ]] || exit 0
arch=${CUDA_ARCH:-$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | tr -d '. ')}
jobs=${JOBS:-6}
if [[ -z "${Chrono_DIR:-}" ]]; then
    revision=1ab9d9e3e8b19519926c8f3b6aeba16e0843d7a2
    src="$root/build/chrono-$revision"
    if [[ ! -d "$src/.git" ]]; then
        git init -q "$src"
        git -C "$src" remote add origin https://github.com/Huzaifg/chrono.git
        git -C "$src" sparse-checkout init --cone
        git -C "$src" sparse-checkout set cmake src data/robot/viper
    fi
    if ! git -C "$src" rev-parse --verify --quiet HEAD >/dev/null; then
        git -C "$src" fetch --depth 1 --filter=blob:none --no-tags origin "$revision"
        git -C "$src" checkout --detach "$revision"
    fi
    [[ $(git -C "$src" rev-parse HEAD) == "$revision" ]] || { echo "Unexpected Chrono checkout" >&2; exit 1; }
    cmake -S "$src" -B "$root/build/core" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCHRONO_GPU_VENDOR=NVIDIA -DCHRONO_GPU_BACKEND=CUDA -DCHRONO_CUDA_ARCHITECTURES="$arch" \
        -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_SPH=ON -DCH_ENABLE_MODULE_FSI_TDPF=OFF \
        -DCH_ENABLE_MODULE_ROBOT_MODELS=ON -DCH_ENABLE_MODULE_FEA=ON -DCH_USE_SPH_DOUBLE=OFF \
        -DCH_USE_SIMD=OFF -DCH_ENABLE_OPENMP=ON -DCH_USE_EIGEN_OPENMP=ON -DBUILD_TESTING=OFF -DBUILD_DEMOS=OFF
    cmake --build "$root/build/core" --target Chrono_fsisph ChronoModels_robot -j "$jobs"
    Chrono_DIR="$root/build/core/cmake"
fi

cmake -S "$root" -B "$root/build/demo" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DChrono_DIR="$Chrono_DIR" -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build "$root/build/demo" -j "$jobs"

mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/$mode.XXXXXXXX")
echo "Output directory $run"
cp "$root"/data/{route.dem,craters.txt,landscape.npy,site.json} "$run/"
mkdir "$run/drive"
cd "$run/drive"
args=()
case "$mode" in
    smoke) args=(--smoke) ;;
    record) args=(--record) ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} OMP_DYNAMIC=FALSE
"$root/build/demo/demo_VIPER_Moon" ../route.dem ../craters.txt "${args[@]}" | tee ../drive.log
"$PYTHON" "$root/scripts/check_run.py" . "$mode"
if [[ "$mode" == record ]]; then
    printf 'Render with ./run.sh render %q\n' "$run"
fi
