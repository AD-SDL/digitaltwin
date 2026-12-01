# 1) Install IsaacLab `release-3.0.0-beta2` (with Isaac Teleop)

> Note: upstream uses branch `release/3.0.0-beta2`.  
> For reproducibility, use tag `v3.0.0-beta2.patch1`.

> Note: Isaac Teleop is introduced in the version `3.0.0`.
> We fix the branch to the beta release for now.

> **Hard constraint for the cabinet task (`rpl_cabinet`):** its visuomotor cfg needs
> `set_isaac_rtx_global_settings` (added after beta2), `mdp.image` (removed in
> `v3.0.0`), and tensor `env_ids` in reset events (changed to slices in #8030).
> No tag provides all three. Use `release/3.0.0` at commit `8b67eb208`
> (Isaac Sim `6.1.0.0`, torch `2.12.0`); see
> [Cabinet task version](#cabinet-task-version) below.

## Prerequisites

- Ubuntu 22.04+ with recent NVIDIA driver
- Isaac Sim 6.0.0 or 6.0.1 (binary install)
- `git`, `python3`, `pip`, `cmake`, `build-essential`

## Clone IsaacLab and checkout release

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout v3.0.0-beta2.patch1
```

## Install IsaacLab using UV

> Note: Detailed instructions can be found in [here](https://isaac-sim.github.io/IsaacLab/release/3.0.0-beta2/source/setup/installation/pip_installation.html).

```bash
# Set up Python VENV
uv venv --python 3.12 --seed env_isaaclab
uv pip install --upgrade pip

# Install dependencies
sudo apt install -y cmake build-essential python3.12-dev libgl1-mesa-dev libx11-dev libxcursor-dev libxi-dev libxinerama-dev libxrandr-dev
uv pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
uv pip install -U torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

# Installs core + submodules (including teleop by default)
./isaaclab.sh --install
```

## E. Verify install

```bash
cd "${ISAACLAB_ROOT}"
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --viz kit
```

Expected result: Isaac Sim launches with a black viewport.

## Cabinet task version

Same steps, different commit and Isaac Sim version:

```bash
cd <isaaclab_root>
git checkout 8b67eb208   # release/3.0.0, last commit before #8030
uv venv --python 3.12 --seed .venv
export VIRTUAL_ENV=$PWD/.venv
uv pip install "cmake<4"   # on PATH => isaaclab.sh skips its `sudo apt-get` step; cmake 4 breaks egl-probe
uv pip install "isaacsim[all,extscache]==6.1.0.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
./isaaclab.sh --install    # installs the pinned torch 2.12.0
uv pip install "imageio[pyav]"   # rollout videos in evaluation/scripts/eval_rollouts.py
```

On an NFS checkout, `uv` can fail with `failed to remove directory ...: Device or
resource busy`. Delete the named directory and rerun. Keep `UV_CACHE_DIR` on local
disk (or tmpfs) and set `UV_LINK_MODE=copy`.

If headless camera rendering fails with `[omni.rtx] No device could be created`,
check that `libEGL.so.1` exists (`sudo apt install libegl1`). NVIDIA's Vulkan
driver needs it to initialize.
