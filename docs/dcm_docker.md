# Testing the DCM model with Docker

This guide runs the OpenHeart pipeline with the published **DCM (dilated
cardiomyopathy)** segmentation model inside a GPU Docker container. It goes from
input cases to segmentations, fitted meshes and a metrics table.

The DCM model is registered as `dcm`. On first use, `--model dcm` downloads it from
[Hugging Face](https://huggingface.co/ImperialCollegeLondon/OpenHeart/tree/main/dcm),
the same way `--model hcm` works.

## Contents

- [Requirements](#requirements)
- [About the DCM model](#about-the-dcm-model)
- [1. Set up paths](#1-set-up-paths)
- [2. Prepare input cases](#2-prepare-input-cases)
- [3. Create the container](#3-create-the-container)
- [4. Install OpenHeart in the container](#4-install-openheart-in-the-container)
- [5. Run the DCM model](#5-run-the-dcm-model)
- [6. Check the results](#6-check-the-results)
- [Reusing the container](#reusing-the-container)
- [Troubleshooting](#troubleshooting)
- [Clean up](#clean-up)

## Requirements

- Linux host with an NVIDIA GPU and a driver that supports **CUDA 12.1** or newer (driver ≥ 530)
- Docker with GPU support: the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (`--gpus`), or the legacy `nvidia-docker` wrapper
- About 10 GB of free disk space (base image, Python packages, model weights)
- Internet access to Hugging Face for the first run

## About the DCM model

| | |
|---|---|
| Hub location | `ImperialCollegeLondon/OpenHeart` → `dcm/` |
| Files | `dataset.json`, `plans.json`, `fold_0/checkpoint_final.pth` (≈ 268 MB) |
| Folds | **fold 0 only**; folds 1–4 are not published |
| Training data | "Titin_DCM + Genscan", 698 short-axis cine volumes |
| Configuration | nnU-Net v2, `2d`, patch 256 × 320, spacing 1.25 mm, z-score normalisation |
| Labels | `1` = LV blood pool, `2` = LV myocardium, `3` = RV blood pool |
| Checkpoint SHA256 | `a20745f71485c7f13a14af36b89914af53af3beeca1bbbfbcf622f07b18e806c` |

> [!NOTE]
> The DCM model has only one fold, so always run it with `--folds 0`. This is also
> what OpenHeart would pick on its own, but passing it keeps runs explicit and
> reproducible.

## 1. Set up paths

Set these variables in your shell. Every command below uses them.

```bash
export OPENHEART_DIR=$HOME/openheart_dcm        # this repository (DCM branch)
export DATA_DIR=$HOME/openheart_data            # input cases, results, cache
export INPUT_DIR=$DATA_DIR/input_test           # one folder per case
export OUTPUT_DIR=$DATA_DIR/test_out            # results
export CACHE_DIR=$DATA_DIR/cache                # HOME + Hugging Face cache inside the container
export CONTAINER=openheart-dcm
export GPU=0                                    # which GPU to use

mkdir -p "$INPUT_DIR" "$OUTPUT_DIR" "$CACHE_DIR"
```

## 2. Prepare input cases

OpenHeart reads one folder per case in the `legacy` layout. Each folder needs separate
end-diastole (ED) and end-systole (ES) short-axis stacks:

```text
input_test/
├── SOURCE.txt                     # where the cases came from (recommended)
├── case_001/
│   ├── lvsa_SR_ED.nii.gz          # or lvsa_ED.nii.gz
│   └── lvsa_SR_ES.nii.gz          # or lvsa_ES.nii.gz
└── case_002/
    └── ...
```

> [!IMPORTANT]
> OpenHeart does **not** split a 4D cine (e.g. `LVSA.nii.gz`) into ED and ES frames.
> Extract the two frames first. The DCM model was trained on stacks resampled to
> 1.25 × 1.25 mm in-plane.

Copy your cases into `$INPUT_DIR`; don't use symlinks, because case IDs are worked
out from the real path. Write down where they came from:

```bash
cp -r /path/to/your/cases/* "$INPUT_DIR"/
echo "Copied $(date -I) from /path/to/your/cases" > "$INPUT_DIR/SOURCE.txt"
ls "$INPUT_DIR"
```

> [!CAUTION]
> Input cases and results are patient-derived data. Keep them out of version control.
> The repository's `.gitignore` and `tools/check_no_patient_data.py` block medical
> image, mesh and table files.

## 3. Create the container

The container uses the official PyTorch image (Python 3.11, CUDA 12.1):

- The repository is mounted **read-only** and used directly via `PYTHONPATH`, so code changes take effect without reinstalling.
- The data folder is mounted read-write.

**Docker with the NVIDIA Container Toolkit (recommended):**

```bash
docker run -d --name "$CONTAINER" --gpus "device=$GPU" \
  --shm-size=8g \
  -v "$OPENHEART_DIR":/openheart:ro \
  -v "$DATA_DIR":/data \
  -e PYTHONPATH=/openheart \
  -e PYTHONDONTWRITEBYTECODE=1 \
  pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime sleep infinity
```

<details>
<summary><b>Legacy <code>nvidia-docker</code> (Docker &lt; 19.03)</b></summary>

```bash
NV_GPU=$GPU nvidia-docker run -d --name "$CONTAINER" \
  --security-opt seccomp=unconfined \
  --shm-size=8g \
  -v "$OPENHEART_DIR":/openheart:ro \
  -v "$DATA_DIR":/data \
  -e PYTHONPATH=/openheart \
  -e PYTHONDONTWRITEBYTECODE=1 \
  pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime sleep infinity
```

`--security-opt seccomp=unconfined` is needed on old Docker releases; see
[Troubleshooting](#troubleshooting).

</details>

Check that the GPU is visible:

```bash
docker exec "$CONTAINER" python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output: `2.5.1 True <your GPU name>`

> [!TIP]
> If your user isn't in the `docker` group, prefix the `docker` and `nvidia-docker`
> commands with `sudo`.

## 4. Install OpenHeart in the container

Install the system libraries VTK needs, then OpenHeart's dependencies. The install
uses a temporary copy of the package, so nothing is written to the read-only mount.

```bash
docker exec "$CONTAINER" bash -c '
  apt-get update &&
  apt-get install -y --no-install-recommends libgl1 libxrender1 libx11-6 libxext6 &&
  mkdir -p /tmp/oh &&
  cp -r /openheart/pyproject.toml /openheart/README.md /openheart/openheart /tmp/oh/ &&
  pip install "/tmp/oh[seg,mesh,hub]" &&
  rm -rf /tmp/oh'
```

Check that the container runs this repository's code and knows the `dcm` model:

```bash
docker exec -u "$(id -u):$(id -g)" -e HOME=/data/cache "$CONTAINER" python -c \
  "import openheart; from openheart.models import MODELS; print(openheart.__file__); print(list(MODELS))"
```

Expected output:

```text
/openheart/openheart/__init__.py
['hcm', 'dcm']
```

## 5. Run the DCM model

Run the pipeline as your own user, so the output files belong to you. The first run
downloads the DCM weights (≈ 268 MB) into the cache; later runs reuse them.

```bash
docker exec -u "$(id -u):$(id -g)" \
  -e HOME=/data/cache -e HF_HOME=/data/cache/hf \
  "$CONTAINER" \
  openheart run /data/input_test -o /data/test_out \
    --model dcm --folds 0 --realign \
  2>&1 | tee "$OUTPUT_DIR/run.log"
```

The run ends with a summary like:

```text
INFO CohortResult(4 cases, 4 ok, 0 failed)
INFO metrics table: /data/test_out/metrics.csv
```

| Option | Meaning |
|---|---|
| `--model dcm` | published DCM model, downloaded from Hugging Face on first use |
| `--folds 0` | use fold 0, the only published fold |
| `--realign` | correct slice misalignment from breath-holds before mesh fitting |
| `--no-resume` | add this to recompute cases already in the output folder |

## 6. Check the results

```bash
cat "$OUTPUT_DIR/metrics.csv"
ls "$OUTPUT_DIR"/*
```

```text
test_out/
├── metrics.csv            # one row per case: volumes, EF, LV mass, wall thickness
├── run.log
└── case_001/
    ├── image_ED.nii.gz  image_ES.nii.gz
    ├── seg_ED.nii.gz    seg_ES.nii.gz       # DCM model segmentation
    ├── meshes/                              # LVendo, LVepi, LVmyo, RV × ED, ES (.vtk)
    └── case.json                            # steps run and their parameters
```

Optionally, check that the downloaded weights match the published checksum:

```bash
sha256sum $(find "$CACHE_DIR/hf" -path '*dcm/fold_0/checkpoint_final.pth' -print -quit)
# a20745f71485c7f13a14af36b89914af53af3beeca1bbbfbcf622f07b18e806c
```

## Reusing the container

```bash
docker start "$CONTAINER"                     # after a reboot or docker stop
docker exec -it -u "$(id -u):$(id -g)" \
  -e HOME=/data/cache -e HF_HOME=/data/cache/hf \
  "$CONTAINER" bash                           # interactive shell
docker stop "$CONTAINER"                      # free the GPU when you're done
```

The HCM model works the same way, from the same container:

```bash
docker exec -u "$(id -u):$(id -g)" -e HOME=/data/cache -e HF_HOME=/data/cache/hf "$CONTAINER" \
  openheart run /data/input_test -o /data/test_out_hcm --model hcm --folds 0 --realign
```

## Troubleshooting

<details>
<summary><code>pthread_create failed ... Operation not permitted</code> and <code>CPU dispatcher tracer already initlized</code></summary>

Docker releases before 20.10 have a seccomp profile that rejects the `clone3`
system call. Newer glibc (Ubuntu 22.04, which this image uses) calls `clone3` to
create threads and doesn't fall back, so OpenBLAS can't start its threads and numpy
fails to import. Recreate the container with `--security-opt seccomp=unconfined`, or
upgrade Docker.

</details>

<details>
<summary><code>torch.cuda.is_available()</code> returns <code>False</code></summary>

- Check that the host driver supports CUDA 12.1: run `nvidia-smi` and look at the "CUDA Version" line.
- With the legacy `nvidia-docker`, check that the image has the label `com.nvidia.volumes.needed=nvidia_driver`. You can see it with `docker inspect -f '{{json .Config.Labels}}' <image>`.

</details>

<details>
<summary><code>ImportError: libGL.so.1</code> (or another <code>lib*.so</code>) when importing <code>vtk</code></summary>

The system libraries from step 4 are missing. Run the `apt-get install` line again.

</details>

<details>
<summary>Cases are skipped and not recomputed</summary>

OpenHeart resumes from the checkpoints in the output folder. Add `--no-resume`, or
use a new `-o` folder.

</details>

## Clean up

```bash
docker rm -f "$CONTAINER"      # remove the container (installed packages go with it)
rm -rf "$CACHE_DIR"            # remove downloaded weights and caches
```

Input cases and results in `$DATA_DIR` are kept until you delete them.
