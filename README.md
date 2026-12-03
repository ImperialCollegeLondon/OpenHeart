# OpenHeart (DCM) — Cardiac MRI Analysis SDK

> **Branch `Openheart_DCM_branch`.** This branch adds the published **dilated
> cardiomyopathy (DCM)** segmentation model to OpenHeart. `--model dcm` (or
> `oh.Segment("dcm")`) downloads it from Hugging Face on first use, the same way the HCM
> model works. Everything else (pipeline, post-processing, mesh fitting, metrics) is the
> same as on `main`. For step-by-step Docker commands, see
> [docs/dcm_docker.md](docs/dcm_docker.md).

An installable SDK for short-axis cardiac MRI: nnU-Net segmentation → post-processing
(slice realignment, apex completion) → template mesh fitting with point correspondence
→ cardiac metrics (volumes, ejection fraction, LV mass, myocardial wall thickness), for
one case or a whole cohort.

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="OpenHeart pipeline: cine MRI → segmentation → template mesh fitting → measurement" width="100%">
</p>

## Install

```bash
git clone -b Openheart_DCM_branch https://github.com/ImperialCollegeLondon/OpenHeart && cd OpenHeart
pip install -e ".[seg,mesh,hub]"     # segmentation (with the published models) + mesh fitting
```

To run everything in a GPU Docker container instead, see [docs/dcm_docker.md](docs/dcm_docker.md).

The core (data model, pipeline runner, post-processing, volumes) needs only numpy,
scipy, nibabel and pandas. Heavy stacks are extras, imported only when their step runs:

| Extra | Adds | For |
|---|---|---|
| `seg` | torch, nnunetv2 | `Segment` |
| `mesh` | torch, scikit-image, vtk | `FitMesh`, 3D wall thickness, mesh files |
| `contour` | opencv | `Measure(contour_thickness=True)` |
| `luigi` | luigi | `scheduler="luigi"` |
| `gpu` | pytorch3d | faster mesh fitting ([build notes](docs/mesh.md#pytorch3d-recommended-for-fastsmooth-fitting)) |
| `plot`, `viz`, `hub`, `dev` | matplotlib, pyvista, huggingface_hub, pytest | examples, viewing, model download, tests |

## Quick start

```bash
openheart run cases/ -o out/ --model dcm --folds 0 --realign
```

`--model dcm` is the published DCM segmentation model, downloaded from
[Hugging Face](https://huggingface.co/ImperialCollegeLondon/OpenHeart/tree/main/dcm) on
first use. It has **one fold (fold 0)**, so we always pass `--folds 0`.

`cases/` holds one folder per subject with `lvsa_ED.nii.gz` / `lvsa_ES.nii.gz` (or
`lvsa_SR_ED.nii.gz` / `lvsa_SR_ES.nii.gz`). OpenHeart doesn't split a 4D cine into
ED/ES frames, so extract them first. `out/` gets one folder per case plus
`metrics.csv`, one row per case. Run the same command again after an interruption and
it continues where it stopped.

## The DCM model

| | |
|---|---|
| Hub location | `ImperialCollegeLondon/OpenHeart` → `dcm/` |
| Files | `dataset.json`, `plans.json`, `fold_0/checkpoint_final.pth` (≈ 268 MB) |
| Folds | **fold 0 only** |
| Training data | "Titin_DCM + Genscan", 698 short-axis cine volumes (ED and ES) |
| Configuration | nnU-Net v2, `2d`, patch 256 × 320, spacing 1.25 mm, z-score normalisation |
| Labels | 1 = LV blood pool, 2 = LV myocardium, 3 = RV blood pool |
| Checkpoint SHA256 | `a20745f71485c7f13a14af36b89914af53af3beeca1bbbfbcf622f07b18e806c` |

```python
oh.Segment("dcm", folds=[0])   # DCM model (its only fold)
oh.Segment("hcm", folds=[0])   # the HCM model is still available
```

`Segment` also loads any trained nnU-Net v2 results folder, the one `nnUNetv2_train`
writes (`plans.json`, `dataset.json`, `fold_<k>/checkpoint_final.pth`):

```bash
openheart run cases/ -o out/ --model /path/to/nnUNetTrainer__nnUNetPlans__2d \
    --folds 0 --checkpoint checkpoint_best.pth
```

The model must predict 1 = LV, 2 = myocardium, 3 = RV; its output isn't relabelled.

## Python API

```python
import openheart as oh

pipe = oh.Pipeline([
    oh.Segment("dcm", folds=[0]),
    oh.Realign(),
    oh.FillApex(),
    oh.FitMesh(),
    oh.Measure(),
])

# one case, all in memory
case = pipe(oh.Case.load("cases/case_001", layout="legacy"))
case.segs["ED"]                  # Image: array + affine, labels 1=LV 2=myo 3=RV
case.meshes["ED"]["LVmyo"]       # Mesh with the template's topology
case.features["ED"]["LVmyo"]     # {"WallThickness": per-vertex mm}
case.metrics["lv_ef_pct"]

# a cohort, checkpointed and resumable
cohort = oh.Cohort.load("cases/", layout="legacy")
results = pipe.run(cohort, "out/", jobs=4)
df = results.to_dataframe()      # case_id, status, error, lv_edv_ml, lv_ef_pct, ...
results.failed                   # cases that raised, with their error
```

Every step takes a `Case` and returns it with more filled in, so steps can be dropped,
reordered or replaced. A custom step subclasses `oh.Step` and implements `process(case)`.

| Step | Adds | Notes |
|---|---|---|
| `Segment(model, folds)` | `segs` | `"dcm"`, `"hcm"` or any trained nnU-Net model, run in process: the model is loaded once, with no `nnUNet_*` variables or temp folders |
| `Realign(degree=1)` | updates `images`, `segs` | shifts slices onto a fitted centreline to correct breath-hold misregistration |
| `FillApex(max_slices=2)` | updates `images`, `segs` | closes an open LV apex with tapered myocardium caps |
| `FitMesh(template=None)` | `meshes` | fits the 4DSegment3.0 template or your own; see [docs/mesh.md](docs/mesh.md) |
| `Measure(contour_thickness=False)` | `metrics`, `features` | volumes, SV, EF, LV mass; 3D wall thickness on the mesh; optional 2D thickness with AHA segments |

### Metrics

One flat row per case, lower snake case with the unit last: `lv_edv_ml`, `lv_esv_ml`,
`lv_sv_ml`, `lv_ef_pct`, `lv_mass_g`, `rv_edv_ml` … `rv_ef_pct`, `myo_ed_ml`,
`wt_{mean,median,max,p95}_{ed,es}_mm` (3D, from the mesh) and, with
`contour_thickness`, `wt2d_*` including `wt2d_aha01_ed_mm` … per AHA segment.

### Layouts

| Layout | Files | Labels |
|---|---|---|
| `openheart` (default output) | `image_ED.nii.gz`, `seg_ED.nii.gz`, `meshes/LVmyo_ED.vtk`, `case.json` | 1 LV, 2 myo, 3 RV |
| `legacy` (default input) | `lvsa_ED.nii.gz` or `lvsa_SR_ED.nii.gz`, `seg_lvsa_SR_ED.nii.gz`, `vtks/F_LVmyo_ED.vtk`, `vtks/W_LVmyo_ED.vtk` | 1 LV, 2 myo, 3 RV |

Any layout takes `labels=` to override its convention (`"lv=3,myo=2,rv=1"`). To read
any other dataset, describe its files; `{id}` is the case folder's name and `{phase}`
is `ED` or `ES`:

```bash
openheart run data/ -o out/ --model dcm --folds 0 \
    --image '{id}_SA_{phase}.nii.gz' --seg '{id}_SA_{phase}_gt.nii.gz'
```

### Resuming

With an output folder, each case is saved after every step, and its `case.json`
records which steps (and which parameters) produced it. A re-run skips finished cases
and continues interrupted ones. Changing a step's parameters (e.g. the model from
`hcm` to `dcm`, the folds or the checkpoint) recomputes that step and every later
one. One failing case is recorded in `metrics.csv` and doesn't stop the run.

## Other tools

```bash
openheart fit --ed seg_ED.nii.gz --es seg_ES.nii.gz --out out/ --features   # mesh fitting only
openheart export qc qc_out/ -o review.json                                   # QC app review list
openheart export nnunet reviewed/ -o $nnUNet_raw --dataset-id 3 --name MyDataset
```

Training a model: [docs/training.md](docs/training.md). Mesh fitting details:
[docs/mesh.md](docs/mesh.md). Running in Docker: [docs/dcm_docker.md](docs/dcm_docker.md).

## Development

```bash
pip install -e ".[seg,mesh,contour,luigi,dev]"
git config core.hooksPath .githooks   # patient-data pre-commit check
pytest
```

## Credits

<a href="https://oreganlab.org"><img src="docs/assets/ccig_logo.png" alt="Computational Cardiac Imaging Group, MRC Laboratory of Medical Sciences" width="240" align="right"></a>

Developed by the [Computational Cardiac Imaging Group](https://oreganlab.org) at the
MRC Laboratory of Medical Sciences and Imperial College London. Mesh fitting is a
port of [4DSegment3.0](https://github.com/ImperialCollegeLondon/4DSegment3.0) (see
[docs/mesh.md](docs/mesh.md#credit--license)); 2D wall thickness is adapted from
Wenjia Bai's [ukbb_cardiac](https://github.com/baiwenjia/ukbb_cardiac) (Apache 2.0).
Segmentation uses [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). Please cite it.
Released under the MIT License.
