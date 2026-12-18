<div align="center">

# Rethinking Hand Optimization for Sign Language Mesh Recovery

**Devika Bej**<sup>1</sup> · **Chetan Mahipal**<sup>1</sup> · **Vinay P. Namboodiri**<sup>2</sup> · **C. V. Jawahar**<sup>1</sup>

<sup>1</sup>International Institute of Information Technology, Hyderabad, India &nbsp;&nbsp; <sup>2</sup>University of Bath, United Kingdom

**ICVGIP 2026** · Indian Conference on Computer Vision, Graphics and Image Processing · December 21–24, 2026 · Kolkata, India

[![Conference](https://img.shields.io/badge/ICVGIP-2026-1f6feb)](#citation)
[![Paper](https://img.shields.io/badge/Paper-ACM%20DL%20(coming%20soon)-lightgrey)](#citation)
[![Supplementary](https://img.shields.io/badge/Supplementary-coming%20soon-lightgrey)](#citation)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/Code%20License-CC%20BY--NC%204.0-green)](LICENSE)

</div>

---

This is the official code release for the ICVGIP 2026 paper *"Rethinking Hand Optimization for Sign Language Mesh Recovery"*. **HandSMPLifyX** is a training-free optimization routine for SMPL-X hand poses. It runs on top of [CameraHMR](https://github.com/pixelite1201/CameraHMR) and uses MediaPipe hand landmarks to recover the finger articulation that sign language needs.

## News

- **[Dec 2026]** Code released.
- **[2026]** Paper accepted at **ICVGIP 2026**, Kolkata, India.

## Table of Contents

- [Abstract](#abstract)
- [Method Overview](#method-overview)
- [MediaPipe ↔ SMPL-X Mapping](#mediapipe--smpl-x-mapping)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Models and Data](#models-and-data)
- [Usage](#usage)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License and Copyright](#license-and-copyright)
- [Contact](#contact)

## Abstract

Accurate 3D Human Mesh Recovery (HMR) for automated sign language (SL) analysis requires precise modeling of highly articulated hand poses. Existing HMR pipelines are not built to meet this requirement. We present a systematic analysis of the hand-pose failure modes of CameraHMR when applied to SL, and evaluate a series of targeted interventions rather than a new architecture.

1. DenseKP, the surface keypoint detector underlying CameraHMR's optimization, omits landmarks on the thumb and pinky by construction. We address this by substituting skeleton-aware MediaPipe hand landmarks, and contribute a documented, reusable mapping between MediaPipe's 21 landmarks and the SMPL-X joint/vertex topology.
2. We show that 2D reprojection loss alone produces anatomically implausible hand poses. To correct this, we introduce anatomy-aware constraints: a bone direction loss, a pose prior and a wrist-anchor prior.
3. We find that directly optimizing SMPL-X hand parameters requires priors strong enough to suppress genuine articulation. Optimizing in PCA space achieves comparable plausibility with substantially weaker priors.

Evaluated on the NGT200 dataset (396 clips, 3 signers), PCA-space optimization raises the percentage of correct keypoints (PCK) at a 20-pixel threshold from 35.62% under the CameraHMR baseline to 76.23%. It does so despite not always minimizing 2D reprojection error relative to other stages. In the absence of 3D ground truth, we analyze this divergence between metric agreement and anatomical plausibility.

## Method Overview

```mermaid
flowchart LR
    V[RGB sign video] --> F[Frames @ 30 FPS]
    F --> MP[MediaPipe Hands<br/>21 landmarks / hand]
    F --> CH[CameraHMR<br/>initial SMPL-X estimate]
    MP --> MAP[MP ↔ SMPL-X<br/>mapping]
    CH --> PCA[Hand pose in PCA space<br/>z ∈ R^15]
    PCA --> FWD[SMPL-X forward] --> PROJ[Perspective projection]
    PROJ --> L["L_hand = λ2D·L2D + λbone·Lbone<br/>+ λpose·Lpose + λwrist·Lwrist"]
    MAP --> L
    L -. gradients .-> PCA
    L --> OUT[Refined SMPL-X mesh]
```

The objective combines four terms:

| Term | Description | Weight |
|---|---|---|
| `L_2D` | Huber loss between reprojected SMPL-X hand landmarks and MediaPipe landmarks | λ<sub>2D</sub> = 1 |
| `L_bone` | Cosine distance between corresponding bone directions (SMPL-X vs. MediaPipe) | λ<sub>bone</sub> annealed 150 → 5 |
| `L_pose` | Deviation from the initial pose. In SMPL-X parameter space it also has hinge (anti-hyperextension) and twist/yaw penalties; these are dropped in PCA space | λ<sub>pose</sub> = 1 |
| `L_wrist` | MSE anchor that limits wrist drift from its initial position | λ<sub>wrist</sub> = 50 |

The paper compares four optimization variants: reprojection only, anatomical priors in SMPL-X parameter space, two-stage (SMPL-X parameters, then PCA refinement), and **PCA space only, our best**. PCA-space optimization uses 15 components by default; the paper ablates 5, 15 and 45 components.

## MediaPipe ↔ SMPL-X Mapping

To our knowledge, no public resource mapped MediaPipe's 21 hand landmarks to the SMPL-X topology. Here is the mapping, released for reuse. Indices are **0-indexed** and can be used in code directly. Wrist and finger joints are SMPL-X **joints**. Fingertips are not SMPL-X joints, so they are read from mesh **vertices**.

| MP idx | Landmark | SMPL-X (left hand) | SMPL-X (right hand) | Type |
|---:|---|---:|---:|---|
| 0 | Wrist | 20 | 21 | Joint |
| 1 | Thumb CMC | 37 | 52 | Joint |
| 2 | Thumb MCP | 38 | 53 | Joint |
| 3 | Thumb IP | 39 | 54 | Joint |
| 4 | Thumb TIP | 5361 | 8079 | Vertex |
| 5 | Index MCP | 25 | 40 | Joint |
| 6 | Index PIP | 26 | 41 | Joint |
| 7 | Index DIP | 27 | 42 | Joint |
| 8 | Index TIP | 4933 | 7669 | Vertex |
| 9 | Middle MCP | 28 | 43 | Joint |
| 10 | Middle PIP | 29 | 44 | Joint |
| 11 | Middle DIP | 30 | 45 | Joint |
| 12 | Middle TIP | 5058 | 7794 | Vertex |
| 13 | Ring MCP | 34 | 49 | Joint |
| 14 | Ring PIP | 35 | 50 | Joint |
| 15 | Ring DIP | 36 | 51 | Joint |
| 16 | Ring TIP | 5169 | 7905 | Vertex |
| 17 | Pinky MCP | 31 | 46 | Joint |
| 18 | Pinky PIP | 32 | 47 | Joint |
| 19 | Pinky DIP | 33 | 48 | Joint |
| 20 | Pinky TIP | 5286 | 8022 | Vertex |

> **Finger ordering differs between the two topologies.** MediaPipe goes thumb → pinky. SMPL-X goes index, middle, pinky, ring, thumb. The optimization scripts reorder the MediaPipe landmarks before fitting (`reorder_indices` in `CamSMPLifyX/optimize_*.py`).

## Results

**PCK (%) on NGT200**, measured against MediaPipe landmarks (Table 1 of the paper):

| Method | @10 px | @20 px | @30 px |
|---|---:|---:|---:|
| CameraHMR (baseline) | 9.73 | 35.62 | 58.47 |
| Anatomical priors | 8.49 | 32.27 | 55.93 |
| Two stage | 17.44 | 52.21 | 74.80 |
| **PCA space (ours)** | **38.69** | **76.23** | **90.10** |

**Independent 3D validation**: PA-MPJPE (mm) / MPJAE (deg) against manually corrected SMPL-X ground truth on a held-out ISLRTC subset of 17 signs and 259 key frames (Table 2 of the paper):

| Signs | Hand | Baseline | Two-Stage | **PCA** |
|---|---|---:|---:|---:|
| Both-hand (127 fr.) | Right | 26.02 / 45.16 | 22.75 / 36.58 | **20.27 / 35.55** |
| Both-hand (127 fr.) | Left | 27.84 / 44.63 | 24.81 / 37.54 | **21.68 / 34.80** |
| Single-hand (132 fr.) | Right | 23.90 / 38.40 | 21.89 / 32.75 | **20.45 / 31.64** |

**Blind user study**: mean scores on a 4-point Likert scale from 18 participants (Table 5 of the paper):

| Method | Accuracy | Realism | Smoothness |
|---|---:|---:|---:|
| CameraHMR | 2.59 | 2.80 | 2.72 |
| Anatomical priors | 1.64 | 1.73 | 1.68 |
| Two stage | 2.22 | 2.36 | 2.32 |
| **PCA** | **3.16** | **3.04** | **3.01** |

The routine also generalizes beyond CameraHMR. On a 44-clip NGT200 subset, PCK@20px rises from 34.68 to 76.07 for HaMeR and from 21.47 to 65.70 for OSX (Supplementary, Section 5).

## Repository Structure

```
HandSMPLifyX/
├── demo.py                     # CameraHMR inference (initial SMPL / SMPL-X estimate)
├── mesh_estimator.py           # CameraHMR + Detectron2 wrapper used by demo.py
├── demo_keypoints_mp.py        # MediaPipe hand-landmark extraction (adds keys to the .npz)
├── metric_test1.py             # 2D reprojection MSE against MediaPipe landmarks
├── dataset_vis_smplx_green.py  # Render SMPL-X results on a green background
├── core/                       # CameraHMR model code (backbones, heads, camera model, configs)
└── CamSMPLifyX/
    ├── optimize_pca.py         # ▶ PCA-space optimization (main method)
    ├── optimize_int.py         # ▶ Two-stage optimization (SMPL-X params → PCA refinement)
    ├── optimize_opt.py         # ▶ Anatomical priors in SMPL-X parameter space
    ├── hand_smplifyx_pca.py    # HandOptimizer: PCA space
    ├── hand_smplifyx_int.py    # HandOptimizer: two stage
    ├── hand_smplifyx_opt.py    # HandOptimizer: SMPL-X parameter space
    ├── hand_vertex_testing.py  # Coordinate-alignment diagnostics
    ├── cam_smplifyx.py         # CamSMPLify (SMPL-X) from CameraHMR
    ├── constants.py            # Model / data paths
    └── utils/                  # SMPL-X wrapper, image utilities, renderer
```

## Installation

The code was developed with **Python 3.10** and PyTorch 2.0 on a CUDA GPU. `HandOptimizer` defaults to `cuda`, so a GPU is required.

```bash
git clone https://github.com/devika-bej/HandSMPLifyX.git
cd HandSMPLifyX
conda create -n handsmplifyx python=3.10 -y
conda activate handsmplifyx
pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cu118
```

CameraHMR dependencies (same versions as upstream):

```bash
pip install git+https://github.com/facebookresearch/detectron2.git pytorch-lightning==2.0.2 smplx==0.1.28 pyrender==0.1.45 opencv-python==4.10.0.84 yacs==0.1.8 scikit-image==0.21.0 einops==0.8.0 timm==1.0.12 pandas==2.1.1 loguru==0.7.3 numpy==1.23.5 pyrootutils==1.0.4 rich==14.0.0 hydra-colorlog==1.2.0 albumentations==1.3.1 chumpy flatten_dict jpeg4py joblib
```

Additional dependencies for this project:

```bash
pip install mediapipe scipy tqdm trimesh
```

> `demo_keypoints_mp.py` uses both the MediaPipe Tasks API (`HandLandmarker`) and the legacy `mp.solutions` drawing utilities. Use a `mediapipe` 0.10.x release that still ships both.

## Models and Data

All scripts resolve paths relative to the **repository root**, under `data/`. Several of these assets need a registration and are distributed **under their own licenses**, so they are not part of this repository. Download them yourself and accept their terms (see [Third-party components](#third-party-components)).

| Asset | Expected path | Source |
|---|---|---|
| SMPL-X model (locked head) | `data/models/smplx_neutral_head/models_lockedhead/smplx/` | [SMPL-X](https://smpl-x.is.tue.mpg.de/) (`smplx_lockedhead_20230207.zip`) |
| CameraHMR SMPL-X checkpoint | `data/pretrained-models/bedlam_v1_v2_stripped.ckpt` | [CameraHMR](https://camerahmr.is.tue.mpg.de/) / BEDLAM2 (`bedlam_v1_v2.ckpt`, see note below) |
| CameraHMR camera (FoV) model | `data/pretrained-models/cam_model_cleaned.ckpt` | [CameraHMR](https://camerahmr.is.tue.mpg.de/) |
| Detectron2 ViTDet person detector | `data/pretrained-models/model_final_f05665.pkl` | [CameraHMR](https://camerahmr.is.tue.mpg.de/) |
| SMPL mean parameters | `data/smpl_mean_params.npz` | [CameraHMR](https://camerahmr.is.tue.mpg.de/) |
| MediaPipe hand landmarker | `data/hand_landmarker.task` | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) |

CameraHMR's [`scripts/fetch_demo_data_bedlam2.sh`](https://github.com/pixelite1201/CameraHMR/blob/main/scripts/fetch_demo_data_bedlam2.sh) downloads the SMPL-X and CameraHMR files into this layout. It saves the SMPL-X checkpoint as `bedlam_v1_v2.ckpt`. Either rename that file or change `CHECKPOINT_PATH_SMPLX` in `core/constants.py`. To get the MediaPipe hand landmarker:

```bash
wget -O data/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

**Datasets.** The paper evaluates on [NGT200](https://arxiv.org/abs/2409.15284) and uses clips from [How2Sign](https://how2sign.github.io/) for the user study. We do not redistribute either dataset. Request them from their original authors and follow their terms of use.

## Usage

Run every command from the repository root. The examples below process a single clip whose frames are in `frames/`.

### 1. Extract frames (30 FPS)

```bash
mkdir -p frames && ffmpeg -i path/to/clip.mp4 -vf fps=30 frames/frame_%06d.jpg
```

### 2. Initial SMPL-X estimate with CameraHMR

```bash
python demo.py --image_folder frames --output_folder out/camerahmr --model_type smplx
```

This writes `out/camerahmr/mesh_estimation_output.npz`, with the keys `imgname`, `global_orient`, `body_pose`, `left_hand_pose`, `right_hand_pose`, `shape`, `cam_t`, `cam_int`, `center` and `scale`.

### 3. MediaPipe hand landmarks

```bash
python demo_keypoints_mp.py --img_folder frames --out_folder out/mediapipe_vis --npz_file out/camerahmr/mesh_estimation_output.npz
```

This adds `mediapipe_kp_left` and `mediapipe_kp_right` (21 × 3 each, in the 768 × 768 crop space) to the **same** `.npz` file. Frames where a hand is not detected are interpolated from their neighbours. The script assumes one signer per frame.

### 4. Hand optimization

Pick the variant you want. Each one writes `output.npz` to `--output_dir`.

| Paper variant | Command |
|---|---|
| **PCA space (main method)** | `python CamSMPLifyX/optimize_pca.py --input out/camerahmr/mesh_estimation_output.npz --image_dir frames --output_dir out/pca --num_comp 15` |
| Two stage (SMPL-X → PCA) | `python CamSMPLifyX/optimize_int.py --input out/camerahmr/mesh_estimation_output.npz --image_dir frames --output_dir out/two_stage` |
| Anatomical priors (SMPL-X params) | `python CamSMPLifyX/optimize_opt.py --input out/camerahmr/mesh_estimation_output.npz --image_dir frames --output_dir out/priors` |

`optimize_pca.py` also accepts `--pose_wt` (default 1.0) and `--wrist_wt` (default 50.0), which were used in the λ ablation (Supplementary, Section 4). The bone-direction weight is annealed from 150 to 5 inside `refine()`. To reproduce the PCA-component ablation, use `--num_comp 5`, `15` or `45`.

### 5. Evaluation

Compute the per-hand 2D reprojection MSE against the MediaPipe landmarks (Tables 3–4 of the paper):

```bash
python metric_test1.py out/pca/output.npz out/camerahmr/mesh_estimation_output.npz
```

Frames are matched between the two files by `imgname`. Run it on the CameraHMR output itself to get the baseline numbers.

### 6. Visualization

Render the SMPL-X results on a green background:

```bash
python dataset_vis_smplx_green.py frames out/pca/output.npz out/pca/vis
```

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{bej2026rethinking,
  title     = {Rethinking Hand Optimization for Sign Language Mesh Recovery},
  author    = {Bej, Devika and Mahipal, Chetan and Namboodiri, Vinay P. and Jawahar, C. V.},
  booktitle = {Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing (ICVGIP)},
  year      = {2026},
  address   = {Kolkata, India},
  publisher = {ACM}
}
```

This work builds directly on CameraHMR. Please also cite it:

```bibtex
@inproceedings{patel2024camerahmr,
  title     = {{CameraHMR}: Aligning People with Perspective},
  author    = {Patel, Priyanka and Black, Michael J.},
  booktitle = {International Conference on 3D Vision (3DV)},
  year      = {2025}
}
```

## Acknowledgements

This work is partly supported by the ANRF, Government of India, under grant **ANRF/ARG/2025/009207/ENS**.

This codebase builds on [CameraHMR](https://github.com/pixelite1201/CameraHMR) and its CamSMPLify optimization. We also rely on [SMPL-X](https://smpl-x.is.tue.mpg.de/), [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and [Detectron2](https://github.com/facebookresearch/detectron2). We thank the authors of these projects and of the [NGT200](https://arxiv.org/abs/2409.15284) and [How2Sign](https://how2sign.github.io/) datasets. We also thank the lab members who annotated the ISLRTC ground truth and everyone who took part in the user study.

## License and Copyright

### Paper

© 2026 Copyright held by the owner/author(s). The paper is published by ACM in the ICVGIP 2026 proceedings under a [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The tables reproduced in this README come from the paper and fall under the same license.

### Code

Copyright © 2026 Devika Bej, Chetan Mahipal, Vinay P. Namboodiri and C. V. Jawahar.

The original contributions in this repository are released under the **[Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE)**, for **non-commercial research and educational use only**. This covers the hand-optimization routines, the MediaPipe ↔ SMPL-X mapping, the keypoint-extraction, evaluation and visualization scripts, and the authors' modifications to upstream files. For commercial licensing, please contact the authors.

### Third-party components

Parts of this repository come from, or depend on, third-party work that stays under its original license and copyright. **Using this repository does not grant you any rights to these components.** You must obtain them and comply with their terms yourself.

| Component | Where | Terms |
|---|---|---|
| CameraHMR / CamSMPLify | `core/`, `demo.py`, `mesh_estimator.py`, and the CamSMPLify-derived files in `CamSMPLifyX/` (e.g. `cam_smplifyx.py`, `losses.py`, `utils/`, `download_data.sh`) | © Max Planck Institute for Intelligent Systems and the CameraHMR authors. Subject to the [CameraHMR license](https://camerahmr.is.tue.mpg.de/) (non-commercial research use) |
| CameraHMR checkpoints | `data/pretrained-models/` (not included) | [CameraHMR license](https://camerahmr.is.tue.mpg.de/) |
| SMPL-X body model | `data/models/` (not included) | [SMPL-X license](https://smpl-x.is.tue.mpg.de/) (non-commercial research use) |
| MediaPipe / hand landmarker model | `data/hand_landmarker.task` (not included) | [Apache License 2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) |
| Detectron2 / ViTDet config | `core/utils/cascade_mask_rcnn_vitdet_h_75ep.py` | [Apache License 2.0](https://github.com/facebookresearch/detectron2/blob/main/LICENSE) |
| NGT200, How2Sign datasets | not included | Terms set by the respective dataset authors |

If any license notice above is incomplete or incorrect, please open an issue and we will fix it promptly.

## Contact

For questions about the paper or code, please open a GitHub issue or contact **Devika Bej** (devika.bej@research.iiit.ac.in).
