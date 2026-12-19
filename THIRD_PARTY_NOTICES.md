# Third-Party Notices, Model Licenses & Citations

Splat Studio's own source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights (downloaded at runtime from Hugging Face, ModelScope, or GitHub) and third-party libraries remain governed by their respective upstream licenses, attribution requirements, gated-access terms, and usage restrictions—including **non-commercial** restrictions on **MoGe-2 / MoGe-3** (`CC BY-NC-SA 4.0`), **Mask2Former** (`CC BY-NC 4.0`), **Difix3D+** (`NVIDIA License`), and prior assets bundled with **LHM++** (`Multi-HMR` and `SMPL-X`).

## Component Summary

| Component | Used In | Upstream Source | License | Local Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** (`birefnet.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** (`big-lama.pt`, `lama.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-3** (`microsoft/moge-3-vitl`, backbone `DINOv2`) | `splat_studio/` (default), `tools/gs_refine/` (default) | [`microsoft/moge-3-vitl`](https://huggingface.co/microsoft/moge-3-vitl) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (`facebook/dinov2-large`) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **MoGe-2** (`moge2.onnx`, backbone `DINOv2`) | `desktop/`, `splat_studio/` (fallback), `tools/gs_refine/` (fallback) | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (`facebook/dinov2-large`) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **LHM++** (`LHMPP-700M-PixelShuffle`, `LHMPP-Prior`) | `splat_studio/layered/lhmpp*.py` (Subject 360° default) | [`aigc3d/LHM-plusplus`](https://github.com/aigc3d/LHM-plusplus) / `Damo_XR_Lab/LHMPP-700M-PixelShuffle` (ModelScope) / [`3DAIGC/LHMPP-Prior`](https://huggingface.co/3DAIGC/LHMPP-Prior) | Apache-2.0 (LHM++ weights/code, with upstream `LICENSE_NVIDIA`); **bundled priors carry separate non-commercial terms:** **Multi-HMR** (NAVER Non-Commercial Research License) and **SMPL-X** (Max Planck Gesellschaft Non-Commercial Scientific Research License) | — |
| **SAM 3D Body (MHR)** (`facebook/sam-3d-body-dinov3`) | `splat_studio/layered/sam3d_body*.py` (Subject 360°) | [`facebook/sam-3d-body-dinov3`](https://huggingface.co/facebook/sam-3d-body-dinov3) / [`facebookresearch/MHR`](https://github.com/facebookresearch/MHR) | **SAM License (gated on Hugging Face)**; MHR repo Apache-2.0 | — |
| **SAM 3D Objects** (`facebook/sam-3d-objects`) | `splat_studio/layered/sam3d*.py`, `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) | **SAM License (gated on Hugging Face)** | — |
| **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`) | `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/mask2former-swin-large-coco-instance`](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | **CC BY-NC 4.0 (Model Zoo weights, non-commercial)**; MIT (code) | — |
| **Difix3D+** (`nvidia/difix_ref`) | `tools/gs_refine/` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `tools/gs_refine/` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **Spark** (`@sparkjsdev/spark`), **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**, **shadcn/ui** | `frontend/`, `splat_studio/scene_objects/` | [`@sparkjsdev/spark`](https://github.com/sparkjsdev/spark), [`mrdoob/three.js`](https://github.com/mrdoob/three.js), [`jpcy/xatlas`](https://github.com/jpcy/xatlas), [`pyvista/fast-simplification`](https://github.com/pyvista/fast-simplification), [`mikedh/trimesh`](https://github.com/mikedh/trimesh), [`Vanilagy/mp4-muxer`](https://github.com/Vanilagy/mp4-muxer), [`shadcn/ui`](https://ui.shadcn.com/) | MIT | [`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md) |

---

## Model Attribution, Modifications & Dataset Notices

### 1. BiRefNet (`ZhengPeng7/BiRefNet`)
- **License:** MIT License ([`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt)).
- **Modifications (Desktop ONNX):** Exported from PyTorch to FP32 ONNX opset-17 (`birefnet.onnx`, `1024×1024` input) in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).

### 2. LaMa (`advimman/lama` / `enesmsahin/simple-lama-inpainting`)
- **License:** Apache License 2.0 ([`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt)).
- **Modifications (Desktop ONNX):** Replaced PyTorch FFT/RFFT spectral convolution operations with mathematically equivalent DFT `MatMul` operations in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and exported `big-lama.pt` to FP32 ONNX opset-17 (`lama.onnx`, dynamic multiple-of-8 spatial dimensions) hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).

### 3. MoGe-2 & MoGe-3 (`microsoft/moge-2-vitl-normal`, `microsoft/moge-3-vitl`)
- **License:** Model weights (and derived `moge2.onnx`) are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** ([https://creativecommons.org/licenses/by-nc-sa/4.0/](https://creativecommons.org/licenses/by-nc-sa/4.0/), [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt)). The [`microsoft/MoGe`](https://github.com/microsoft/MoGe) source code is MIT (with `facebook/dinov2-large` modules under Apache License 2.0); the MIT source code license does **not** apply to the model weights.
- **Modifications:**
  - **Pure-PyTorch MoGe-3 Sparse Refiner:** Implemented MoGe-3's `Sparse3DUNet` refiner without `FlexGEMM`/`Triton` in `splat_studio/layered/moge3.py` (and self-contained copy in `tools/gs_refine/gs_refine/moge3.py`) for CPU/CUDA execution.
  - **Desktop ONNX (MoGe-2):** Exported from `microsoft/moge-2-vitl-normal` with `onnx_compatible_mode=True` to FP32 ONNX opset-17 (`moge2.onnx`) in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).
- **Upstream Dataset Notices:** These weights were trained on a mixture of publicly available datasets, including Waymo Open Dataset, Argoverse 2, ARKitScenes, Taskonomy, Structured3D, 3D Ken Burns, Mid-Air, SYNTHIA, ScanNet++, and Synscapes. Several of these datasets have non-commercial or research-only terms; users must review and comply with any applicable upstream dataset terms.
- **Waymo Open Dataset Attribution:**
  > This model was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at https://waymo.com/open/terms, and your access and use of such work are governed by the terms and conditions therein.

### 4. LHM++ (`Damo_XR_Lab/LHMPP-700M-PixelShuffle`, `3DAIGC/LHMPP-Prior`)
- **License:** LHM++ code and weights ([`aigc3d/LHM-plusplus`](https://github.com/aigc3d/LHM-plusplus), `Damo_XR_Lab/LHMPP-700M-PixelShuffle`, and `3DAIGC/LHMPP-Prior` repo) are licensed under **Apache License 2.0** (with an upstream `LICENSE_NVIDIA` file covering NVIDIA-derived components).
- **Bundled Prior Asset Terms:** Selective files downloaded at runtime from [`3DAIGC/LHMPP-Prior`](https://huggingface.co/3DAIGC/LHMPP-Prior) remain governed by their original upstream licenses:
  - **Multi-HMR (`multiHMR_896_L.pt`):** NAVER Labs Europe **Custom Non-Commercial Research License** (non-commercial research, education, or artistic use only).
  - **SMPL-X (`SMPLX_NEUTRAL.npz` and related vertex ID assets):** Max Planck Gesellschaft **Software Copyright License for Non-Commercial Scientific Research Purposes** (commercial use requires a separate license, e.g., via Meshcapade).
- **Modifications:** Pure-PyTorch port of Sonata Point Transformer V3, FITE diffused voxel SMPL-X LBS skinning, Multi-HMR 53-joint pose estimation, and `LHMPPNet` (`splat_studio/layered/lhmpp*.py`) with zero compiled CUDA/MSVC extensions, paired with multi-view sparse Conjugate Gradient photo distillation (`lhmpp_distill.py`).

### 5. SAM 3D Body (`facebook/sam-3d-body-dinov3`, `facebookresearch/MHR`)
- **License:** Governed by Meta's custom **SAM License** (**gated** on Hugging Face; requires accepting the license terms and authenticating with `HF_TOKEN` or `hf auth login`, or providing local checkpoints via `SPLAT_SAM3D_BODY_DIR`). The standalone [`facebookresearch/MHR`](https://github.com/facebookresearch/MHR) repository is licensed under **Apache License 2.0**.
- **Modifications:** Pure-PyTorch inference wrapper (`splat_studio/layered/sam3d_body*.py`) using `timm`'s `vit_huge_plus_patch16_dinov3_qkvb`, custom Euler/quaternion math (avoiding `roma`/`detectron2`), and TorchScript `assets/mhr_model.pt`.

### 6. SAM 3D Objects (`facebook/sam-3d-objects`)
- **License:** Governed by Meta's custom **SAM License** (**gated** on Hugging Face; requires accepting the license terms and authenticating with `HF_TOKEN` or `hf auth login`, or providing local checkpoints via `SPLAT_SAM3D_DIR`).
- **Modifications:** Pure-PyTorch sequential 4-checkpoint 3DGS inference (`splat_studio/layered/sam3d*.py`) and FlexiCubes dual-mesh decoder (`splat_studio/layered/sam3d_mesh.py`) using `NeighborCache` sparse 3D convolutions (avoiding `spconv`, `pytorch3d`, `kaolin`, `nvdiffrast`, and `flash-attn`).

### 7. Mask2Former (`facebook/mask2former-swin-large-coco-instance`)
- **License:** Source code is **MIT**; pretrained Model Zoo weights are governed by **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** (non-commercial use only). The Hugging Face model card lists `license: other`.

### 8. Difix3D+ (`nvidia/difix_ref`)
- **License:** Governed by the **NVIDIA License** for research and development / non-commercial use only, with additional terms referencing [`stabilityai/sd-turbo` `LICENSE.md`](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) ([`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt)).
- **Dataset & Safety Notices:** Trained/evaluated on [DL3DV-10K](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Sample). Per the upstream model card, do not deploy in vehicles or life-critical tasks.

### 9. Rendering, Mesh & UI Libraries
- **gsplat** ([`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat)): Apache License 2.0.
- **MIT Libraries:** **Spark** (`@sparkjsdev/spark`), **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**, and **shadcn/ui** ([`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md)).

---

## Citations

If you use Splat Studio or the models and libraries it builds on, please cite the respective papers:

### BiRefNet

```bibtex
@article{zheng2024birefnet,
  title={Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and Gao, Dehong and Fan, Deng-Ping and Liu, Li and Laaksonen, Jorma and Ouyang, Wanli and Sebe, Nicu},
  journal={CAAI Artificial Intelligence Research},
  volume={3},
  pages={9150038},
  year={2024}
}
```

### LaMa

```bibtex
@article{suvorov2021resolution,
  title={Resolution-robust Large Mask Inpainting with Fourier Convolutions},
  author={Suvorov, Roman and Logacheva, Elizaveta and Mashikhin, Anton and Remizova, Anastasia and Ashukha, Arsenii and Silvestrov, Aleksei and Kong, Naejin and Goka, Harshith and Park, Kiwoong and Lempitsky, Victor},
  journal={arXiv preprint arXiv:2109.07161},
  year={2021}
}
```

### MoGe-2

```bibtex
@misc{wang2025moge2accuratemonoculargeometry,
  title={MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details},
  author={Ruicheng Wang and Sicheng Xu and Yue Dong and Yu Deng and Jianfeng Xiang and Zelong Lv and Guangzhong Sun and Xin Tong and Jiaolong Yang},
  year={2025},
  eprint={2507.02546},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2507.02546}
}
```

### MoGe-3

```bibtex
@misc{kong2026finedetailmonoculargeometryestimation,
  title={Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement},
  author={Lingyu Kong and Ruicheng Li and Ruicheng Wang and Sicheng Xu and Chengtang Yao and Jianfeng Xiang and Jiaolong Yang},
  year={2026},
  eprint={2607.17967},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2607.17967}
}
```

### LHM++

```bibtex
@inproceedings{Qiu2025LHMAE,
  title={LHM++: An Efficient Large Human Reconstruction Model for Pose-free Images to 3D},
  author={Ling-Teng Qiu and Pei-Hao Li and He-Yuan Li and Qi Zuo and Xiaodong Gu and Yuan Dong and Wei-Hao Yuan and Rui Peng and Si-Yu Zhu and Xiaoguang Han and Guanying Chen and Zi-Long Dong},
  year={2025},
  booktitle={arXiv preprint arXiv:2506.13766},
  url={https://arxiv.org/abs/2506.13766}
}
```

### Multi-HMR

```bibtex
@inproceedings{baradel2024multihmr,
  title={Multi-HMR: Multi-Person Whole-Body Human Mesh Recovery in a Single Shot},
  author={Baradel, Fabien and Armando, Matthieu and Galaaoui, Salma and Br{\'e}gier, Romain and Weinzaepfel, Philippe and Rogez, Gr{\'e}gory and Lucas, Thomas},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2024}
}
```

### SAM 3D Body

```bibtex
@article{yang2026sam3dbody,
  title={SAM 3D Body: Robust Full-Body Human Mesh Recovery},
  author={Xitong Yang and Devansh Kukreja and Don Pinkus and Anushka Sagar and Taosha Fan and Jinhyung Park and Soyong Shin and Jinkun Cao and Jiawei Liu and Nicolas Ugrinovic and Matt Feiszli and Jitendra Malik and Piotr Dollar and Kris Kitani},
  year={2026},
  eprint={2602.15989},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2602.15989}
}
```

### SAM 3D Objects

```bibtex
@article{sam3dteam2025sam3d3dfyimages,
  title={SAM 3D: 3Dfy Anything in Images},
  author={SAM 3D Team and Xingyu Chen and Fu-Jen Chu and Pierre Gleize and Kevin J Liang and Alexander Sax and Hao Tang and Weiyao Wang and Michelle Guo and Thibaut Hardin and Xiang Li and Aohan Lin and Jiawei Liu and Ziqi Ma and Anushka Sagar and Bowen Song and Xiaodong Wang and Jianing Yang and Bowen Zhang and Piotr Doll{\'a}r and Georgia Gkioxari and Matt Feiszli and Jitendra Malik},
  year={2025},
  eprint={2511.16624},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.16624}
}
```

### Mask2Former

```bibtex
@inproceedings{cheng2022masked,
  title={Masked-attention Mask Transformer for Universal Image Segmentation},
  author={Cheng, Bowen and Misra, Ishan and Schwing, Alexander G and Kirillov, Alexander and Girdhar, Rohit},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={1280--1289},
  year={2022}
}
```

### Difix3D+

```bibtex
@inproceedings{wu2025difix3d+,
  title={DIFIX3D+: Improving 3D Reconstructions with Single-Step Diffusion Models},
  author={Wu, Jay Zhangjie and Zhang, Yuxuan and Turki, Haithem and Ren, Xuanchi and Gao, Jun and Shou, Mike Zheng and Fidler, Sanja and Gojcic, Zan and Ling, Huan},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
  pages={26024--26035},
  year={2025}
}
```

### gsplat

```bibtex
@article{ye2025gsplat,
  title={gsplat: An open-source library for Gaussian splatting},
  author={Ye, Vickie and Li, Ruilong and Kerr, Justin and Turkulainen, Matias and Yi, Brent and Pan, Zhuoyang and Seiskari, Otto and Ye, Jianbo and Hu, Jeffrey and Tancik, Matthew and Kanazawa, Angjoo},
  journal={Journal of Machine Learning Research},
  volume={26},
  number={34},
  pages={1--17},
  year={2025}
}
```
