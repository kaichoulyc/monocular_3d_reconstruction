# Third-Party Notices, Model Licenses & Citations

Splat Studio's own source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights (downloaded at runtime from Hugging Face, ModelScope, or GitHub) and third-party libraries remain governed by their respective upstream licenses, attribution requirements, gated-access terms, and usage restrictions—including **non-commercial** restrictions on **MoGe-2 / MoGe-3** (`CC BY-NC-SA 4.0`), **Mask2Former** (`CC BY-NC 4.0`), and **Difix3D+** (`NVIDIA License`).

## Component Summary

| Component | Used In | Upstream Source | License | Local Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** (`birefnet.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** (`big-lama.pt`, `lama.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-3** (`microsoft/moge-3-vitl`, backbone `DINOv2`) | `splat_studio/` (default), `tools/gs_refine/` (default) | [`microsoft/moge-3-vitl`](https://huggingface.co/microsoft/moge-3-vitl) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (`facebook/dinov2-large`) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **MoGe-2** (`moge2.onnx`, backbone `DINOv2`) | `desktop/`, `splat_studio/` (fallback), `tools/gs_refine/` (fallback) | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (`facebook/dinov2-large`) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **SAM 3** (`facebook/sam3`) | `splat_studio/layered/sam3_refine.py` | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | **SAM License (gated on Hugging Face)** | — |
| **SAM 3D Objects** (`facebook/sam-3d-objects`) | `splat_studio/layered/sam3d*.py`, `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/sam-3d-objects`](https://huggingface.co/facebook/sam-3d-objects) | **SAM License (gated on Hugging Face)** | — |
| **Mask2Former** (`facebook/mask2former-swin-large-coco-instance`) | `splat_studio/scene_objects/`, `tools/gs_refine/` | [`facebook/mask2former-swin-large-coco-instance`](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | **CC BY-NC 4.0 (Model Zoo weights, non-commercial)**; MIT (code) | — |
| **Difix3D+** (`nvidia/difix_ref`) | `tools/gs_refine/` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `tools/gs_refine/` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **LTX-Video** (`Lightricks/LTX-Video`) | `tools/water_flow/` (optional Phase 5 AI water flow) | [`Lightricks/LTX-Video`](https://huggingface.co/Lightricks/LTX-Video) | Apache-2.0 | — |
| **RAFT** (`torchvision.models.optical_flow.raft_large`) | `tools/water_flow/` | [`pytorch/vision`](https://github.com/pytorch/vision) | BSD-3-Clause | — |
| **Spark** (`@sparkjsdev/spark`), **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**, **shadcn/ui** | `frontend/`, `splat_studio/scene_objects/` | [`@sparkjsdev/spark`](https://github.com/sparkjsdev/spark), [`mrdoob/three.js`](https://github.com/mrdoob/three.js), [`jpcy/xatlas`](https://github.com/jpcy/xatlas), [`pyvista/fast-simplification`](https://github.com/pyvista/fast-simplification), [`mikedh/trimesh`](https://github.com/mikedh/trimesh), [`Vanilagy/mp4-muxer`](https://github.com/Vanilagy/mp4-muxer), [`shadcn/ui`](https://ui.shadcn.com/) | MIT | [`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md) |
| **gltf** (Rust), **half** (Rust) | `desktop/` (`splat-render`, `splat-core`) | [`gltf-rs/gltf`](https://github.com/gltf-rs/gltf), [`VoidStarKat/half-rs`](https://github.com/VoidStarKat/half-rs) | MIT / Apache-2.0 | — |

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

### 4. SAM 3 (`facebook/sam3`) & SAM 3D Objects (`facebook/sam-3d-objects`)
- **License:** Governed by Meta's custom **SAM License** (**gated** on Hugging Face; requires accepting the license terms and authenticating with `HF_TOKEN` or `hf auth login`, or providing local checkpoints via `SPLAT_SAM3_DIR` / `SPLAT_SAM3D_DIR`).
- **Usage (SAM 3):** Loaded via Hugging Face `transformers>=5.0` (`Sam3TrackerModel` for interactive multi-point refinement with cached embeddings and `Sam3Model` for text/concept instance segmentation) inside `splat_studio/layered/sam3_refine.py`.
- **Modifications (SAM 3D Objects):** Pure-PyTorch sequential 4-checkpoint 3DGS inference (`splat_studio/layered/sam3d*.py`) and FlexiCubes dual-mesh decoder (`splat_studio/layered/sam3d_mesh.py`) using `NeighborCache` sparse 3D convolutions (avoiding `spconv`, `pytorch3d`, `kaolin`, `nvdiffrast`, and `flash-attn`).

### 5. Mask2Former (`facebook/mask2former-swin-large-coco-instance`)
- **License:** Source code is **MIT**; pretrained Model Zoo weights are governed by **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** (non-commercial use only). The Hugging Face model card lists `license: other`.

### 6. Difix3D+ (`nvidia/difix_ref`)
- **License:** Governed by the **NVIDIA License** for research and development / non-commercial use only, with additional terms referencing [`stabilityai/sd-turbo` `LICENSE.md`](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) ([`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt)).
- **Dataset & Safety Notices:** Trained/evaluated on [DL3DV-10K](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Sample). Per the upstream model card, do not deploy in vehicles or life-critical tasks.

### 7. Rendering, Mesh & UI Libraries
- **gsplat** ([`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat)): Apache License 2.0.
- **MIT Libraries:** **Spark** (`@sparkjsdev/spark`), **Three.js**, **xatlas**, **fast-simplification**, **trimesh**, **mp4-muxer**, and **shadcn/ui** ([`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md)).
- **Desktop Rust Crates (MIT / Apache-2.0):** **gltf** ([`gltf-rs/gltf`](https://github.com/gltf-rs/gltf), `.glb` mesh import for the native `wgpu` Hybrid 3D viewer) and **half** ([`VoidStarKat/half-rs`](https://github.com/VoidStarKat/half-rs), IEEE FP16 packing for `SPV1` scenes).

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

### SAM 3

```bibtex
@article{carion2025sam3,
  title={SAM 3: Segment Anything with Concepts},
  author={Carion, Nicolas and Gustafson, Laura and Hu, Yuan-Ting and Debnath, Shoubhik and Hu, Ronghang and Suris, Didac and Ryali, Chaitanya and Alwala, Kalyan Vasudev and Khedr, Haitham and Huang, Andrew and Lei, Jie and Ma, Tengyu and Guo, Baishan and Kalla, Arpit and Marks, Markus and Greer, Joseph and Wang, Meng and Sun, Peize and R{\"a}dle, Roman and Afouras, Triantafyllos and Mavroudi, Effrosyni and Xu, Katherine and Wu, Tsung-Han and Zhou, Yu and Momeni, Liliane and Hazra, Rishi and Ding, Shuangrui and Vaze, Sagar and Porcher, Francois and Li, Feng and Li, Siyuan and Kamath, Aishwarya and Cheng, Ho Kei and Doll{\'a}r, Piotr and Ravi, Nikhila and Saenko, Kate and Zhang, Pengchuan and Feiszli, Christoph},
  journal={arXiv preprint arXiv:2511.16719},
  year={2025}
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
