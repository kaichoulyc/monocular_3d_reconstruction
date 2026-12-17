# Third-Party Notices, Model Licenses & Citations

Splat Studio's own source code is licensed under the [MIT License](LICENSE). Third-party pretrained model weights (downloaded at runtime from Hugging Face or GitHub) and third-party libraries remain governed by their respective upstream licenses, attribution requirements, and usage restrictions—including **non-commercial** restrictions on **MoGe-2** (`CC BY-NC-SA 4.0`) and **Difix3D+** (`NVIDIA License`).

## Component Summary

| Component | Used In | Upstream Source | License | Local Notice / License File |
| --- | --- | --- | --- | --- |
| **BiRefNet** (`birefnet.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT | [`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt) |
| **LaMa** (`big-lama.pt`, `lama.onnx`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting) | Apache-2.0 | [`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt) |
| **MoGe-2** (`moge2.onnx`, backbone `DINOv2`) | `splat_studio/`, `desktop/`, `tools/gs_refine/` | [`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal) / [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | **CC BY-NC-SA 4.0 (weights, non-commercial)**; MIT (code); Apache-2.0 (`facebook/dinov2-large`) | [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt) |
| **Difix3D+** (`nvidia/difix_ref`) | `tools/gs_refine/` (optional Stage 4) | [`nvidia/difix_ref`](https://huggingface.co/nvidia/difix_ref) / [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) | **NVIDIA License (research / non-commercial)** + [`stabilityai/sd-turbo` terms](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) | [`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt) |
| **gsplat** | `tools/gs_refine/` | [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 | — |
| **shadcn/ui** | `frontend/` | [`shadcn/ui`](https://ui.shadcn.com/) | MIT | [`docs/LICENSE-shadcn.md`](docs/LICENSE-shadcn.md) |

---

## Model Attribution, Modifications & Dataset Notices

### 1. BiRefNet (`ZhengPeng7/BiRefNet`)
- **License:** MIT License ([`docs/licenses/MIT-BiRefNet.txt`](docs/licenses/MIT-BiRefNet.txt)).
- **Modifications (Desktop ONNX):** Exported from PyTorch to FP32 ONNX opset-17 (`birefnet.onnx`, `1024×1024` input) in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).

### 2. LaMa (`advimman/lama` / `enesmsahin/simple-lama-inpainting`)
- **License:** Apache License 2.0 ([`docs/licenses/Apache-2.0-LaMa.txt`](docs/licenses/Apache-2.0-LaMa.txt)).
- **Modifications (Desktop ONNX):** Replaced PyTorch FFT/RFFT spectral convolution operations with mathematically equivalent DFT `MatMul` operations in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and exported `big-lama.pt` to FP32 ONNX opset-17 (`lama.onnx`, dynamic multiple-of-8 spatial dimensions) hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).

### 3. MoGe-2 (`microsoft/moge-2-vitl-normal`)
- **License:** Model weights (and derived `moge2.onnx`) are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** ([https://creativecommons.org/licenses/by-nc-sa/4.0/](https://creativecommons.org/licenses/by-nc-sa/4.0/), [`docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt`](docs/licenses/CC-BY-NC-SA-4.0-MoGe2.txt)). The [`microsoft/MoGe`](https://github.com/microsoft/MoGe) source code is MIT (with `facebook/dinov2-large` modules under Apache License 2.0); the MIT source code license does **not** apply to the model weights.
- **Modifications (Desktop ONNX):** Exported from `microsoft/moge-2-vitl-normal` with `onnx_compatible_mode=True` to FP32 ONNX opset-17 (`moge2.onnx`) in [`tools/export_desktop_onnx.py`](tools/export_desktop_onnx.py) and hosted at [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx).
- **Upstream Dataset Notices:** These weights were trained on a mixture of publicly available datasets, including Waymo Open Dataset, Argoverse 2, ARKitScenes, Taskonomy, Structured3D, 3D Ken Burns, Mid-Air, SYNTHIA, ScanNet++, and Synscapes. Several of these datasets have non-commercial or research-only terms; users must review and comply with any applicable upstream dataset terms.
- **Waymo Open Dataset Attribution:**
  > This model was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at https://waymo.com/open/terms, and your access and use of such work are governed by the terms and conditions therein.

### 4. Difix3D+ (`nvidia/difix_ref`)
- **License:** Governed by the **NVIDIA License** for research and development / non-commercial use only, with additional terms referencing [`stabilityai/sd-turbo` `LICENSE.md`](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md) ([`docs/licenses/NVIDIA-Difix3D.txt`](docs/licenses/NVIDIA-Difix3D.txt)).
- **Dataset & Safety Notices:** Trained/evaluated on [DL3DV-10K](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Sample). Per the upstream model card, do not deploy in vehicles or life-critical tasks.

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
