# Third-party licences

QuokkaForm itself is MIT (see [LICENSE](LICENSE)). It runs on top of the packages and model weights below; `start.bat` and the installer's first-run setup install the packages from PyPI / GitHub / NVIDIA / download.pytorch.org and the models download from Hugging Face, Meta, GitHub (rembg releases) on the user's PC. The portable ZIP / installer bundles only: TRELLIS and FlexiCubes source (MIT / Apache-2.0, with their licence files), `uv.exe` (MIT OR Apache-2.0, Astral) and a pure-Python sam2 wheel (Apache-2.0); see `installer/NOTICE.txt`, shipped as `LICENSE_AND_NOTICES.txt` and shown on the installer's licence page.

Checked 2026-10-25 from each project's LICENSE file, PyPI metadata or model card, for the versions pinned in `requirements.txt` (and the full Windows dependency lock from the installer research, 173 packages). **This is a technical audit, not legal advice.** See [LICENCE_FINDINGS.md](LICENCE_FINDINGS.md) for what it means for a public installer and for commercial use.

Legend: ✅ permissive (MIT / BSD / Apache / ISC / PSF / HPND / MPL), 🟡 copyleft (GPL / LGPL: free redistribution is fine if you follow the terms), 🔴 **non-commercial / research-only**.

## Model weights (downloaded on first use or by `start.bat --download-models`)

| Model | Source | Licence | |
|---|---|---|---|
| TRELLIS-image-large | huggingface.co/microsoft/TRELLIS-image-large | MIT | ✅ |
| DINOv2 ViT-L/14 with registers (TRELLIS image encoder) | github.com/facebookresearch/dinov2 (code via torch hub, weights dl.fbaipublicfiles.com) | Apache-2.0 (code and weights) | ✅ |
| BiRefNet lite / BiRefNet full (`birefnet-general-lite`, `birefnet-general`) | github.com/ZhengPeng7/BiRefNet, ONNX from rembg's GitHub releases | MIT | ✅ |
| U2-Net, IS-Net (optional background models) | github.com/xuebinqin/U-2-Net, github.com/xuebinqin/DIS, ONNX from rembg releases | Apache-2.0 | ✅ |
| SAM 2.1 Hiera-Small | huggingface.co/facebook/sam2.1-hiera-small | Apache-2.0 | ✅ |

## Native / GPU components (compiled or prebuilt wheels)

| Package | Used for (in this app) | Licence | |
|---|---|---|---|
| **nvdiffrast** v0.4.0 (NVlabs; installer: prebuilt cu124/torch2.5/cp310 wheel from github.com/PozzettiAndrea/cuda-wheels, SHA-256 pinned, else built from the v0.4.0 source) | Rasterisation in TRELLIS: hole filling (always), texture bake, mesh-normal video | **NVIDIA Source Code License (1-Way Commercial)**: §3.3 "may be used or intended for use non-commercially" = research or evaluation only, no direct or indirect monetary gain | 🔴 |
| **diff-gaussian-rasterization** (mip-splatting submodule at dda02ab, built from source; the graphdeco prebuilt wheels lack the `kernel_size` / `subpixel_offset` TRELLIS needs) | Rendering the 3D Gaussians: the 100 texture views (Texture bake Fast/Quality) and the colour half of the 360° video | **Gaussian-Splatting License (Inria / MPII)**: research and evaluation only, commercial use needs Inria's consent | 🔴 |
| ~~diffoctreerast~~ (JeffreyXiang) | **No longer installed** (only TRELLIS's radiance-field/octree renderer needs it, which the app never decodes; TRELLIS just warns) | Inria/MPII non-commercial | removed |
| flash-attn 2.7.1.post1 (bdashore3 Windows wheel) | Attention in TRELLIS | BSD-3-Clause | ✅ |
| xformers (optional, ATTN_BACKEND=xformers) | Attention alternative | BSD-3-Clause | ✅ |
| spconv-cu124 2.3.8 (+ cumm) | Sparse convolutions in TRELLIS | Apache-2.0 | ✅ |
| kaolin 0.17.0 (NVIDIA) | FlexiCubes helper (`check_tensor`) in TRELLIS mesh extraction. **start.bat only**; the installer uses `app/stubs/kaolin` (MIT, our own 20-line `check_tensor`) instead, which also drops usd-core, warp-lang and kaolin's Jupyter/Dash dependencies | Apache-2.0 | ✅ |
| usd-core 26.8 (pulled in by kaolin, start.bat only) | not used directly | Tomorrow Open Source Technology License 1.0 (Apache-2.0 based, Pixar) | ✅ |
| FlexiCubes (TRELLIS submodule) | Mesh extraction | Apache-2.0 | ✅ |
| utils3d (EasternJournalist, git) | Camera maths in TRELLIS | MIT | ✅ |
| TRELLIS code (microsoft/TRELLIS, cloned by start.bat) | 3D generation pipeline | MIT | ✅ |
| PyTorch 2.5.1 / torchvision 0.20.1 (cu124) | Everything | BSD-3-Clause; the bundled CUDA/cuDNN libraries are under the NVIDIA CUDA EULA, which allows redistributing them as part of an application | ✅ |

## Python packages (direct dependencies in requirements.txt)

| Package | Licence | | Note |
|---|---|---|---|
| pynanoinstantmeshes 0.0.3 (quad OBJ) | BSD-3-Clause (Instant Meshes, Jakob et al.); wrapper by Mark Boss declares BSD | ✅ | no separate licence file for the wrapper itself |
| mapbox-earcut 1.0.3 (flatten-base cap) | ISC | ✅ | |
| rhino3dm 8.35.0 (NURBS .3dm export, openNURBS) | MIT (McNeel) | ✅ | Windows cp310 wheel on PyPI, no dependencies |
| trimesh 4.6.6, shapely 2.1.2 (BSD-3), rtree 1.4.0 (MIT) | MIT / BSD | ✅ | |
| fast-simplification 0.2.0 | MIT | ✅ | |
| xatlas 0.0.10 | MIT | ✅ | |
| pyvista 0.44.2 (VTK: BSD-3) | MIT | ✅ | |
| **pymeshfix 0.17.0** (TRELLIS hole filling, MeshFix) | **GPL-3.0** | 🟡 | |
| **igraph 0.11.8** (TRELLIS postprocessing) | **GPL-2.0-or-later** | 🟡 | |
| **plyfile 1.1.2** (imported by TRELLIS's Gaussian code; now in requirements.txt) | **GPL-3.0-or-later** | 🟡 | |
| **easydict 1.13** | **LGPL-3.0** | 🟡 | |
| open3d 0.19.0 (OBJ/PLY fallback in exporter) | MIT | ✅ | |
| transformers 4.50.3 | Apache-2.0 | ✅ | not used at runtime by the image pipeline |
| rembg 2.0.65 | MIT | ✅ | |
| pywebview 6.2.1 (the QuokkaForm window) | BSD-3-Clause | ✅ | uses the Microsoft Edge WebView2 Runtime (Microsoft software licence, installed by Windows or Microsoft's own bootstrapper, not redistributed by us) |
| pythonnet 3.2.1, clr-loader 0.3.1, bottle 0.13.4, proxy-tools 0.1.0 (pywebview dependencies) | MIT | ✅ | |
| onnxruntime 1.21.0 | MIT | ✅ | |
| sam2 1.1.0 (PyPI) | Apache-2.0 | ✅ | uploaded to PyPI by a third party (J. Insua), not by Meta; its Python files are identical to facebookresearch/sam2 `main` (checked with diff) |
| hydra-core 1.3.7, iopath 0.1.10 | MIT | ✅ | |
| gradio 4.44.1, gradio_client | Apache-2.0 | ✅ | |
| gradio_litmodel3d 0.0.1 | no licence declared on PyPI | ⚠️ | not imported by the app; can be dropped |
| fastapi, pydantic, uvicorn, starlette | MIT / BSD-3 | ✅ | |
| pillow 10.4.0 | MIT-CMU (HPND) | ✅ | |
| imageio 2.37.0 | BSD-2-Clause | ✅ | |
| imageio-ffmpeg 0.6.0 | BSD-2-Clause wrapper; **the bundled ffmpeg binary is a GPL build** | 🟡 | |
| opencv-python-headless 4.11 | Apache-2.0 | ✅ | |
| scipy 1.15.2, numpy 1.26.4, scikit-image | BSD-3-Clause | ✅ | |
| tqdm | MPL-2.0 AND MIT | ✅ | |
| ninja | Apache-2.0 | ✅ | |
| huggingface_hub, safetensors | Apache-2.0 | ✅ | |
| pooch (rembg downloads) | BSD-3-Clause | ✅ | |
| matplotlib, kiwisolver, cycler (transitive) | PSF-based / BSD | ✅ | |

All other transitive packages in the Windows lock (173 in total) are MIT, BSD, Apache-2.0, ISC, PSF or MPL-2.0.

## Build and install tools (not shipped inside the app)

| Tool | Licence | Note |
|---|---|---|
| uv 0.13.5 (Astral), bundled as `tools\uv.exe` | MIT OR Apache-2.0 | installs the private Python 3.10 (python-build-standalone: PSF and others) and the packages |
| Inno Setup 6 (compiles the setup .exe) | Inno Setup licence | free; recent versions print "non-commercial use only" unless a commercial licence is bought, which fits a free non-commercial app |
