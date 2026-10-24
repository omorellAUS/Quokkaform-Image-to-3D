# Free Image-to-3D

Open-source local image-to-3D tool. Upload a photo (or 2-6 photos of the same object) and get a downloadable mesh (GLB, OBJ, STL, PLY).

**Current status: Beta (v0.2)**  
Single-image and (experimental) multi-image modes use TRELLIS (`microsoft/TRELLIS-image-large`) on an NVIDIA CUDA GPU. The alpha used TripoSR.

## Modes

| Mode | Model | What it does | VRAM | Speed | Quality | Status |
|------|-------|--------------|------|-------|---------|--------|
| Single image – Fast | TripoSR | One photo → mesh | Low (~6 GB) | Fast | Good for quick results | Alpha (replaced by TRELLIS in the beta) |
| Single image – Detailed | TRELLIS (`TRELLIS-image-large`) | One photo → higher-quality textured mesh | ~12 GB+ | Medium | Better geometry | **Working (Beta)** |
| Multi-image | TRELLIS multi-image conditioning | 2-6 photos of the same object → one better-guided mesh | Same as single image | Stochastic: same; Multidiffusion: slower sampling | Better guided where photos agree; still AI generation, not measured | **Experimental (Beta)** |

## Features (Beta)

- Upload a single image (or a PNG with a transparent background)
- Multi-image (experimental): upload 2-6 photos of the same object; TRELLIS combines them into one model (see below)
- Automatic background removal and cropping (TRELLIS preprocessing, rembg)
- Generate a textured 3D mesh with TRELLIS on the GPU
- In-browser 3D preview
- Download GLB / OBJ / STL / PLY
- Print-ready export: STL/OBJ/PLY are Z-up and sit on the build plate (lowest point at Z = 0, centred in X/Y)
- Real-world size: scale to a target size in mm (longest side, width X, depth Y or height Z; default 100 mm). STL/OBJ/PLY are in millimetres; GLB stays in metres (glTF standard), so 100 mm is 0.1 units
- Export info: final X × Y × Z size in mm and triangle counts
- Target triangle count for STL/OBJ/PLY (quadric decimation); the GLB keeps its texture and the Simplify level
- Optional quad-mesh OBJ (Instant Meshes) with a target quad count, for sculpting / retopology
- Flatten base (optional): slice the bottom 1 mm (adjustable) off STL/OBJ/PLY and close it with a flat face at Z = 0 so the model sits flat on the bed
- Re-export button: change size, triangle count or quad options and re-export in seconds without regenerating
- TRELLIS controls: seed, sampling steps / guidance for both stages, simplify, texture size
- Texture bake: **Fast** (default, one pass, seconds), **Quality** (TRELLIS optimisation, slower, about 4 GB more VRAM) or **None** (untextured GLB, fastest; STL printing does not use texture)
- Per-stage timings and peak VRAM in the console and the Export info box; the UI shows which stage is running
- Windows launcher (`start.bat`) that sets up a virtual environment and dependencies on first run

## Requirements

- Windows 10 / 11 (primary target)
- **Python 3.10 only** (64-bit, add to PATH during install). The prebuilt flash-attn and kaolin wheels used here are `cp310`, built for PyTorch 2.5.1 + CUDA 12.4.
- NVIDIA GPU with CUDA (RTX 3060 12 GB tested; TRELLIS officially recommends 16 GB)
- CUDA 12.4 toolkit and Visual Studio 2022 C++ Build Tools (needed to build nvdiffrast, diffoctreerast and diff-gaussian-rasterization on first install)
- Git (to clone TRELLIS)

## Quick start (Windows)

1. Install Python 3.10 from [python.org](https://www.python.org/downloads/) and check **Add python.exe to PATH**.
2. Download or clone this repo.
3. Double-click `start.bat`.
   - It creates a Python 3.10 virtual environment
   - Clones TRELLIS into `TRELLIS\` if needed
   - Installs PyTorch 2.5.1 (CUDA 12.4) and the other dependencies (first run only; run `start.bat --reinstall` to force a reinstall)
   - Starts the Gradio app at http://localhost:7860

First run takes longer while packages and the TRELLIS weights download.

`start.bat` sets `ATTN_BACKEND=flash_attn` and `SPCONV_ALGO=native`. If flash-attn does not work on your GPU, install xformers (`pip install xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124`) and set `ATTN_BACKEND=xformers` before running `start.bat`.

## Manual start (optional)

```bat
py -3.10 -m venv venv
venv\Scripts\activate
git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git TRELLIS
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install --no-build-isolation -r requirements.txt
set ATTN_BACKEND=flash_attn
set SPCONV_ALGO=native
python app/main.py
```

## Project structure

```text
├── app/
│   ├── main.py                 # Gradio UI
│   └── backend/
│       ├── model.py            # Model loading (TRELLIS)
│       ├── processor.py        # Preprocess, generate, re-export
│       ├── exporter.py         # Z-up, mm scaling, decimation, quad OBJ
│       ├── texturing.py        # Texture bake modes (fast / quality / none)
│       ├── runtime.py          # GPU memory clean-up, stage timings
│       └── api.py              # Optional FastAPI backend
├── TRELLIS/                    # Cloned by start.bat (not committed)
├── start.bat                   # Windows launcher
├── requirements.txt
├── README.md
└── LICENSE
```

## Roadmap

### Alpha

- [x] Single-image TripoSR pipeline
- [x] Background removal
- [x] Multi-format export (GLB, OBJ, STL, PLY)
- [x] Windows launcher
- [x] Basic Gradio UI with preview

### Beta (current)

- [x] TRELLIS single-image (Detailed) path
- [x] Better quality controls (seed, sampling steps, guidance, simplify, texture size)
- [x] Model download on first use
- [x] Print-ready export: Z-up on the build plate, size in mm, export info
- [x] Target triangle count, optional quad OBJ, re-export without regenerating
- [ ] Mode selector: Fast / Detailed
- [x] Multi-image upload + TRELLIS multi-image conditioning (experimental)
- [ ] Low-VRAM options tuned for 12 GB cards

## Flatten base

Tick **Flatten base** (Print size) to slice the bottom **Cut height** (default 1 mm) off the STL/OBJ/PLY with trimesh `slice_plane(cap=True)` and close the opening with a flat face at Z = 0. The size is re-fitted so the target size stays exact, the quad OBJ is made from the flattened mesh, Re-export applies it too, and the GLB is unchanged. Only the parts of the model that cross the cut become flat, so pick a cut height a little larger than the unevenness of the bottom. The Export info box reports the result: if the cap cannot be built (or would leave holes in a watertight mesh) the base is left as it was with a warning; on a mesh that was not watertight to begin with, only closed outlines are capped and you are told to check the base in the slicer.

## Multi-image (experimental)

Choose **Input: Multiple images**, add 2-6 photos to the gallery and pick a **Multi-image mode**. Background removal runs on every photo and all processed inputs are shown. Everything after generation is the same as for one photo: texture bake, size in mm, Z-up, triangle target, quad OBJ and Re-export.

TRELLIS does this without a model trained for multi-view input (its README calls it a tuning-free algorithm), so it is still AI generation: better guided, not measured.

- **Stochastic** (default): each sampling step is conditioned on one photo in turn. Same speed and VRAM as one image. With more photos than sampling steps, some photos are skipped.
- **Multidiffusion**: every step averages the model's predictions for all photos. Usually more consistent, but the two sampling stages take roughly N times longer for N photos.

Tips:
- Photograph the same object from different sides (front, side, back, three-quarter views); do not move or reshape it between shots.
- Keep lighting, background and distance the same in every photo; a plain background helps background removal.
- Fill the frame similarly in each photo and avoid strong reflections.
- If the result looks like a blend of different objects, try fewer photos, Multidiffusion, or the best single photo.

## API (optional)

`uvicorn app.backend.api:app --port 8000`, then POST one image (`file`) or 1-6 images (repeated `files`) to `/generate` as multipart form data:

| Field | Default | Meaning |
|-------|---------|---------|
| `file` | – | One image (as before) |
| `files` | – | 1-6 images of the same object (repeat the field); combined with `file` if both are sent |
| `multi_image_mode` | `stochastic` | `stochastic` or `multidiffusion` (used with 2+ images) |
| `format` | `glb` | `glb`, `obj`, `stl` or `ply` |
| `remove_bg` | `true` | Remove the background |
| `target_size_mm` | `100` | Target size in mm, `0` = raw size (GLB is in metres) |
| `size_axis` | `longest` | `longest`, `x`, `y` or `z` (Z-up) |
| `target_faces` | `0` | Triangle target for STL/OBJ/PLY, `0` = off, otherwise 500 to 500,000 |
| `texture_mode` | `fast` | `fast`, `quality` or `none` |
| `flatten_base` | `false` | Cut the bottom off STL/OBJ/PLY and cap it flat at Z = 0 |
| `cut_height_mm` | `1.0` | Height cut off by `flatten_base` |

```bash
curl -F file=@photo.jpg -F format=stl -F target_size_mm=80 -F size_axis=z -o model.stl http://localhost:8000/generate
curl -F files=@front.jpg -F files=@side.jpg -F files=@back.jpg -F format=stl -o model.stl http://localhost:8000/generate
```

## Troubleshooting: a generation is very slow or seems stuck

Watch the console: every stage prints `[stage] name ...` when it starts and its time and peak VRAM when it ends, and a warning every 120 s while one is still running. The Export info box repeats the timings.

- On Windows a GPU that runs out of VRAM does not stop with an error: the NVIDIA driver spills into shared system memory and everything becomes many times slower. Task Manager > Performance > GPU shows "Shared GPU memory" rising when this happens.
- The usual culprit on 12 GB cards is **Texture bake: Quality**, which keeps about 4 GB of per-view buffers on the GPU for 2500 optimisation steps. Use **Fast** or **None**, or a smaller texture size.
- To get a quick "out of memory" error instead of a crawl, set *NVIDIA Control Panel > Manage 3D settings > CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* (globally or for the venv's `python.exe`).

## Notes

- TripoSR (alpha) is single-image only and relatively fast/low-VRAM.
- TRELLIS gives higher quality and supports multi-image input, but needs more VRAM and setup (CUDA extensions, Python 3.10 wheels).
- This is an open-source MIT project. Model weights are downloaded separately on first use.

## License

MIT. See [LICENSE](LICENSE).
