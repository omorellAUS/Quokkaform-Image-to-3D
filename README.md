# Free Image-to-3D

Open-source local image-to-3D tool. Upload a photo (or later multiple photos) and get a downloadable mesh (GLB, OBJ, STL, PLY).

**Current status: Beta (v0.2)**  
Single-image mode now uses TRELLIS (`microsoft/TRELLIS-image-large`) on an NVIDIA CUDA GPU. The alpha used TripoSR. Multi-image mode is planned.

## Modes

| Mode | Model | What it does | VRAM | Speed | Quality | Status |
|------|-------|--------------|------|-------|---------|--------|
| Single image – Fast | TripoSR | One photo → mesh | Low (~6 GB) | Fast | Good for quick results | Alpha (replaced by TRELLIS in the beta) |
| Single image – Detailed | TRELLIS (`TRELLIS-image-large`) | One photo → higher-quality textured mesh | ~12 GB+ | Medium | Better geometry | **Working (Beta)** |
| Multi-image | TRELLIS multi-view | Several photos of the same object → more accurate shape | Higher | Slower | Best shape accuracy | Planned |

## Features (Beta)

- Upload a single image (or a PNG with a transparent background)
- Automatic background removal and cropping (TRELLIS preprocessing, rembg)
- Generate a textured 3D mesh with TRELLIS on the GPU
- In-browser 3D preview
- Download GLB / OBJ / STL / PLY
- Print-ready export: STL/OBJ/PLY are Z-up and sit on the build plate (lowest point at Z = 0, centred in X/Y)
- Real-world size: scale to a target size in mm (longest side, width X, depth Y or height Z; default 100 mm). STL/OBJ/PLY are in millimetres; GLB stays in metres (glTF standard), so 100 mm is 0.1 units
- Export info: final X × Y × Z size in mm and triangle counts
- Target triangle count for STL/OBJ/PLY (quadric decimation); the GLB keeps its texture and the Simplify level
- Optional quad-mesh OBJ (Instant Meshes) with a target quad count, for sculpting / retopology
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
- [ ] Multi-image upload + TRELLIS multi-view
- [ ] Low-VRAM options tuned for 12 GB cards

## API (optional)

`uvicorn app.backend.api:app --port 8000`, then POST an image to `/generate` as multipart form data:

| Field | Default | Meaning |
|-------|---------|---------|
| `file` | required | Image |
| `format` | `glb` | `glb`, `obj`, `stl` or `ply` |
| `remove_bg` | `true` | Remove the background |
| `target_size_mm` | `100` | Target size in mm, `0` = raw size (GLB is in metres) |
| `size_axis` | `longest` | `longest`, `x`, `y` or `z` (Z-up) |
| `target_faces` | `0` | Triangle target for STL/OBJ/PLY, `0` = off, otherwise 500 to 500,000 |
| `texture_mode` | `fast` | `fast`, `quality` or `none` |

```bash
curl -F file=@photo.jpg -F format=stl -F target_size_mm=80 -F size_axis=z -o model.stl http://localhost:8000/generate
```

## Troubleshooting: a generation is very slow or seems stuck

Watch the console: every stage prints `[stage] name ...` when it starts and its time and peak VRAM when it ends, and a warning every 120 s while one is still running. The Export info box repeats the timings.

- On Windows a GPU that runs out of VRAM does not stop with an error: the NVIDIA driver spills into shared system memory and everything becomes many times slower. Task Manager > Performance > GPU shows "Shared GPU memory" rising when this happens.
- The usual culprit on 12 GB cards is **Texture bake: Quality**, which keeps about 4 GB of per-view buffers on the GPU for 2500 optimisation steps. Use **Fast** or **None**, or a smaller texture size.
- To get a quick "out of memory" error instead of a crawl, set *NVIDIA Control Panel > Manage 3D settings > CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* (globally or for the venv's `python.exe`).

## Notes

- TripoSR (alpha) is single-image only and relatively fast/low-VRAM.
- TRELLIS gives higher quality and supports multi-view, but needs more VRAM and setup (CUDA extensions, Python 3.10 wheels).
- This is an open-source MIT project. Model weights are downloaded separately on first use.

## License

MIT. See [LICENSE](LICENSE).
