<p align="left"><img src="app/assets/quokkaform_logo.png" alt="QuokkaForm Images To Mesh Expert" height="110"></p>

# QuokkaForm – Images To Mesh

**QuokkaForm Images To Mesh Expert** (version 1.0.0, Expert edition)

QuokkaForm (formerly *Free Image-to-3D*) is a free, open-source, local image-to-3D tool. Upload a photo of a real object (or several photos of it from different sides, or a short walk-around video) and get a downloadable, printable mesh (GLB, OBJ, STL, PLY): background removal, then TRELLIS on your NVIDIA GPU, all on your own PC.

> Free to use, but some parts it depends on (nvdiffrast, the Inria gaussian rasteriser) are **non-commercial / research only**; see [LICENCE_FINDINGS.md](LICENCE_FINDINGS.md) before using it for paid work.

## What's new in the Expert edition (1.0.0)

- **Known scale** (Create tab and Batch, saved in History). Two modes:
  - **Measure object** (default): measure one side of the real object (**Height** by default, or width, depth or longest side) and enter it in mm.
  - **Turntable reference**: enter the turntable's diameter in mm. QuokkaForm finds the disc in the *original* photo with an OpenCV ellipse fit. The major axis is the diameter, which gives mm per pixel, and the object's height is corrected for the viewing angle (minor/major ratio). With several photos or video frames the median is used. This is an estimate (about ±5% on a clear photo); if no disc is found you are asked to measure the object instead.
  - Enter a **known height** together with the diameter and the known height sets the scale, with the turntable estimate as a cross-check. Both values are shown, with a warning if they differ by more than about 5%.
  - The real-world bounding box (width x depth x height in mm) is shown after every run.
- **Quality presets for multi-image** (TRELLIS multi-image conditioning, stochastic or multidiffusion): **Draft** (1 image), **Standard** (up to 3) and **High** (4-8). QuokkaForm automatically picks the sharpest, most varied views, and each one goes through background removal. Beyond about 8 views the gains are small. Multi-image mode is still **experimental** in TRELLIS.
- **Video input** (MP4/MOV, 10-15 s walking round the object):
  - frames are sampled and scored for sharpness (Laplacian variance), and blurry and near-duplicate frames are dropped;
  - evenly spread frames are picked for the preset and shown in a gallery where you can untick frames;
  - the chosen frames then go through the multi-image pipeline.
- **AI Cleanup** before generation, each step with its own on/off switch, a before/after preview, and applied automatically in Batch:
  - background removal (BiRefNet);
  - edge refinement and feathering;
  - shadow reduction (LAB);
  - auto brightness, contrast and white balance.
- **Turntable export**: an MP4 plus an optional GIF, with a choice of resolution, background colour and render mode (colour, normals or both). It is saved with the outputs and in History.
- **CAD quad OBJ for Fusion 360**:
  - target quad count with a slider from 200 to 20,000, a number box, and quick buttons for 1,000, 5,000 and 20,000;
  - the mesh is remeshed with Instant Meshes (BSD) into clean, evenly sized quads (100% quads in tests), and is watertight with no non-manifold or degenerate faces;
  - it is in mm (Known scale) and the Export info reports the quad ratio;
  - in Fusion 360, use *Insert Mesh* and then *Convert Mesh* (quad faceted / T-spline).
  - **Align quads to features** (on by default, *Feature angle* 30°): quad edges run along the sharp edges and creases, which are snapped exactly onto the original edges, and along the borders of flat faces, so CAD edges stay crisp after conversion;
  - **Group flat faces** (*Flatness angle* 5°): flat areas are found by region growing and saved as OBJ groups (`g` / `usemtl` flat_001 ..., curved areas curved_001 ..., with a small .mtl); **Adaptive density** makes bigger quads on flat faces and smaller ones on curved areas, still matching the target count. The region count is shown under the downloads with a preview coloured by group (model_quads_groups.glb);
  - **NURBS surfaces on rounded edges (.3dm)** (off by default): model_nurbs.3dm (rhino3dm / openNURBS, MIT) in mm, which Fusion 360 and Rhino open. Flat groups become planar trimmed faces; curved groups (fillets, rounded edges) become degree-3 NURBS surfaces fitted by least squares to the quad patch and the mesh. *NURBS fit tolerance* (default 0.2 mm) and *control-point spacing* (default 5 mm) set the density; Export info reports the max and RMS deviation from the mesh in mm and the largest gap between neighbouring faces. The faces are separate objects (rhino3dm cannot join them): in Fusion 360 use *Surface > Stitch* with a tolerance a little above the reported gap to get a closed body. Holes in flat faces are not cut (their outlines are added as curves), and patches that are not disc- or band-shaped are kept as mesh objects; on organic shapes expect mostly free-form NURBS patches.
- **Batch polish**:
  - queue a whole folder; **each subfolder can be one multi-image object**, and videos are jobs too;
  - an optional **per-job settings** table (scale, preset, cleanup, quads), where a blank cell uses the Create-tab setting;
  - progress, with the batch carrying on when a job fails;
  - an on-screen summary of what succeeded and what failed (with reasons), plus a **CSV report** in `outputs\batch_reports\`.

## Updating

Updating from 0.9.x: close QuokkaForm, then run **QuokkaForm-Setup-1.0.0.exe** over the installed version. You do not need to uninstall first. The Expert edition uses the same installer ID, the same install folder (`%LOCALAPPDATA%\Programs\QuokkaForm`) and the same data folder (`%LOCALAPPDATA%\QuokkaForm`), so the Python runtime (about 3.5 GB), packages and models are reused. Setup only checks them, which takes a few minutes. Settings, History and outputs are kept. There are no new packages: everything the Expert features use (OpenCV, imageio-ffmpeg, Instant Meshes, trimesh) is already in the 0.9.2 lock file. Portable ZIP users: extract `QuokkaForm-1.0.0-portable.zip` and start `QuokkaForm.cmd` (it reuses the same runtime).

## Screenshots

| Create | Select object & export settings |
|---|---|
| ![Create tab](docs/screenshots/create.png) | ![Select object and Mesh export](docs/screenshots/create_settings.png) |
| **Batch** | **History** |
| ![Batch tab](docs/screenshots/batch.png) | ![History tab](docs/screenshots/history.png) |

*(Placeholders: add the PNGs under `docs/screenshots/`.)*

**Current status: 1.0.0 Expert edition**  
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
- Automatic background removal and cropping with a choice of model (BiRefNet lite by default, BiRefNet full, IS-Net, or TRELLIS's own U2-Net) and **Clean up mask**, which removes the grey haze/sheets rembg can leave in openings such as an open mouth (see below)
- **Preview cutout** button: see exactly what TRELLIS will get before generating
- **Batch**: one model per photo for a list of photos or a whole folder, saved to the output history
- **Select object** (SAM 2): click to keep the object and remove e.g. the hand holding it, per photo, or let **Auto-select** find and remove the hand
- Optional **360° preview video** (turntable MP4, colour + normals) shown in the UI and downloadable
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
- TRELLIS controls: seed, sampling steps / guidance for both stages, simplify (0.5-0.98, default 0.95; lower keeps more faces/detail but is slower), texture size
- Texture bake: **Fast** (default, one pass, seconds), **Quality** (TRELLIS optimisation, slower, about 4 GB more VRAM) or **None** (untextured GLB, fastest; STL printing does not use texture)
- Per-stage timings and peak VRAM in the console and the Export info box; the UI shows which stage is running
- Windows launcher (`start.bat`) that sets up a virtual environment and dependencies on first run
- **Output history**: every run saved to `Documents\QuokkaForm\outputs\<date>_<time>_<name>\` (photos, cut-outs, all exports, video, settings, log) and browsable in the **History** tab
- **Remembered settings** (with **Reset settings to defaults**), plain-language error messages and a **System check** / **Models** download page (**Setup** tab, or `start.bat --download-models`)
- The 360° video adapts to the free VRAM and time limit, so it cannot make a generation hang

## Install (Windows app)

Download **QuokkaForm-Setup-1.0.0.exe** (or the portable ZIP) and run it. No Python, Git, CUDA toolkit or admin rights needed: it installs per user to `%LOCALAPPDATA%\Programs\QuokkaForm`, sets up its own Python 3.10 and packages on first run (10-30 min) and opens QuokkaForm in its **own window** (no browser, no console). Full steps, where files live and repair: [INSTALL_WINDOWS.txt](INSTALL_WINDOWS.txt).

- Windows SmartScreen may warn because the installer is not code-signed: click **More info > Run anyway**.
- Needs an NVIDIA GPU (12 GB+ VRAM recommended, 8 GB minimum), driver 551.61+, about 15 GB free, and the Microsoft Edge WebView2 Runtime (on Windows 11 already; the installer offers it).
- Data: models in `%LOCALAPPDATA%\QuokkaForm\models` (models already in the old Hugging Face / torch / `.u2net` caches are reused), logs in `%LOCALAPPDATA%\QuokkaForm\logs`, settings in `%APPDATA%\QuokkaForm`, outputs in `Documents\QuokkaForm\outputs`. Uninstalling keeps models, settings and outputs unless you tick them.
- **Free, non-commercial**: nvdiffrast and diff-gaussian-rasterization are research / non-commercial only, see [LICENCE_FINDINGS.md](LICENCE_FINDINGS.md).

## Requirements (developer setup with start.bat)

- Windows 10 / 11 (primary target)
- **Python 3.10 only** (64-bit, add to PATH during install). The prebuilt flash-attn and kaolin wheels used here are `cp310`, built for PyTorch 2.5.1 + CUDA 12.4.
- NVIDIA GPU with CUDA (RTX 3060 12 GB tested; TRELLIS officially recommends 16 GB)
- CUDA 12.4 toolkit and Visual Studio 2022 C++ Build Tools (needed to build nvdiffrast and diff-gaussian-rasterization on first install)
- Git (to clone TRELLIS)

## Quick start (developer, Windows)

1. Install Python 3.10 from [python.org](https://www.python.org/downloads/) and check **Add python.exe to PATH**.
2. Download or clone this repo (`git clone https://github.com/omorellAUS/Image-to-3D_Meshtastic.git`; the repository keeps its old name) and open the folder.
3. Double-click `start.bat` (the window title and banner say *QuokkaForm Images To Mesh Expert*).
   - It creates a Python 3.10 virtual environment
   - Clones TRELLIS into `TRELLIS\` if needed
   - Installs PyTorch 2.5.1 (CUDA 12.4) and the other dependencies (first run only; run `start.bat --reinstall` to force a reinstall)
   - Starts QuokkaForm in your browser at http://127.0.0.1:7860 (local only; set `IMG3D_HOST=0.0.0.0` to reach it from other PCs on your network). `start.bat --desktop` opens the QuokkaForm window instead, like the installed app.

First run takes longer while packages download. Then download the models (about 4.3 GB) **before** the first generation, so it does not sit silently for many minutes:

```bat
start.bat --download-models
```

or, in the app, **Setup > Models > Download missing models** (with progress). If models are missing, a banner at the top of the app says so.

## Building the installer

On a Windows PC with the dev setup above (its `venv` with torch is used to build one wheel):

```bat
powershell -ExecutionPolicy Bypass -File installer\build_zip.ps1
powershell -ExecutionPolicy Bypass -File installer\build_zip.ps1 -Installer
```

The first makes `dist\QuokkaForm\` and `dist\QuokkaForm-<version>-portable.zip` (about 16 MB: the app, TRELLIS and FlexiCubes at pinned commits, `uv.exe`, the lock file and setup scripts; packages download on the user's PC). `-Installer` also compiles `installer\Output\QuokkaForm-Setup-<version>.exe` with [Inno Setup 6](https://jrsoftware.org/isdl.php) (or open `installer\QuokkaForm.iss` in Inno Setup and use Build > Compile after building the folder). `installer/build_zip.py` runs on Linux too. Version and publisher: `app/version.py` and the `#define`s at the top of the `.iss` (a test checks they match).

- `installer\build_wheels.ps1` (optional, needs CUDA 12.4 + VS 2022 Build Tools) prebuilds nvdiffrast and diff-gaussian-rasterization into `installer\wheels\`; the next build bundles them so users never compile. Without it, setup downloads a SHA-256-pinned prebuilt nvdiffrast wheel and builds diff-gaussian-rasterization if the tools are present.
- `python installer/build_zip.py --relock` regenerates `installer/requirements-lock-win.txt` from `installer/requirements-win.in` (needs uv).
- The installer is not code-signed, so SmartScreen shows "More info > Run anyway".

## Models (download up front)

| Model | Used for | Licence | Download | Stored in |
|-------|----------|---------|----------|-----------|
| TRELLIS-image-large (Microsoft) | 3D generation | MIT | ~2.8 GB | Hugging Face cache (`%USERPROFILE%\.cache\huggingface`, or `HF_HOME`; installed app: `%LOCALAPPDATA%\QuokkaForm\models`) |
| DINOv2 ViT-L/14 with registers (Meta) | Image encoder inside TRELLIS | Apache-2.0 | ~1.2 GB | torch hub cache (`%USERPROFILE%\.cache\torch\hub`, or `TORCH_HOME`) |
| BiRefNet lite | Background removal (default) | MIT | ~214 MB | `%USERPROFILE%\.u2net` (or `U2NET_HOME`) |
| SAM 2.1 Small (Meta) | Select object / Auto-select | Apache-2.0 | ~176 MB | Hugging Face cache |

- `start.bat --download-models` downloads whatever is missing, shows progress and the size of each model, then exits (add `--no-pause` for installers; the exit code is 0 when everything is there, 1 if a download failed).
- `python -m app.download_models --check` only reports (exit code 1 if anything is missing); `--only trellis,sam2` limits it to some models.
- Downloads are written under a temporary name and renamed when complete, so an interrupted download never looks finished: just run it again, finished files are kept.
- Other background models (BiRefNet full, IS-Net, U2-Net) still download the first time you choose them.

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
│   ├── desktop.py              # QuokkaForm window (pywebview / WebView2), installed-app entry point
│   ├── version.py              # App name, version, publisher
│   ├── stubs/kaolin/           # Tiny stand-in for the one kaolin function TRELLIS uses
│   ├── ui_theme.py             # QuokkaForm theme, CSS, logo header, favicon
│   ├── assets/                 # Logo, icon (.ico + PNG sizes)
│   ├── download_models.py      # Model preload: python -m app.download_models
│   ├── selection_ui.py         # Select-object editor callbacks
│   └── backend/
│       ├── model.py            # Model loading (TRELLIS)
│       ├── background.py       # Background models, mask clean-up, TRELLIS framing
│       ├── selection.py        # Select object: SAM 2 clicks -> mask, auto-select
│       ├── processor.py        # Preprocess, preview, generate, re-export
│       ├── exporter.py         # Z-up, mm scaling, decimation, quad OBJ
│       ├── texturing.py        # Texture bake modes (fast / quality / none)
│       ├── runtime.py          # GPU memory clean-up, stage timings
│       ├── errors.py           # Plain-language error messages
│       ├── batch.py            # Batch mode: queue, object folders, per-job settings, CSV report
│       ├── scale.py            # Known scale: measure object / turntable reference (ellipse fit)
│       ├── views.py            # Quality presets, sharp + diverse view picking
│       ├── video_frames.py     # Video input: frame sampling, blur / duplicate filter
│       ├── cleanup.py          # AI Cleanup: colour, shadows, edge feathering
│       ├── cad_quads.py        # CAD quad OBJ (Instant Meshes, watertight all-quad)
│       ├── cad_features.py     # feature-aligned quad patches, flat-face groups
│       ├── cad_nurbs.py        # NURBS / planar faces, .3dm (rhino3dm)
│       ├── history.py          # Output history: run folders, listing, loading
│       ├── jobs.py             # One generation + its history folder (Create tab and Batch)
│       ├── settings_store.py   # Remembered settings (JSON in the user config dir)
│       ├── envcheck.py         # Startup system check (GPU, driver, RAM, disk)
│       ├── paths.py            # Per-user data / models / logs folders, old cache reuse
│       ├── instance.py         # Port choice, "is QuokkaForm already running?"
│       └── api.py              # Optional FastAPI backend
├── TRELLIS/                    # Cloned by start.bat (not committed)
├── installer/                  # Setup script, lock file, build_zip, Inno Setup .iss
├── QuokkaForm.cmd              # Portable launcher (first-run setup, then the window)
├── QuokkaForm Setup.cmd        # Repair / reinstall the runtime
├── start.bat                   # Developer launcher (browser; --desktop for the window)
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

## Background removal and mask clean-up

TRELLIS needs the object cut out: the cut-out is cropped to 518 × 518 and placed **on black**. That black background is normal and is not what spoils results. What spoils them is a wrong mask: rembg's U2-Net (TRELLIS's built-in default) often leaves a half-transparent grey haze, or keeps the backdrop entirely, inside openings such as the open mouth of a jaw. After compositing on black that looks like a grey sheet, and TRELLIS builds a surface there and samples its colour into the texture.

Settings (accordion **Background removal**):

| Model | Download (first use) | CPU time per photo | Notes |
|-------|----------------------|--------------------|-------|
| BiRefNet lite (default) | ~220 MB | ~10 s | Clean masks on all test photos (white and grey backdrops) |
| BiRefNet full | ~970 MB | ~15-20 s | Slightly finer edges, slowest |
| IS-Net general | ~180 MB | < 1 s | Good on white backdrops, can keep a grey backdrop inside openings |
| U2-Net | ~180 MB | < 1 s | What the app used before; leaves haze in openings |

Models are downloaded once to `%USERPROFILE%\.u2net` (or `U2NET_HOME`) and run on the CPU with onnxruntime. BiRefNet needs about 6-7 GB of system RAM while it runs (U2-Net / IS-Net about 1.5 GB); the app releases the model again before TRELLIS starts, so it reloads (a few seconds) on the next generation. If your PC has 16 GB of RAM or less and runs out of memory, use IS-Net or U2-Net with Clean up mask.

- **Clean up mask** (on by default): mask values below 50 % become fully transparent, the rest fully opaque, with a slight feather on the edge. This alone removes the grey haze.
- **Remove enclosed background** (on by default): areas inside the object that are large (at least 1 % of the object), smooth, close to the backdrop colour (sampled along the photo's border, which also handles a backdrop with a gradient) and not connected to the outside are made transparent. **Background colour tolerance** (default 30) sets how close is close. Teeth and other small or detailed light parts are kept; if a large, plain part of your object has exactly the backdrop's colour, switch this off.
- Neither applies to a PNG that already has a transparent background: its alpha is used as is.
- **Preview cutout** shows the processed image(s) and what the clean-up did, without running TRELLIS (works for single and multiple images).

## Select object (SAM 2)

When automatic background removal keeps something that is not part of the object, typically the **hand holding it**, open **Select object (click to keep / remove, SAM 2)**:

1. Upload the photo(s). The editor shows them; with several photos pick one in **Photo**. If the list ever stays empty after an upload, press **Refresh photo list**. With more than 6 photos all are listed with a warning, but Generate refuses them: clear the gallery (x) and upload your best 6 (selections are kept for photos you upload again).
2. With **Keep (+)** click once on the object. The mask appears at once (kept area normal with a blue outline, the rest dimmed).
3. Switch to **Remove (−)** and click the hand (or whatever should go). Add points only where the mask is wrong; many points can make it worse (Undo helps). **Box (2 clicks)** draws a box around the object as an extra hint.
4. **Undo** removes the last click, **Clear** returns that photo to automatic removal.
5. **Preview cutout** / **Generate 3D** use the selection for that photo (Clean up mask still applies); photos without clicks use automatic removal. Selections stay with their photo when you add or reorder photos.

The model is SAM 2.1 Hiera-Small from Meta (Apache-2.0), ~176 MB, downloaded on first use into the Hugging Face cache. It runs on the GPU (well under 1 GB VRAM; set `IMG3D_SAM_DEVICE=cpu` to force the CPU, ~4 s per photo, then under 1 s per click) and is unloaded before TRELLIS starts. Where a finger covers the object, the cut-out has a notch there and TRELLIS has to guess that part; hold the object by an edge you do not care about, or take one more photo from another side.

API: send `selections` as JSON, one entry per image in upload order (`null` = automatic), points in original-image pixels with label 1 = keep, 0 = remove: `[{"points": [[150, 140, 1], [60, 300, 0]]}, null]`, optionally `"box": [x0, y0, x1, y1]`.

### Auto-select (no clicks)

Tick **Auto-select the object (remove hand / sleeve)** in the same accordion (remembered like the other settings). For every photo **without clicks**, Preview cutout, Generate and Batch then:

1. run the automatic background removal as usual (BiRefNet);
2. look in that cut-out for a **hand**: skin-coloured parts that come in from the photo edge, plus other parts reaching the edge (sleeve, arm) or a second separate object;
3. if found, place Keep points on the object, Remove points on the hand / sleeve and a box around the object, and let SAM 2 cut the object out;
4. if nothing needs removing, or SAM's cut does not look like the object found in step 2, keep the automatic cut-out. The Export info line says which happened (`auto-selected (hand/skin removed ...)` or `auto-select: nothing to remove found ...`).

**Auto-select this photo** does the same for the photo in the editor and shows the points and box, which you can then fix like a manual selection (more clicks, Undo, Clear).

Tested on the four shoe-last photos used for Select object (object held in a hand, outdoors). Share of the last kept / share of the hand kept, against a colour-based reference mask:

| Photo | Automatic (BiRefNet) | Auto-select | Manual clicks (3 keep + 3 remove) |
|---|---|---|---|
| last 1 | 100 % / 100 % | 98.5 % / 0.0 % | 98.3 % / 0.0 % |
| last 2 | 100 % / 100 % | 99.4 % / 1.5 % | 99.1 % / 1.6 % |
| last 3 | 100 % / 100 % | 99.2 % / 0.2 % | 99.2 % / 0.2 % |
| last 4 | 100 % / 100 % | 99.4 % / 0.0 % | 98.8 % / 0.0 % |

Seven more hand-held last photos were also cut correctly (checked by eye). On photos without a hand (a chair, figures, product renders, transparent PNGs) auto-select changes nothing. Limits: a skin-coloured, beige or bone-coloured object held in a hand may not be separated (then automatic removal is used); with several objects in one photo it keeps the biggest one; a very dark or gloved hand is not recognised as a hand (but a sleeve or arm reaching the edge still is). Cost: one SAM 2 run per photo (under a second on the GPU, ~10 s on a CPU).

API: `auto_select=true` (form field) does the same for images without `selections`.

## 360° preview video

Tick **Render 360° preview video** (off by default) to get a turntable MP4 (one rotation, 512 px per view, TRELLIS `render_utils.render_video` camera path) in the UI and as a download. **Video length (s)** sets the length, 4-15 s, default 12 s. Longer videos spin slower instead of rendering more frames: 10 frames per second of video, at most 120 (12 s = 120 frames at 10 fps, 4 s = 60 frames at 15 fps, 15 s = 120 frames at 8 fps). With Texture bake Fast or Quality the video shows the colour Gaussians and the mesh normals side by side (1024 × 512); with **None** the Gaussians are not decoded (that is what makes None fast), so the video shows mesh normals only (512 × 512). Re-export does not change the video.

**The meshes always come first.** The video is rendered after the GLB/OBJ/STL/PLY are exported: the downloads appear while the Export info box says *360° preview video: rendering ...*, and the video follows. Whatever happens to the video, the model is never lost.

**VRAM / time guard** (on Windows a full GPU does not fail, it spills into shared memory and crawls; a 402 s run was seen at high settings before this guard):

1. After decoding, the decoded mesh and Gaussians are moved to system RAM, so they hold no VRAM during hole filling and texture baking. Before the video, everything from the run is freed and the CUDA cache emptied, so only the cached TRELLIS models are on the GPU; if less than 2.5 GB is then free, those models are moved to system RAM for the video too (they move back at the next generation, a few seconds), and if VRAM is still short the video is reduced (half the frames at 384 px, or normals only at 256 px below 1 GB free; the length stays the same).
2. Two test frames are rendered and timed. If the video would not finish within the time limit (90 s, `IMG3D_VIDEO_TIMEOUT` changes it), it is reduced further (fewer frames, 384 or 256 px, normals only); if even the smallest version would not fit, it is skipped straight away.
3. Frames are rendered in small chunks (at most 10 frames or about 2 s each, sized from the latest measured speed) with the cache emptied in between, and the clock is checked after every chunk: the video is abandoned as soon as it passes the limit or is projected to. A single GPU call cannot be interrupted, so the limit can be exceeded by at most one chunk (about 2 s).

Any of this is reported as a *Note* in the Export info box.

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
| `bg_model` | `birefnet-general-lite` | `birefnet-general-lite`, `birefnet-general`, `isnet-general-use` or `u2net` |
| `clean_mask` | `true` | Threshold the soft mask (removes grey haze) |
| `remove_enclosed` | `true` | Also clear enclosed backdrop-coloured areas |
| `bg_tolerance` | `30` | Colour tolerance for `remove_enclosed`, 0-100 |
| `selections` | – | Select object (SAM 2): JSON list, one entry per image (see above) |
| `auto_select` | false | Auto-select: remove a hand / sleeve with SAM 2 for images without `selections` |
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

Watch the console: every stage prints `[stage] name ...` when it starts and its time and peak VRAM when it ends, and a warning every 120 s while one is still running. The warning fits the stage: for CPU stages (background removal, model downloads, exports) it says so; for GPU stages it reports the free VRAM and only suggests a VRAM spill when the GPU is nearly full. The Export info box repeats the timings.

- On Windows a GPU that runs out of VRAM does not stop with an error: the NVIDIA driver spills into shared system memory and everything becomes many times slower. Task Manager > Performance > GPU shows "Shared GPU memory" rising when this happens.
- The usual culprit on 12 GB cards is **Texture bake: Quality**, which keeps about 4 GB of per-view buffers on the GPU for 2500 optimisation steps. Use **Fast** or **None**, or a smaller texture size.
- To get a quick "out of memory" error instead of a crawl, set *NVIDIA Control Panel > Manage 3D settings > CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* (globally or for the venv's `python.exe`).

## Batch mode

The **Batch** tab makes one model per photo for many photos:

1. Add photos (drag several files in) and/or type a **folder** (tick **Include subfolders** to go deeper). JPG, PNG, WEBP, BMP and TIFF are used; uploads come first, then the folder's photos by name; at most 500.
2. Set everything on the **Create** tab as for a single photo (background, **Auto-select**, generation, size, export, 360° video, outputs folder). Batch uses those settings; Select-object clicks are not used (tick Auto-select to remove hands automatically).
3. **Start batch**. The table shows each photo's status (queued / running / done / failed / cancelled / skipped), time, run folder and, for failures, the same plain-language message as the Create tab. A failing photo (unreadable file, too small, out of memory, ...) does not stop the batch.
4. **Cancel batch** stops the photo being worked on at its next step (a TRELLIS sampling stage that is already running finishes first, up to about a minute; a 360° video stops within a couple of seconds and the 3D files of that photo are kept) and skips the rest.

Every photo is saved like a normal run (its own folder, `"kind": "batch"` in settings.json) and shows up in **History**. Between photos the app frees the GPU memory it does not need (SAM 2, the background model, CUDA cache); TRELLIS stays loaded so the next photo starts at once. While a batch runs, Generate on the Create tab is refused (one GPU job at a time). Closing the browser does not stop a batch: open the page again, go to Batch and press **Show progress**.

## Output history

Every run is saved automatically (untick **Save every run to the outputs folder** under *Outputs folder and run name* to stop that) to

`Documents\QuokkaForm\outputs\<date>_<time>_<name>\`

Runs saved by the earlier *Image-to-3D* version in `Documents\Image-to-3D\outputs` are not moved; while QuokkaForm uses its default outputs folder, the History tab lists them too (newest first, mixed in with the new ones).

(the real Windows Documents folder, also when OneDrive has moved it; change it with **Outputs folder** or `IMG3D_OUTPUT_DIR`). `<name>` is the optional **Run name** (batch mode uses the file name). Each folder holds:

- `input_1.png` ... the photo(s) as uploaded, `processed_1.png` ... what TRELLIS got, `thumb.png`
- `model.glb`, `model.obj` (+ material files), `model.stl`, `model.ply`, `model_quads.obj` + `model_quads.mtl` and `model_quads_groups.glb` (if asked for), `model_nurbs.3dm` (if asked for), `raw.glb` (the raw TRELLIS mesh, so Re-export works later)
- `turntable.mp4` (if the 360° video was rendered)
- `settings.json` (every setting, status ok / failed / cancelled, the error if any) and `log.txt` (the Export info text and the console output of that run)

Failed and cancelled runs are kept too (inputs, settings and the error). **Re-export** writes into a `reexport_<time>` subfolder of the run it came from.

The **History** tab lists the runs newest first with a thumbnail, name, date and status. Click one to see its folder and files; **Open folder** opens it in Explorer, **Load into viewer** puts its 3D preview, downloads, video and export info back on the Create tab (and Re-export then works on it).

## Remembered settings

The app remembers the settings you last used (generation, background removal, export including Flatten base and cut height, target size in mm, triangle count, quad mesh, 360° video on/off and its length, auto-select, outputs folder) and loads them every time the page opens. They are saved when you press **Generate 3D**, **Re-export**, **Preview cutout** or **Start batch**, to `%APPDATA%\QuokkaForm\settings.json` on Windows (`~/.quokkaform/settings.json` elsewhere; `IMG3D_CONFIG_DIR` changes the folder). If that file does not exist yet, the settings saved by the earlier *Image-to-3D* version (`%APPDATA%\Image-to-3D\settings.json`) are loaded instead, and the next save writes the new file (the old one is left untouched). **Reset settings to defaults** (under the Generate button) puts everything back. A damaged or hand-edited file never stops the app: invalid entries fall back to their defaults.

## Error messages and the system check

Errors are shown in plain language with what to do next (the full technical traceback still goes to the console window):

| Problem | What the app tells you |
|---------|------------------------|
| GPU out of memory | Which settings to lower, based on what you used (Texture bake Fast/None, Texture size 1024/512, untick the 360° video, fewer photos / Stochastic), and to close other GPU programs |
| No NVIDIA GPU / CUDA not available / CPU-only PyTorch | That an NVIDIA card with a current driver is needed, or to run `start.bat --reinstall` |
| Driver too old | Install NVIDIA driver 551.61 or newer (CUDA 12.4) |
| GPU too old for flash-attn | Set `ATTN_BACKEND=xformers` |
| Model download failed or was interrupted | Check the connection and retry (finished files are kept), or run `start.bat --download-models` |
| Damaged model file | Repair with `start.bat --download-models` |
| Bad image (not an image, under 64 px, nothing left after background removal) | Use a normal JPG/PNG, try another background model or Select object |
| System RAM or disk full | What to close / free |

At startup the app checks the PC (GPU, VRAM, NVIDIA driver, PyTorch/CUDA build, Python, RAM, free disk for the models) and prints the result in the console (`[env]` lines). The **Setup** tab shows it (**System check**, with a button to run it again), and if something stops generation from working at all (no GPU, CPU-only PyTorch, driver too old) a red banner at the top says so straight away.

## Notes

- TripoSR (alpha) is single-image only and relatively fast/low-VRAM.
- TRELLIS gives higher quality and supports multi-image input, but needs more VRAM and setup (CUDA extensions, Python 3.10 wheels).
- QuokkaForm is an open-source MIT project (the GitHub repository and the Python package `app` keep their old names). Model weights are downloaded separately on first use.

## License

QuokkaForm's own code is MIT. See [LICENSE](LICENSE). It is distributed free and **non-commercial** because nvdiffrast and diff-gaussian-rasterization are; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [LICENCE_FINDINGS.md](LICENCE_FINDINGS.md).
