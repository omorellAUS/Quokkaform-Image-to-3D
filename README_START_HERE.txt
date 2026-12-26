QuokkaForm Images To Mesh Expert 1.0.0 (Beta) - START HERE
==========================================================

QuokkaForm turns photos or video into 3D meshes on your own Windows PC.
It opens in its own window (no browser).

QUICK START (3 steps)
---------------------
1. Unzip this file anywhere, e.g. Documents. Do not run it from inside the
   ZIP window. Keep the "QuokkaForm" folder together.
2. Open the "QuokkaForm" folder and double-click  QuokkaForm.cmd
   The first time, a setup window installs everything (see below) and asks
   whether to download the AI models now (about 4.4 GB, recommended: Yes).
   First setup takes about 10-30 minutes, depending on your internet.
3. The QuokkaForm window opens. Next time, just double-click QuokkaForm.cmd
   again; it opens straight away.

If you already have QuokkaForm installed, the ZIP uses the same
%LOCALAPPDATA%\QuokkaForm folder, so your Python runtime, packages and
downloaded models are reused and nothing big is downloaded again.

SYSTEM REQUIREMENTS
-------------------
- Windows 10 or 11, 64-bit
- NVIDIA graphics card with CUDA, RTX 3060 12 GB VRAM recommended
  (8 GB minimum). Compute capability 8.x or newer for flash-attn; on older
  NVIDIA cards QuokkaForm switches to PyTorch's built-in attention (sdpa)
  automatically, which is slower but gives the same result.
- Up-to-date NVIDIA driver, 551.61 or newer: https://www.nvidia.com/drivers
- 16 GB system RAM or more recommended (32 GB comfortable)
- About 15 GB free disk space (Python + packages about 8 GB, AI models
  about 4.4 GB, plus working room)
- Microsoft Edge WebView2 Runtime (already on Windows 11 and most Windows
  10 PCs). If it is missing, setup tells you; get the "Evergreen
  Bootstrapper" from https://developer.microsoft.com/microsoft-edge/webview2/
- Internet on the first run

You do NOT need to install Python, Git, the CUDA toolkit or Visual Studio.
Your own Python installation is not changed.

WHAT THE FIRST-RUN SETUP INSTALLS (for your user only, no admin rights)
---------------------------------------------------------------------
- Checks the NVIDIA GPU, driver and VRAM, system RAM, free disk space and
  WebView2, and tells you in plain words if something is missing or too old.
- A private Python 3.10.22 in %LOCALAPPDATA%\QuokkaForm\runtime
- PyTorch 2.5.1 with CUDA 12.4 (torch 2.5.1+cu124), flash-attn 2.7.1 and all
  other packages, pinned to tested versions
- Offers the AI model download into %LOCALAPPDATA%\QuokkaForm\models:
    TRELLIS-image-large          2,868 MB   (MIT)
    DINOv2 ViT-L/14 (registers)  1,161 MB   (Apache-2.0)
    BiRefNet lite                  214 MB   (MIT)
    SAM 2.1 Small                  176 MB   (Apache-2.0)
  Models are not inside this ZIP, so the download stays small.
  Later you can download or repair them in the app: Setup > Models >
  Download missing models.

AFTER SETUP
-----------
- Setup > System check in the app shows the GPU, driver, PyTorch/CUDA,
  Python, RAM, attention backend and free disk, with any problems.
- Repair or reinstall: double-click "QuokkaForm Setup.cmd".
- Windows SmartScreen may warn about downloaded files. If Windows blocks
  QuokkaForm.cmd, right-click the ZIP before unzipping > Properties >
  Unblock > OK, then unzip again.
- Logs: %LOCALAPPDATA%\QuokkaForm\logs
- Outputs: Documents\QuokkaForm\outputs

Textures and the colour 360 video need an extra CUDA part that is built
automatically only if the CUDA 12.x toolkit and Visual Studio 2022 Build
Tools are installed. Without them everything else still works (set Texture
bake to None). See INSTALL_WINDOWS.txt for details.

Full manual: README.md. Licences: LICENSE_AND_NOTICES.txt.
QuokkaForm is free for personal, research and evaluation use.
