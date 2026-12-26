"""QuokkaForm version (shown by the installer, the desktop window and the logs)."""
APP_NAME = "QuokkaForm"
VERSION = "2.0.1-beta"
NUMERIC_VERSION = "2.0.1"   # numeric (Inno Setup VersionInfoVersion)
EDITION = "Expert"
TAGLINE = "Images To Mesh"
APP_TITLE = f"{APP_NAME} {TAGLINE} {EDITION}"   # window title, Gradio title, installer name
SHORT_TITLE = f"{APP_NAME} {EDITION}"           # where space is tight
PUBLISHER = "Perth Resoles"


def _build() -> str:
    """Build id written by installer/build_zip.py (git commit + date); 'dev' when run from git."""
    import os
    try:
        with open(os.path.join(os.path.dirname(__file__), "BUILD.txt"), encoding="utf-8") as fh:
            return fh.read().strip() or "dev"
    except OSError:
        return "dev"


BUILD = _build()
