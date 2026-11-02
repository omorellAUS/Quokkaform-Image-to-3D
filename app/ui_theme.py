"""QuokkaForm look: Gradio theme, CSS, logo header and favicon.

Only appearance lives here (no behaviour, no element ids used by tests).
Fonts: Poppins if installed, else the system UI font; nothing is
downloaded (the Gradio themes would otherwise fetch Google Fonts).
"""
import base64
from pathlib import Path

import gradio as gr

ASSETS = Path(__file__).resolve().parent / "assets"
from app.version import APP_NAME, APP_TITLE, EDITION, TAGLINE  # noqa: E402

TITLE = APP_TITLE  # "QuokkaForm Images To Mesh Expert"
FAVICON = str(ASSETS / "quokkaform.ico")
LOGO_HEADER = ASSETS / "quokkaform_logo_header.png"  # trimmed, 220 px high (crisp at 2x)
DESCRIPTION = ("Turn a photo of a real object (several photos of it from different sides, or a short walk-around video) into a "
               "downloadable, printable 3D mesh: background removal, then TRELLIS on your NVIDIA GPU.")

# Brand colours (sampled from the logo)
BROWN = "#965c28"
BROWN_DARK = "#7a4a20"
GOLD = "#e2a01e"
BANNER_TOP = "#d9bf9a"
BANNER_BOTTOM = "#cfae84"
BANNER_TEXT = "#5a3b1e"

_brown = gr.themes.Color(
    name="quokka_brown",
    c50="#faf5ee", c100="#f2e6d4", c200="#e6cfae", c300="#d9bf9a", c400="#c39463",
    c500=BROWN, c600="#874f22", c700=BROWN_DARK, c800="#5a3b1e", c900="#432c17", c950="#2c1d0f",
)
_FONT = ["Poppins", "Segoe UI", "system-ui", "-apple-system", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]
_MONO = ["Consolas", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"]

_CLOUDS = ("radial-gradient(ellipse at 12% 8%, #f4f5f6 0%, rgba(244,245,246,0) 45%), "
           "radial-gradient(ellipse at 85% 18%, #e3e5e8 0%, rgba(227,229,232,0) 50%), "
           "radial-gradient(ellipse at 30% 75%, #f4f5f6 0%, rgba(244,245,246,0) 55%), "
           "radial-gradient(ellipse at 90% 90%, #e3e5e8 0%, rgba(227,229,232,0) 45%), "
           "#eceef0")

THEME = gr.themes.Soft(
    primary_hue=_brown, secondary_hue=_brown, neutral_hue="gray",
    font=_FONT, font_mono=_MONO, radius_size="md",
).set(
    body_background_fill=_CLOUDS,
    body_background_fill_dark=_CLOUDS,
    body_text_color="#2b2b2b",
    background_fill_primary="#ffffff",
    background_fill_secondary="#fbfaf8",
    block_background_fill="#ffffff",
    block_border_color="#dcdfe3",
    block_border_width="1px",
    block_shadow="0 1px 3px rgba(40, 30, 20, 0.08)",
    block_radius="10px",
    panel_background_fill="#fbfaf8",
    panel_border_color="#dcdfe3",
    block_label_text_color=BANNER_TEXT,
    block_label_background_fill="#f3eee7",
    block_title_background_fill="#f3eee7",
    block_label_border_color="#e4dccf",
    block_title_text_color=BANNER_TEXT,
    block_title_text_weight="600",
    button_primary_background_fill=f"linear-gradient(180deg, #a5672f, {BROWN})",
    button_primary_background_fill_hover=f"linear-gradient(180deg, {BROWN}, {BROWN_DARK})",
    button_primary_text_color="#ffffff",
    button_primary_border_color=BROWN_DARK,
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f6efe5",
    button_secondary_border_color="#d6c3a8",
    button_secondary_text_color=BANNER_TEXT,
    slider_color=BROWN,
    checkbox_background_color_selected=BROWN,
    checkbox_border_color_selected=BROWN,
    color_accent=BROWN,
    color_accent_soft="#f2e6d4",
    input_border_color_focus=GOLD,
    link_text_color=BROWN,
    link_text_color_hover=BROWN_DARK,
)

_BANNER = f"""
    background: linear-gradient(180deg, {BANNER_TOP} 0%, {BANNER_BOTTOM} 100%) !important;
    color: {BANNER_TEXT} !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 3px rgba(90, 59, 30, 0.25);
    border: 1px solid #c4a175 !important;
"""

CSS = f"""
/* ---- page ---- */
body, gradio-app, .gradio-container {{ background: {_CLOUDS} !important; background-attachment: fixed !important; }}
.gradio-container {{ max-width: 1400px !important; }}

/* ---- header ---- */
#qf-header {{ background: #ffffff; border: 1px solid #dcdfe3; border-radius: 12px;
             box-shadow: 0 2px 8px rgba(40, 30, 20, 0.08); padding: 10px 18px !important; }}
#qf-header .qf-logo {{ display: block; height: 110px; width: auto; max-width: 100%;
                      image-rendering: auto; margin: 0; }}
#qf-header .qf-desc {{ margin: 4px 0 2px 4px; color: #4a4f55; font-size: 0.98rem; }}

/* ---- section banners: accordion headers ---- */
.gradio-container .label-wrap {{ {_BANNER} padding: 8px 12px !important; margin-bottom: 4px; }}
.gradio-container .label-wrap span {{ color: {BANNER_TEXT} !important; font-weight: 600 !important; }}
.gradio-container .label-wrap .icon {{ color: {BANNER_TEXT} !important; }}

/* ---- section banners: block labels of the main input groups ---- */
.qf-banner > label > span[data-testid="block-info"],
.qf-banner > span[data-testid="block-info"],
.qf-banner > div > span[data-testid="block-info"] {{ {_BANNER} display: inline-block; padding: 4px 12px; }}
.qf-banner > label[data-testid="block-label"],
.qf-banner > div > label[data-testid="block-label"] {{ {_BANNER} }}
.qf-banner label[data-testid="block-label"] svg {{ color: {BANNER_TEXT}; }}

/* ---- section titles (Outputs, Batch, History, Setup) ---- */
.block.qf-section-title {{ {_BANNER} padding: 8px 14px !important; }}
.prose.qf-section-title {{ background: none !important; border: 0 !important; box-shadow: none !important;
                          padding: 0 !important; }}
.qf-section-title p {{ margin: 0 !important; color: {BANNER_TEXT} !important; font-weight: 600;
                       font-size: 1.02rem; }}

/* ---- panels ---- */
.gradio-container .block {{ border-radius: 10px; }}
.gradio-container .gradio-accordion, .gradio-container .form {{ background: #fbfaf8; }}

/* ---- tabs ---- */
.gradio-container .tab-nav button {{ font-weight: 600; color: #4a4f55; }}
.gradio-container .tab-nav button.selected {{ color: {BANNER_TEXT}; border-color: #dcdfe3;
    border-bottom-color: transparent; background: #ffffff; box-shadow: inset 0 3px 0 {GOLD}; }}

/* ---- primary button ---- */
.gradio-container button.primary {{ box-shadow: 0 2px 4px rgba(90, 59, 30, 0.3); letter-spacing: 0.01em; }}

/* ---- setup banner stays readable on grey ---- */
#setup-banner {{ background: #fff8e6; border: 1px solid {GOLD}; border-radius: 10px; padding: 6px 12px; }}
"""

# Light mode only: Gradio sets body.dark from the OS setting; the brand
# colours are designed for light, so keep it light.
FORCE_LIGHT_JS = """
() => {
  const keepLight = () => document.body.classList.remove('dark');
  keepLight();
  new MutationObserver(keepLight).observe(document.body, {attributes: true, attributeFilter: ['class']});
}
"""


def header_html() -> str:
    """Logo (embedded, no file route needed) and a one-line description."""
    try:
        b64 = base64.b64encode(LOGO_HEADER.read_bytes()).decode("ascii")
        img = (f'<img class="qf-logo" src="data:image/png;base64,{b64}" '
               f'alt="{TITLE}" title="{TITLE}">')
    except OSError:
        img = f"<h1>{APP_NAME}</h1><p><b>{TAGLINE}</b> {EDITION}</p>"
    return f'{img}<p class="qf-desc">{DESCRIPTION}</p>'
