Minimal stand-ins for packages TRELLIS imports but this app barely uses.
This folder is APPENDED to sys.path (app/backend/model.py), so an installed
real package always wins; the stub is only used when the package is missing.

kaolin (NVIDIA, Apache-2.0): TRELLIS's FlexiCubes does
"from kaolin.utils.testing import check_tensor" at import time and uses
nothing else from kaolin. The real kaolin 0.17.0 wheel pulls in warp-lang
(~135 MB), usd-core, Jupyter widgets, Flask and Dash, so the installer does
not install it; this stub provides the one function, with the same
behaviour as kaolin.utils.testing.check_tensor.
