from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, os.fspath(SRC))
sys.path.insert(0, os.fspath(Path(__file__).resolve().parent / "_ext"))

project = "DDMO"
author = "Ahmed H. Bayoumy"
copyright = "2026, Ahmed H. Bayoumy"

from ddmo import __version__

release = __version__
version = __version__

extensions = [
    "algorithm",
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

source_suffix = {
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Number algorithms ("Algorithm 1", "Algorithm 2", ...) continuously across pages.
numfig = True
numfig_secnum_depth = 0
numfig_format = {"algorithm": "Algorithm %s"}

pygments_style = "friendly"
pygments_dark_style = "monokai"

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_mock_imports = ["pandas"]

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
]

html_theme = "basic"
html_title = f"DDMO {release}"
html_short_title = "DDMO"
html_static_path = ["_static"]
html_css_files = [
    "custom.css",
]
html_js_files = ["site.js"]
html_favicon = "_static/favicon.png"
html_show_sphinx = False
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}