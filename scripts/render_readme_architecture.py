#!/usr/bin/env python3
"""Render assets/diagrams/architecture.mmd to light and dark 2x HiDPI PNGs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = ROOT_DIR / "assets" / "diagrams"
MMD_PATH = DIAGRAMS_DIR / "architecture.mmd"
MERMAID_CDN = (
    "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs"
)
FONT_STACK = (
    "'DejaVu Sans', 'Inter', -apple-system, BlinkMacSystemFont, "
    "'Segoe UI', sans-serif"
)

THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "out": DIAGRAMS_DIR / "architecture_light.png",
        "bg": "#ffffff",
        "text": "#1f2328",
        "muted": "#59636e",
        "line": "#57606a",
        "cluster_bg": "#f6f8fa",
        "cluster_border": "#d0d7de",
        "cluster_title": "#1f2328",
        "classes": {
            "input": ("#ddf4ff", "#0969da", "#1f2328"),
            "cache": ("#fff8c5", "#bf8700", "#1f2328"),
            "stage1": ("#fbefff", "#8250df", "#1f2328"),
            "stage2a": ("#e6f7f9", "#1b7c83", "#1f2328"),
            "stage2b": ("#dafbe1", "#1a7f37", "#1f2328"),
            "opmap": ("#fff1e5", "#bc4c00", "#1f2328"),
            "output": ("#dafbe1", "#116329", "#1f2328"),
        },
    },
    "dark": {
        "out": DIAGRAMS_DIR / "architecture_dark.png",
        "bg": "#0d1117",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "line": "#8b949e",
        "cluster_bg": "#161b22",
        "cluster_border": "#30363d",
        "cluster_title": "#e6edf3",
        "classes": {
            "input": ("#172c48", "#58a6ff", "#e6edf3"),
            "cache": ("#3a2e10", "#e3b341", "#e6edf3"),
            "stage1": ("#2d1f4a", "#a371f7", "#e6edf3"),
            "stage2a": ("#13333a", "#39c5cf", "#e6edf3"),
            "stage2b": ("#163622", "#3fb950", "#e6edf3"),
            "opmap": ("#422814", "#f0883e", "#e6edf3"),
            "output": ("#163622", "#3fb950", "#e6edf3"),
        },
    },
}


def build_class_defs(classes: dict[str, tuple[str, str, str]]) -> str:
    """Format Mermaid classDef directives from a theme class palette."""
    lines = [
        f"    classDef {name} fill:{fill},stroke:{stroke},"
        f"color:{color},stroke-width:1.6px"
        for name, (fill, stroke, color) in classes.items()
    ]
    return "\n".join(lines)


def build_theme_variables(theme: dict[str, Any]) -> dict[str, Any]:
    """Return Mermaid base themeVariables mapped from a theme dict."""
    return {
        "background": theme["bg"],
        "mainBkg": theme["cluster_bg"],
        "textColor": theme["text"],
        "lineColor": theme["line"],
        "primaryTextColor": theme["text"],
        "edgeLabelBackground": theme["bg"],
        "clusterBkg": theme["cluster_bg"],
        "clusterBorder": theme["cluster_border"],
        "titleColor": theme["cluster_title"],
        "nodeTextColor": theme["text"],
        "fontFamily": FONT_STACK,
        "fontSize": "15px",
    }


def build_theme_config(theme: dict[str, Any]) -> dict[str, Any]:
    """Return the Mermaid v11 initialization dictionary for one theme."""
    return {
        "startOnLoad": False,
        "theme": "base",
        "themeVariables": build_theme_variables(theme),
        "flowchart": {
            "useMaxWidth": False,
            "curve": "basis",
            "htmlLabels": True,
            "nodeSpacing": 28,
            "rankSpacing": 36,
            "padding": 14,
            "subGraphTitleMargin": {"top": 10, "bottom": 10},
        },
    }


CSS_TEMPLATE = """
  html, body {{
    margin: 0;
    padding: 0;
    background: {bg};
    font-family: {font_stack};
  }}
  #card {{
    display: inline-block;
    padding: 20px 24px;
    background: {bg};
  }}
  #card svg {{
    display: block;
    max-width: none !important;
  }}
  .cluster rect {{
    rx: 10px !important;
    ry: 10px !important;
    stroke-width: 1.4px !important;
  }}
  .node rect, .node polygon {{
    rx: 6px;
    ry: 6px;
  }}
  .cluster-label .nodeLabel, .cluster-label text {{
    font-weight: 700 !important;
    font-size: 14.5px !important;
    fill: {cluster_title} !important;
    color: {cluster_title} !important;
  }}
  .edgeLabel {{
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: {text} !important;
    background-color: {bg} !important;
    padding: 0 !important;
    line-height: 1.2 !important;
  }}
  .edgeLabel .labelBkg {{
    background-color: {bg} !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
  }}
  .edgeLabel p, .edgeLabel span {{
    margin: 0 !important;
    padding: 0 !important;
    background-color: {bg} !important;
    color: {text} !important;
    white-space: nowrap !important;
  }}
  .edgeLabel:empty {{
    display: none !important;
  }}
  .nodeLabel p {{
    margin: 0 !important;
    line-height: 1.4 !important;
    white-space: nowrap !important;
  }}
  .flowchart-link {{
    stroke-width: 1.7px !important;
  }}
  .marker {{
    fill: {line} !important;
    stroke: {line} !important;
  }}
"""

HTML_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>{css}</style>
</head>
<body>
<div id="card"></div>
<script type="module">
  import mermaid from "{cdn}";
  mermaid.initialize({cfg_json});
  const {{ svg }} = await mermaid.render("arch-diagram", {mmd_json});
  const card = document.getElementById("card");
  card.innerHTML = svg;
  const el = card.querySelector("svg");
  const vb = (el.getAttribute("viewBox") || "").split(/\\s+/).map(Number);
  if (vb.length === 4 && vb[2] > 0 && vb[3] > 0) {{
    el.setAttribute("width", String(Math.ceil(vb[2])));
    el.setAttribute("height", String(Math.ceil(vb[3])));
    el.style.width = Math.ceil(vb[2]) + "px";
    el.style.height = Math.ceil(vb[3]) + "px";
  }}
  await document.fonts.ready;
  window.__done = true;
</script>
</body>
</html>
"""


def build_html(source: str, theme: dict[str, Any]) -> str:
    """Build a standalone HTML document that renders Mermaid into #card."""
    full_mmd = f"{source.rstrip()}\n{build_class_defs(theme['classes'])}\n"
    css = CSS_TEMPLATE.format(
        bg=theme["bg"],
        text=theme["text"],
        line=theme["line"],
        cluster_title=theme["cluster_title"],
        font_stack=FONT_STACK,
    )
    return HTML_TEMPLATE.format(
        css=css,
        cdn=MERMAID_CDN,
        cfg_json=json.dumps(build_theme_config(theme)),
        mmd_json=json.dumps(full_mmd),
    )


def render_theme(browser: Any, source: str, theme_name: str) -> dict[str, Any]:
    """Render one theme variant to a 2x HiDPI PNG via Playwright."""
    theme = THEMES[theme_name]
    out_path: Path = theme["out"]
    page = browser.new_page(
        viewport={"width": 2400, "height": 1200},
        device_scale_factor=2,
    )
    page.set_content(build_html(source, theme))
    page.wait_for_function("() => window.__done === true", timeout=30000)
    card = page.locator("#card")
    box = card.bounding_box()
    card.screenshot(path=str(out_path))
    page.close()
    return {
        "theme": theme_name,
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "css_size": f"{round(box['width'])}x{round(box['height'])}",
    }


def main() -> None:
    """Render both light and dark Mermaid architecture diagrams."""
    source = MMD_PATH.read_text(encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for name in ("light", "dark"):
                info = render_theme(browser, source, name)
                print(json.dumps(info))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
