"""The light/dark switch every jaxprobe HTML page shares: dark by default, and a header button toggles it. The
choice is stored under one key: pages served from the same site share it; a local file keeps its own (browsers
give each file:// page separate storage), and a page that can't store anything just opens dark.

A page's CSS defines its colours for dark on `:root` and for light on `:root.light`, and its template marks
where the pieces go: __THEME_CSS__ (in <style>), __THEME_BUTTON__ (in the header) and __THEME_JS__ (first thing
in the page's script). `apply` fills them in; `on_change` is JS to run after a switch, e.g. to redraw a canvas
whose colours were read when it was drawn.
"""
from __future__ import annotations

KEY = "jaxprobe-theme"

CSS = ("#theme{margin-left:auto;font:inherit;font-size:13px;padding:2px 10px;border:1px solid var(--line);"
       "border-radius:6px;background:transparent;color:inherit;cursor:pointer}")

BUTTON = '<button id="theme" title="light / dark"></button>'


def js(on_change: str = "") -> str:
    return ("(()=>{const K='" + KEY + "',b=document.getElementById('theme');let light=false;"
            "try{light=localStorage.getItem(K)==='light'}catch(e){}"
            "const apply=()=>{document.documentElement.classList.toggle('light',light);"
            "b.textContent=light?'☾ dark':'☀ light'};apply();"
            "b.onclick=()=>{light=!light;apply();try{localStorage.setItem(K,light?'light':'dark')}catch(e){}"
            + on_change + "}})();")


def apply(page: str, on_change: str = "") -> str:
    for mark in ("__THEME_CSS__", "__THEME_BUTTON__", "__THEME_JS__"):
        if page.count(mark) != 1:
            raise ValueError(f"page template needs exactly one {mark}")
    return (page.replace("__THEME_CSS__", CSS).replace("__THEME_BUTTON__", BUTTON)
            .replace("__THEME_JS__", js(on_change)))
