"""Every jaxprobe page opens dark, with one shared switch."""
import pytest

from jaxprobe import _theme, dash, lens, viz


@pytest.mark.parametrize("page", [viz._PAGE, dash._PAGE, lens._PAGE], ids=["viz", "dash", "lens"])
def test_pages_open_dark_with_a_switch(page):
    assert ":root{color-scheme:dark;" in page and ":root.light{color-scheme:light;" in page
    assert "prefers-color-scheme" not in page                      # dark regardless of the OS setting
    assert page.count('id="theme"') == 1 and _theme.KEY in page
    assert "__THEME_" not in page


def test_apply_needs_each_mark_once():
    with pytest.raises(ValueError):
        _theme.apply("<style>__THEME_CSS__</style>__THEME_BUTTON__")
    out = _theme.apply("__THEME_CSS__ __THEME_BUTTON__ __THEME_JS__", on_change="draw();")
    assert out.count("draw();") == 1 and "localStorage" in out
