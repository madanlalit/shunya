"""Monochrome theme defaults, highlight theme, and TOML theme discovery."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pygments.token import Token
from textual.highlight import HighlightTheme
from textual.theme import Theme

from shunya.config import SHUNYA_HOME, THEMES_DIR

# Graphite monochrome: layered neutrals with a single bright ink.
FG = "#ededf0"
FG_SECONDARY = "#c4c4cc"
MUTED = "#8a8a94"
ACCENT = "#d6d6dd"
STEEL = "#a0a0aa"
SAGE = "#8fb098"
AMBER = "#c9a86a"
CORAL = "#d47a7a"
PROMPT_BORDER = "#5a5a66"
PROMPT_BORDER_ACTIVE = "ansi_default"
CODE_FG = "#e6e6eb"
INLINE_CODE_FG = "#8fa8c4"
RULE = "#45454f"
QUOTE_RULE = "#52525e"
USER_BG = "#26262c"
CODE_BG = "#24242a"
INLINE_CODE_BG = "#34343e"
ERROR_BG = "#2d2022"
ERROR_HOVER_BG = "#3a272a"

# Custom CSS variables and their defaults. Themes can override these
# via a `[theme.variables]` table.
THEME_VARIABLE_DEFAULTS = {
    "shunya-prompt-border": PROMPT_BORDER,
    "shunya-prompt-border-active": PROMPT_BORDER_ACTIVE,
    "shunya-code-fg": CODE_FG,
    "shunya-inline-code-fg": INLINE_CODE_FG,
    "shunya-rule": RULE,
    "shunya-quote-rule": QUOTE_RULE,
    "shunya-user-bg": USER_BG,
    "shunya-code-bg": CODE_BG,
    "shunya-inline-code-bg": INLINE_CODE_BG,
    "shunya-error-bg": ERROR_BG,
    "shunya-error-hover-bg": ERROR_HOVER_BG,
}

DEFAULT_THEME = Theme(
    name="shunya-dark",
    primary=ACCENT,
    secondary=STEEL,
    accent=ACCENT,
    foreground=FG,
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    boost="ansi_default",
    error=CORAL,
    success=SAGE,
    warning=AMBER,
    dark=True,
    ansi=True,
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "text-muted": MUTED,
        "text-secondary": FG_SECONDARY,
        "scrollbar": "#2c2c31",
        "scrollbar-hover": "#46464d",
        "scrollbar-active": "#5f5f68",
        "scrollbar-background": "ansi_default",
        "markdown-h1-color": FG,
        "markdown-h1-text-style": "bold",
        "markdown-h2-color": FG,
        "markdown-h2-text-style": "bold",
        "markdown-h3-color": FG_SECONDARY,
        "markdown-h3-text-style": "bold",
        "markdown-h4-color": FG_SECONDARY,
        "markdown-h4-text-style": "bold",
        "markdown-h5-color": MUTED,
        "markdown-h5-text-style": "bold",
        "markdown-h6-color": MUTED,
        "markdown-h6-text-style": "",
        **THEME_VARIABLE_DEFAULTS,
    },
)

THEME_KEYS = {
    "primary",
    "secondary",
    "warning",
    "error",
    "success",
    "accent",
    "foreground",
    "background",
    "surface",
    "panel",
    "boost",
    "dark",
}


class ShunyaHighlightTheme(HighlightTheme):
    """Quiet, desaturated syntax highlighting derived from the active theme."""

    STYLES = {
        Token.Comment: "$text-muted italic",
        Token.Error: "$text-error on $error-muted",
        Token.Generic.Strong: "bold",
        Token.Generic.Emph: "italic",
        Token.Generic.Error: "$text-error on $error-muted",
        Token.Generic.Heading: "$text bold",
        Token.Generic.Subheading: "$text",
        Token.Keyword: "$text-primary bold",
        Token.Keyword.Constant: "$text-primary bold",
        Token.Keyword.Namespace: "$text-primary bold",
        Token.Keyword.Type: "$text-secondary",
        Token.Literal.Number: "$text-warning",
        Token.Literal.String: "$text-success",
        Token.Literal.String.Backtick: "$text-muted",
        Token.Literal.String.Doc: "$text-muted italic",
        Token.Literal.String.Double: "$text-success",
        Token.Literal.String.Interpol: "$text-primary",
        Token.Name: "$text",
        Token.Name.Attribute: "$text-secondary",
        Token.Name.Builtin: "$text-secondary",
        Token.Name.Builtin.Pseudo: "$text-muted italic",
        Token.Name.Class: "$text bold",
        Token.Name.Constant: "$text-warning",
        Token.Name.Decorator: "$text-primary",
        Token.Name.Function: "$text-secondary",
        Token.Name.Function.Magic: "$text-secondary",
        Token.Name.Tag: "$text-primary",
        Token.Name.Variable: "$text",
        Token.Operator: "$text-muted",
        Token.Operator.Word: "$text-primary",
        Token.Punctuation: "$text-muted",
        Token.Whitespace: "",
    }




def theme_from_file(path: Path) -> Theme | None:
    """Load a Theme from a TOML file, or return None if it can't be parsed."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None

    section = data.get("theme", data)
    if not isinstance(section, dict):
        return None

    name = section.get("name") or path.stem
    kwargs = {key: section[key] for key in THEME_KEYS if key in section}
    variables = section.get("variables", {})
    if not isinstance(variables, dict):
        variables = {}
    try:
        theme = Theme(name=str(name), variables=variables, **kwargs)
        theme.to_color_system()
    except Exception:  # noqa: BLE001 - ignore malformed user themes
        return None
    return theme


def discover_themes() -> dict[str, Theme]:
    """Load custom themes from ~/.shunya/themes/*.toml and ~/.shunya/theme.toml."""
    themes: dict[str, Theme] = {}
    if THEMES_DIR.is_dir():
        for path in sorted(THEMES_DIR.glob("*.toml")):
            theme = theme_from_file(path)
            if theme is not None:
                themes[theme.name] = theme

    single = SHUNYA_HOME / "theme.toml"
    if single.is_file():
        theme = theme_from_file(single)
        if theme is not None:
            themes[theme.name] = theme
    return themes


