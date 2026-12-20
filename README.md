# shunya

A minimal, coding agent harness built in Python.

## Usage

```bash
export SARVAM_API_KEY=...
shunya                 # Textual TUI when interactive, plain REPL otherwise
shunya --repl          # Force the plain REPL
shunya --tui           # Force the Textual TUI
shunya -p "explain this repo"   # Headless one-shot
```

TUI keys: `Enter` send · `Ctrl+C` cancel turn (or quit when idle) · `Ctrl+L` clear transcript · `Ctrl+Q` quit.

## Themes

The TUI defaults to `shunya-dark`. Any Textual built-in theme works too, e.g.
`SHUNYA_THEME=tokyo-night`.

Custom themes are TOML files loaded from:

- `<config>/themes/*.toml` (config dir from `platformdirs`, e.g. `~/.config/shunya`)
- `<config>/theme.toml`
- `SHUNYA_THEME_DIR` (a directory of `*.toml` themes)
- `SHUNYA_THEME=/path/to/theme.toml`

Select one with `SHUNYA_THEME=<name>` (name defaults to the file stem).

```toml
[theme]
name = "my-theme"
primary = "#ff00aa"
secondary = "#7aa2f7"
accent = "#ff00aa"
foreground = "#eeeeee"
background = "#101820"
surface = "#182430"
panel = "#0c1218"
boost = "#203040"
error = "#ff5555"
success = "#55ff55"
warning = "#ffaa55"
dark = true

[theme.variables]
text-muted = "#8899aa"
text-secondary = "#cccccc"
shunya-prompt-border = "#334455"
shunya-prompt-border-active = "#ff00aa"
shunya-dim = "#445566"
shunya-code-fg = "#00ffcc"
markdown-h1-color = "#1abc9c"
markdown-h2-color = "#7aa2f7"
markdown-h3-color = "#9d7cd8"
```
