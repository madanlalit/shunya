![shunya](assets/logo-wordmark.svg)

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
