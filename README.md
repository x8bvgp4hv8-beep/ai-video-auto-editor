# AI Video Auto-Editor — Stage 1

Standalone, local-first CLI that takes raw talking-head footage and produces
an FCPXML rough cut with pauses and filler words removed.

> Status: Stage 1 (CLI prototype). Stage 2 adds LLM-driven repetition /
> weak-take detection. Stage 3 adds a web UI.

## Features in this stage

- Accepts `.mp4`, `.mov`, `.mkv` (any FFmpeg-readable format, really).
- Extracts mono 16 kHz audio via FFmpeg.
- Transcribes with `faster-whisper` (local, free, supports RU + EN).
- Word-level timestamps.
- Removes:
  - silences longer than a configurable threshold (default 0.5 s),
  - filler words from a configurable list (RU + EN included).
- Exports:
  - `*.fcpxml` — modern Final Cut Pro XML (imported by Premiere & Resolve too),
  - `*.edl`    — classic CMX 3600 EDL,
  - `*.edl.json` — our internal edit-decision list (useful for the UI).

## Setup (macOS)

```bash
# 1. System deps
brew install python@3.11 ffmpeg

# 2. Clone / cd here
cd "AI Video Auto-Editor"

# 3. Virtual env
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The first time you run transcription, `faster-whisper` downloads the model
(`small` ≈ 460 MB) into `~/.cache/huggingface/`.

## Usage

```bash
# Full pipeline in one command:
python main.py edit samples/intro.mp4 --out work/intro

# OR — break it up to avoid re-transcribing while tweaking thresholds:
python main.py transcribe samples/intro.mp4 \
    --out work/intro.transcript.json
python main.py edit-from-transcript samples/intro.mp4 \
    --transcript work/intro.transcript.json \
    --out work/intro --pause 0.3
```

### Useful flags

| Flag | Meaning | Default |
|---|---|---|
| `--pause N` | Remove silences ≥ N seconds | 0.5 |
| `--pad N`   | Safety padding around each cut | 0.08 |
| `--model X` | Whisper size: tiny / base / small / medium / large-v3 | small |
| `--lang X`  | Force language (`ru`, `en`). Omit = auto-detect | auto |
| `--fps N`   | Frame rate for FCPXML output | 25 |
| `--width`, `--height` | Sequence resolution declared in FCPXML | 1920 × 1080 |

## Output

`python main.py edit samples/intro.mp4 --out work/intro` produces:

```
work/intro/
├── intro.transcript.json   # full Whisper output, cached
├── intro.edl.json          # internal edit-decision list
├── intro.fcpxml            # import this into your NLE
└── intro.edl               # CMX 3600, for old workflows
```

## Importing into your NLE

- **DaVinci Resolve**: File → Import → Timeline → select `.fcpxml`.
- **Final Cut Pro**:  File → Import → XML → select `.fcpxml`.
- **Premiere Pro**:   File → Import → select `.fcpxml`. Reconnect to source if asked.

## Tests

```bash
pytest -v
```

Tests cover pure-Python pieces (pause + filler detection, EDL math) with
synthetic data — they don't need FFmpeg or Whisper installed.

## Architecture

```
main.py                  CLI (argparse)
└── app/
    ├── config.py        defaults & filler lists
    ├── utils.py         FFmpeg / ffprobe wrappers
    ├── transcriber.py   faster-whisper integration
    ├── editor.py        pure-Python edit logic
    └── exporter.py      FCPXML + EDL writers
```

Data flow:

```
video → utils.extract_audio → transcriber.transcribe
      → editor.build_edl → exporter.export_fcpxml / export_edl
```

## Stage 2 — LLM analysis (optional)

On top of pauses + fillers, an LLM can find repetitions, sentence restarts,
self-corrections, and weak takes. Two providers are supported:

| Provider | Cost | Speed | Setup |
|---|---|---|---|
| **Gemini** (default) | Free tier (15 req/min, ~1500/day) | Fast | Google account, no card |
| **Claude** | ~$0.05-0.10 per hour of video | Fast | Anthropic account + $5 minimum credit |

### Setup — Gemini (recommended)

1. Get a free key: <https://aistudio.google.com/app/apikey> → **Create API Key**.
2. Copy `.env.example` to `.env`, paste the key:
   ```
   GEMINI_API_KEY=AIza...
   ```
3. Install deps (one-time):
   ```bash
   pip install -r requirements.txt
   ```

### Setup — Claude (optional)

Same as above, plus:
- Get key at <https://console.anthropic.com/> → Settings → API Keys
- Put `ANTHROPIC_API_KEY=sk-ant-...` in `.env`
- Pass `--llm-provider claude` to the CLI

### Run

```bash
python main.py edit-from-transcript samples/test2.mp4 \
    --transcript work/test2/test2.transcript.json \
    --out work/test2_llm \
    --use-llm
```

LLM cuts have `reason` prefixed with `llm:` in `*.edl.json`:
`llm:repetition`, `llm:restart`, `llm:self_correction`,
`llm:weak_take`, `llm:filler_phrase`, `llm:off_topic`.

Switch provider any time:
```bash
python main.py edit ... --use-llm --llm-provider claude
```

## Subtitles (.srt)

Every run also writes two SubRip subtitle files:

- `<name>.srt` — times match the EDITED timeline (use with the FCPXML output).
- `<name>.source.srt` — times match the ORIGINAL raw video.

Tighten for shorts/TikTok:
```bash
python main.py edit samples/short.mp4 --out work/short \
    --srt-max-chars 42 --srt-max-duration 3
```
Disable entirely with `--no-srt`.

## Rendering the final MP4

By default the tool produces a *timeline* (FCPXML/EDL) — designed to be
opened in an NLE. If you want a finished MP4 you can play / upload right
away, add `--render`:

```bash
python main.py edit samples/intro.mp4 --out work/intro --render
# work/intro/intro_edited.mp4 appears
```

Quality presets:
- `--render-quality draft` — fastest, visibly softer
- `--render-quality normal` — default, good for social
- `--render-quality high` — slow, archival quality

On Mac you can also pass `--render-hw` to use the hardware encoder
(`h264_videotoolbox`) — 3-5× faster, slightly lower quality.

In the Streamlit UI, the same options live in the "🎥 Готовое видео (рендер)"
section once the pipeline has finished. Click **Отрендерить**, wait for the
progress bar, then **Скачать** the MP4.

## Roadmap

- ✅ Stage 1 — pauses, fillers, FCPXML/EDL
- ✅ Silence-based pause detection
- ✅ Stage 2 — LLM analysis (Gemini free / Claude)
- ✅ Snap-to-silence for filler cuts
- ✅ SRT export
- ✅ Stage 3 — Streamlit UI (see below)
- ✅ Render to MP4 (skip the NLE if you don't need it)
- ✅ Native macOS desktop launcher (see "Sharing with someone")
- Future — Windows launcher, full PyInstaller bundle, batch processing

## Stage 3 — Streamlit UI

A single-file Python app that wraps the same pipeline in a browser UI.
No Node, no React, no build step — just `streamlit run`.

### Run

```bash
pip install -r requirements.txt          # one-time, picks up streamlit
streamlit run ui_app.py
```

A browser tab opens at `http://localhost:8501`. Drop a video, tweak
settings in the sidebar, click **Run pipeline**, then:

- See a summary (source / edited / kept-% / cuts)
- Download buttons for FCPXML, EDL, SRT, JSON
- Transcript editor: each auto-detected cut has a checkbox — untick to
  keep that piece. Click **Re-export with my changes** to rebuild.

Closes when you stop the streamlit process (Ctrl+C in the terminal).

## Sharing with someone (macOS desktop launcher)

For a friend who isn't comfortable with the terminal, the project ships
with two extras that make it feel like a real Mac app:

- `launcher.py` — opens the Streamlit UI inside a **native macOS window**
  (no browser tab) via `pywebview`.
- `AI Video Auto-Editor.command` — a bash launcher you double-click.
  On first run it installs everything; on subsequent runs it just
  launches the app.

### Step 1 — you pack the project

Double-click **`pack_for_share.command`** in this folder. It zips up
the source tree (excluding your venv, work files, sample videos, and
your own `.env` with API keys) and drops `AI Video Auto-Editor_share.zip`
in the parent directory. Send that file via AirDrop / Telegram / Google
Drive — whatever works.

### Step 2 — your friend installs Python and FFmpeg once

```bash
# Install Homebrew (skip if already there)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
# Install the two prerequisites
brew install python@3.11 ffmpeg
```

### Step 3 — first launch (one-time, takes a few minutes)

1. Unzip the share file.
2. **Right-click → Open** on `AI Video Auto-Editor.command` (right-click
   the first time so macOS Gatekeeper lets you bypass the warning →
   click **Open anyway**).
3. A Terminal window opens, creates a Python virtualenv, downloads
   dependencies (~3-5 min).
4. The app window opens automatically when ready.

### Step 4 — using LLM analysis (your friend pastes their own API key)

If your friend wants the LLM features (repetition / restart detection),
they don't need to touch a `.env` file by hand. In the sidebar of the
app, after enabling **«Искать повторы / перезапуски»**, a panel appears:

- Big blue **«🔗 Получить бесплатный ключ Gemini»** button — opens
  Google AI Studio in their browser.
- They sign in with any Google account → click **Create API key** →
  copy the key.
- Paste it in the password-style input below the button → click
  **💾 Сохранить ключ**.

The key is stored in the project's `.env` and is also activated in the
current session. Subsequent app launches pick it up automatically.

### Subsequent runs

Just double-click `AI Video Auto-Editor.command` — app opens in 2-3
seconds.

### If the `.command` file won't run

If your friend gets *"Permission denied"* or the file opens in
TextEdit, the executable bit was stripped during transfer (common with
some sharing tools). Fix in Terminal:
```bash
cd /path/to/folder
chmod +x "AI Video Auto-Editor.command"
xattr -d com.apple.quarantine "AI Video Auto-Editor.command"   # if Gatekeeper still complains
```

### What about Windows?

Not yet — only `.command` (macOS) is shipped. Adding `.bat` Windows
launchers is a small follow-up; ask if you need it.

### What about a "real" .app with no Python install?

Possible via PyInstaller, but the combination of Streamlit + faster-whisper
+ ctranslate2 + FFmpeg is brittle to bundle reliably. The launcher above
gives a near-identical UX with much higher reliability. If you outgrow
it, PyInstaller is the next step.
