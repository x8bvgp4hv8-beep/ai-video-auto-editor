<div align="center">

# 🎬 AI Video Auto-Editor

**Local-first desktop tool that automatically edits raw video into polished
short-form (TikTok / Reels) and long-form content.**

Speech-to-text · LLM-driven editing · Visual scene analysis ·
Animated subtitles · One-click export

![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)
![macOS](https://img.shields.io/badge/macOS-10.15+-000000?logo=apple)
![Tests](https://img.shields.io/badge/tests-172_passing-success)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

![Screenshot](docs/screenshot.png)

---

## ✨ What it does

Drop raw footage (one clip or thirty) into a native Mac window. The app:

1. **Transcribes** every clip with Whisper (locally, RU + EN out of the box).
2. **Trims pauses** by reading the actual audio waveform — not just word gaps.
3. **Removes filler words** (`um`, `ну`, `you know`…) with a configurable list,
   snap-aligned to real silence so cuts don't click.
4. **Finds repetitions & weak takes** via Gemini API (free tier, no card required).
5. **Picks the best moments** for a 60-second short, OR plans a coherent
   3–20 minute long-form edit, OR processes one clip at a time.
6. **Generates animated TikTok-style subtitles** burned into the final mp4
   via libass — with proper Russian/English support and word-by-word pop animation.
7. **Optionally runs CLIP** on keyframes to handle non-speech footage
   (sports, landscapes, POV from smart-glasses) by tagging visuals and
   clustering by similarity.
8. **Exports** to `FCPXML` / `EDL` (for DaVinci / Premiere / FCP), `SRT`,
   or rendered `MP4` — your choice.

All offline. Your video never leaves your computer. Only the transcript
text is sent to Gemini if you enable LLM features.

---

## 🎛 Three operating modes

| Mode | Input | Output | Use case |
|---|---|---|---|
| **📹 Single video** | 1 clip | FCPXML / EDL / mp4 | Polish a podcast episode, talking-head video, interview |
| **🎞 Reel builder** | N clips | 60-second short | TikTok / Reels / YouTube Shorts |
| **📚 Long-form assembler** | N clips | 3–20 min coherent edit | Vlogs, day-in-life, raw POV footage from smart glasses |

---

## 🏗 Architecture

```
                  ┌──────────────┐
   raw video(s) ──┤  Audio (FFmpeg)
                  ├──────────────┐
                  │              ▼
                  │     ┌────────────────────┐
                  │     │  faster-whisper    │  ← local STT, word timestamps
                  │     └────────────────────┘
                  │              │
                  │              ▼
                  │     ┌────────────────────┐
                  │     │  silence detect    │  ← ground-truth pauses
                  │     │  filler word match │
                  │     │  snap-to-silence   │
                  │     └────────────────────┘
                  │              │
                  │              ▼ (single)
                  │     ┌────────────────────┐
                  ├────▶│  EditDecisionList  │──▶ FCPXML / EDL / SRT
                  │     └────────────────────┘                         │
                  │              │                                     │
                  │              ▼                                     │
                  │     ┌────────────────────┐                         │
                  │     │  Gemini analyzer   │  ← repetitions / hooks  │
                  │     └────────────────────┘                         │
                  │              │                                     │
   keyframes ─────┘              ▼                                     │
        │            ┌────────────────────┐                            │
        ▼            │  Reel / Long-form  │                            │
   ┌──────────┐      │     planner        │                            │
   │   CLIP   │─────▶│  (LLM pipeline)    │                            │
   │ ViT-B-32 │      └────────────────────┘                            │
   └──────────┘              │                                         │
                             ▼                                         ▼
                  ┌────────────────────┐                  ┌──────────────────┐
                  │   FFmpeg renderer  │                  │   ASS subtitles  │
                  │   + libass burn-in │◀─────────────────│  (word-pop anim) │
                  └────────────────────┘                  └──────────────────┘
                             │
                             ▼
                       final_reel.mp4
```

### Module map

| Module | Responsibility |
|---|---|
| `app/transcriber.py` | faster-whisper wrapper, hallucination filter |
| `app/silence.py` | FFmpeg silencedetect parser → silence intervals |
| `app/editor.py` | Pause + filler detection, snap-to-silence, EDL building |
| `app/exporter.py` | FCPXML 1.10 + CMX 3600 EDL writers |
| `app/srt.py` | SubRip subtitles (source-aligned + edited-aligned) |
| `app/animated_subs.py` | ASS animated word-pop subtitles |
| `app/analyzer.py` | LLM provider abstraction (Gemini / Claude), retry, schema validation |
| `app/clip_extractor.py` | LLM-driven highlight clip extraction with min-duration enforcement |
| `app/visual_analyzer.py` | CLIP embeddings, keyframe extraction, k-means clustering |
| `app/reel_builder.py` | Multi-video → 60-second reel orchestration |
| `app/longform_builder.py` | Two-stage LLM (summarize → plan) for 3-20 min edits |
| `app/renderer.py` | FFmpeg concat + libass burn-in |
| `app/utils.py` · `app/config.py` | FFmpeg helpers, central config |

---

## 🛠 Tech stack

- **Language**: Python 3.11
- **Speech-to-text**: [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2-based, 4× faster than openai-whisper)
- **LLM**: Google Gemini 2.5 Flash (free tier) + optional Claude support via abstraction layer
- **Vision**: OpenAI CLIP (`clip-ViT-B-32`) via `sentence-transformers`
- **Clustering**: `scikit-learn` (KMeans)
- **Video I/O**: FFmpeg (via subprocess) + `libass` for ASS subtitles
- **UI**: Streamlit wrapped in [`pywebview`](https://pywebview.flowrl.com/) for a native macOS window
- **Tests**: `pytest` — 172 unit tests across 13 modules

---

## 🚀 Quick start

```bash
# 1) Install system deps
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.11
brew tap homebrew-ffmpeg/ffmpeg && brew install homebrew-ffmpeg/ffmpeg/ffmpeg

# 2) Project setup
git clone https://github.com/<your-username>/ai-video-auto-editor.git
cd ai-video-auto-editor
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3) Launch as native app
python launcher.py
# — or double-click "AI Video Auto-Editor.command" in Finder
```

### CLI alternative

```bash
# Process a single video
python main.py edit samples/intro.mp4 --out work/intro --render

# Build a 60-second reel from multiple clips
python main.py reel --in clip1.mp4 clip2.mp4 clip3.mp4 \
    --out reel.mp4 --target 60 --use-llm --render --burn-subs

# Assemble a 10-minute coherent edit
python main.py longform --in clips/*.mp4 \
    --out movie.mp4 --target-min 10 --use-llm --visual --render
```

---

## 🔑 Gemini API key (optional, for LLM features)

Stage-1 features (pause/filler trim, FCPXML export) work fully offline.

For LLM-driven features (repetition detection, highlight selection,
long-form planning), grab a **free Gemini key**:

1. Go to <https://aistudio.google.com/app/apikey>
2. Sign in with any Google account → **Create API Key**
3. In the app sidebar, paste it into the **Gemini API Key** field

**Free tier limits**: 15 req/min, 1500 req/day on `gemini-2.5-flash`.
A typical 30-clip → 10-min edit uses ~31 requests = 2% of daily limit.
No card on file, billing physically impossible.

---

## 🧪 Tests

```bash
pytest -v
```

172 unit tests cover the pure-Python pieces of every module —
pause/filler detection, FCPXML rational time math, SRT timestamp
remapping, ASS animation block parsing, LLM response validation,
clip selection, k-means clustering, visual tag matching, edge cases
for empty/silent input.

The heavyweight pieces (FFmpeg subprocess, Whisper inference, Gemini
HTTP calls, CLIP model load) are isolated behind small interfaces and
mocked in tests — every test runs in milliseconds.

---

## 📦 Distribution

The repo ships a one-file Mac launcher:

- **`AI Video Auto-Editor.command`** — double-click to install (first run)
  or launch (subsequent runs).
- **`pack_for_share.command`** — creates a clean zip excluding `.venv/`,
  cache, samples, and the user's own `.env` — ready to AirDrop.
- **`УСТАНОВКА.md`** — minimal 3-step install guide in Russian for
  non-technical recipients.

---

## 🎯 Design decisions worth highlighting

A few choices I'd argue for in a tech interview:

- **EditDecisionList as a stable contract** between modules. Stage 2
  (LLM) appends new `RemovalDecision`s; the exporter doesn't know LLM
  exists. Adding a new analysis type = adding new `reason` strings.
- **Silence-based pause detection over Whisper word-gaps.** Whisper's
  word timestamps drift ±300 ms — bad for clean cuts. FFmpeg's
  `silencedetect` reads the actual waveform → ground truth.
- **Two-stage LLM for long-form**: per-clip summaries first, then a
  single global planning call. Cuts token usage 5× compared to a
  monolithic prompt with all transcripts, and stays well within
  free-tier limits.
- **Three layers of defense against Whisper hallucinations**: VAD
  filter upstream, `condition_on_previous_text=False`, post-segment
  regex filter for known artifacts (`"Thanks for watching"`,
  `"А.Семкин"`, repeating-word loops).
- **Non-speech detection**: when a clip's speech-ratio drops below
  15%, silence-trim is skipped entirely. Tennis matches and landscape
  footage are now first-class citizens.
- **CLIP for visual variety scoring**: K-means clusters embeddings;
  the LLM planner sees cluster IDs and avoids stacking 5 visually
  identical shots.

---

## 🗺 Roadmap

- [x] Stage 1 — pause / filler trim, FCPXML / EDL export
- [x] Silence-based pause detection
- [x] Stage 2 — LLM repetition / weak-take analysis
- [x] Snap-to-silence for filler cuts
- [x] SRT export (source + edited timeline)
- [x] Streamlit UI in Russian
- [x] Render-to-MP4 with quality presets
- [x] Native macOS launcher (no terminal needed)
- [x] Animated TikTok-style subtitles via libass
- [x] Reel mode (multi-video → 60-sec short)
- [x] Long-form mode (multi-video → 3-20 min coherent edit)
- [x] CLIP visual analysis for non-speech content
- [x] Whisper hallucination filter
- [ ] Vertical reframe with face-tracking (9:16 auto-crop)
- [ ] Title / description / hashtag generator
- [ ] Best-of compilation across many sources
- [ ] Windows launcher

---

## 📄 License

MIT — see [`LICENSE`](./LICENSE).
