# Product: automix / AutoMix Studio

`automix` is an automatic DJ mixing system in Python. It analyzes music files, orders them into a setlist, plans
beat-matched transitions with studio DSP and machine learning (DDSP + PyTorch), and renders a mastered DJ set. It is a
local, single-user app for DJs and producers. All user-facing text is Brazilian Portuguese (pt-BR).

## Core idea
Every mix is a declarative, hand-editable script: `mix.yaml`, the `MixPlan`. All positions in it are **beat indices**,
not seconds. Analysis and planning write the script, the user, the GUI and the LLM reviewer edit it, and the renderer
reads it. The design follows reelbeat's storyboard model instead of a closed pipeline.

## Capabilities (CLI `automix <cmd>` and the AutoMix Studio GUI)
- `analyze`: beat grid and downbeats, Camelot key, structure sections (intro/verse/buildup/drop/breakdown/outro),
  cue candidates, LUFS and true peak, optional stems (drums/bass/vocals/other).
- `auto`: orders the setlist as a weighted graph (Held-Karp up to 12 tracks, 2-opt above that), picks cue pairs and a
  transition style, and optimizes the fader/EQ/filter curves per transition with DDSP.
- `render` / `preview`: tempo ramps, time-stretch, LR4 3-band EQ, DJ filter, beat-synced FX, loops and cuts,
  EBU R128 loudness and a true-peak limiter. Exports WAV/FLAC/MP3/M4A (MP3/M4A need ffmpeg).
- `review` / `--review`: a deterministic audit plus an LLM agent that fixes the plan with real studio tools, routed
  through the Vercel AI Gateway. **Only Anthropic (`anthropic/...`) and Google Gemini (`google/gemini-...`) models
  are allowed.**
- `train`: trains `TransitionPolicyNet` with self-supervised DDSP and with transitions that reviews approved.
- `gui`: desktop app (pywebview window or browser) with persistent projects. Its screens are Library, Mix, Export,
  DJ console, Camelot wheel, FX lab, Trainer and a YAML editor.

## Product rules to preserve
- **Never lose user edits.** A plan edit with a stale `If-Match` ETag returns 412. A change computed while the plan
  changed returns 409 and writes nothing. If an LLM review finishes after the user edited the plan, it becomes a
  *pending review* that the user decides on. It is never applied automatically.
- **Every long task can be canceled** (analysis, planning, review, render, training, A/B test). Cancellation is
  cooperative, and a canceled task writes nothing.
- **Honest training data.** Reviewed transitions become training examples only when the review did not lower the
  score and the transition ended at a score of 70 or more. Style swaps that only applied a rule triggered by an audit
  flag stay out of training by default (`--include-flag-forced` includes them). Rule vs. model is settled by a blind
  listening A/B test, not by agreement with the LLM.
- **Local data.** Everything lives under `~/.automix` (`AUTOMIX_HOME`). The AI Gateway key is stored in
  `secrets.json` with mode `0o600` and is only shown masked. Every review's full LLM output is archived in
  `reviews/` (`.json` and `.md`).
- **Plain pt-BR in the UI.** Engine and LLM messages are technical. They go to job logs, and the UI shows the plain
  versions from `gui/messages.py`. Unrecognized technical text never reaches the screen.
