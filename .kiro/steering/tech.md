# Tech Stack

## Backend: Python package `automix`
- Python >= 3.12 with a src layout, built with **hatchling** (`pyproject.toml`). Use **uv** for the venv and installs.
- Entry points: `automix` (`automix.cli:main`) and `automix-gui` (`automix.gui.app:main`).
- Core libraries:
  - numpy and scipy;
  - numba (JIT DSP kernels);
  - soundfile and pedalboard (audio I/O, Rubber Band time-stretch);
  - librosa;
  - pyloudnorm;
  - torch (DDSP mixer and policy net; device auto-detected as MPS, CUDA or CPU);
  - pyyaml;
  - matplotlib (`Agg` backend, diagnostic PNGs);
  - pydantic v2;
  - `ai` (AI SDK for Python, routed to the Vercel AI Gateway).
- Extras:
  - `gui`: fastapi, uvicorn, python-multipart, pywebview;
  - `sota`: beat-this, demucs-mlx (Apple Silicon only);
  - `dev`: pytest, ruff, httpx.
- Optional system tool: `ffmpeg`, needed for MP3/M4A export.

## Frontend: `frontend/` (AutoMix Studio UI)
- React 19, TypeScript 5.8 (`strict`, `noUnusedLocals`, `noUnusedParameters`), Vite 6, Tailwind CSS v4 through
  `@tailwindcss/vite`, and lucide-react icons.
- Audio playback uses the Web Audio API (`audio/player.ts`, `audio/djConsole.ts`). Waveforms and curves are drawn on
  Canvas.
- The frontend has no router, no state library, no test framework and no ESLint/Prettier. Global state lives in
  `App.tsx` hooks, and `tsc` is the only check.
- `vite build` writes to `src/automix/gui/static/`, which is committed to git and served by FastAPI. The dev server
  runs on :5173 and proxies `/api` to `127.0.0.1:8765`.

## Environment variables
- `AI_GATEWAY_API_KEY`: the reviewer's key. The key is resolved in this order: explicit argument, saved
  `secrets.json`, environment variable, Vercel OIDC.
- `AUTOMIX_HOME`: studio root (default `~/.automix`).
- `AUTOMIX_REVIEW_MODEL` / `AI_SDK_DEFAULT_MODEL`: default reviewer model. It must pass the Anthropic/Gemini allowlist.

## Common commands
```bash
# Setup
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,gui]"            # add ".[sota]" for beat-this + demucs-mlx
npm --prefix frontend install

# Checks: run them before you finish
ruff check src tests                      # lint only. Do NOT run `ruff format` (it would rewrite ~40 files)
pytest -q                                 # full suite: ~110 tests, synthetic audio, ~3 min
pytest tests/test_domain.py -q            # a single area (run this while you iterate)
(cd frontend && npx tsc --noEmit -p .)    # frontend type check, writes no files

# Frontend
npm --prefix frontend run build           # tsc -b + vite build, outputs to src/automix/gui/static/
npm --prefix frontend run dev             # hot reload. Start the backend on port 8765 first:
automix gui --browser --port 8765 --no-open

# CLI
automix analyze musicas/
automix auto musicas/ --review --render set.wav --preview
automix review mix.yaml --audit-only      # local audit, no LLM call
automix render mix.yaml -o set.wav
automix train musicas/ -o policy.pt
automix gui [project_or_music_folder]     # or --project "Name"
```

## Python conventions
- Ruff settings: line length 120, target py312, rules `E,F,W,I,B,UP`, with `B905` ignored. The code is **not**
  auto-formatted, so match the style of the surrounding code by hand.
- Start every module with a pt-BR docstring followed by `from __future__ import annotations`.
- Type everything with modern syntax: `X | None`, `list[str]`, `collections.abc`, and `dict[str, Any]` for JSON-like
  data.
- Use relative imports inside the package (`from ..domain import MixPlan`). Each subpackage re-exports its public API
  in `__init__.py` through `__all__`. Update `__all__` when you add a public symbol.
- Domain models are `@dataclass(frozen=True)`:
  - they validate in `__post_init__` and raise `ValueError` with a pt-BR message;
  - they serialize with `to_dict()` and `from_dict()`;
  - to change one, build a new instance, then call `MixPlan.validate()`.
- A closed vocabulary is a `Literal[...]` type plus a tuple constant, for example `TransitionStyle` and
  `TRANSITION_STYLES`. Change both together.
- Import heavy or optional dependencies inside the function with an `ImportError` fallback. This applies to
  `beat_this`, `demucs`, `demucs_mlx` and `pedalboard.io`. `numba.njit` is imported through a no-op shim.
- Audio arrays are `(2, N)` float32, channels first (normalize with `dsp.ensure_stereo`). The default sample rate
  is 44100.
- Long-running functions accept `should_cancel: CancelCheck | None` from `automix.cancellation`. They call
  `raise_if_cancelled()` between steps and always before committing a result.
- Write state files atomically (temp file + `os.replace`). Use `gui.projects.atomic_write_json` for project and
  registry JSON, and `reviewer.storage._atomic_write_text` for secrets (mode `0o600`) and review archives.
- **Language:** identifiers are English. Docstrings, comments, exception messages, CLI output and UI text are pt-BR.

## TypeScript / React conventions
- Formatting: 2-space indent, single quotes, semicolons.
- Components are functions with named exports (`export function MixView`) and a `XxxProps` interface. `App` is the
  only default export.
- Reuse the primitives in `components/ui.tsx`: `Button`, `IconButton` (requires `label`), `Segmented`, `Switch`,
  `Disclosure`, `FieldLabel`, `inputClass`, `EmptyState`, `RotaryKnob`, and the rest.
- Style with Tailwind utilities and the `@theme` tokens in `index.css`: `bg-well/base/panel/raised`,
  `text-fg/muted/subtle`, `border-line`, `text-accent`, `text-ok/warn/bad`, `text-fx`, `text-cue`. Use
  `font-mono-studio` for numbers. Avoid raw hex colors.
- Color meanings:
  - cyan: Deck A, primary action;
  - coral: Deck B, critical;
  - amber: cue, attention;
  - emerald: OK, play;
  - violet: FX, AI.
- All HTTP calls go through `api` in `api/client.ts`:
  - plan mutations pass `ifMatch: true`;
  - plan-edit errors go through `handlePlanError` in `App.tsx`, which shows a toast and reloads the state on a
    412/409 conflict (`isPlanConflict`);
  - long tasks return `job_id`, which you track with `pollJob`.
- API payload types live in `types/studio.ts`, with snake_case fields that match the Python JSON.
- UI copy is plain pt-BR and uses the typographic ellipsis `…`.

## Commits
Use Conventional Commits in English with multiple scopes, for example `feat(reviewer,gui,api): add ...`, with a
bulleted body. When frontend code changes, include the rebuilt `src/automix/gui/static/` bundle in the same commit.
