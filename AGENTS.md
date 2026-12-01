# Codex Agent Operating Rules — SetMap

Read `CR_PLAN.md` and `DESIGN_IMPLEMENTATION.md` first. One-day demo; prioritize correctness of a smaller set of features over superficial completion. The coordinator delegates work by exclusive file ownership. No agent edits files owned by another agent. Agents communicate contract deviations rather than independently changing shared schemas.

## Agents and assignments

**Coordinator** (owns `app.py`, `setmap/schema.py`, `setmap/pipeline.py`, README/requirements and orchestration): Bootstrap shared contracts, dispatch workers, integrate modules, run acceptance gates, demo app. Own final conflict resolution. Merge changes only after tests.

**Worker A — Audio/DSP** (owns `setmap/audio.py`, `setmap/features.py`, `tests/test_audio.py`, `tests/test_features.py`): Implement safe FFmpeg ingestion, sliding windows, BPM/confidence, chroma/key/Camelot/confidence, RMS/onset relative-energy inputs. Do not import Streamlit. Follow schema exactly. Unit test silence and synthetic beat signals.

**Worker B — AI** (owns `setmap/ai_model.py`, `scripts/setup_model.py`, `scripts/smoke_ai.py`, `tests/test_ai_model.py`): Integrate a real pretrained model for danceability (Essentia MusiCNN preferred). Validate model file, sample rate, class order, tensor shapes, runtime. Lazy load. Explicit error/unavailable statuses, never fake a probability. Keep AI dependencies optional.

**Worker C — Visualization** (owns `setmap/charts.py`, `setmap/ui_components.py`, `tests/test_charts.py`): Develop BPM, energy, key/Camelot strip and ML curve from schema fixtures, with synchronized timestamp selection using robust controls. No mocked production results. Handle missing values gracefully. Do not edit `app.py`.

**Worker D — QA** (owns `tests/conftest.py`, `tests/test_contracts.py`, `tests/test_integration.py`, `scripts/make_demo_audio.py`): Create synthetic noncopyrighted demo signals and contract/integration tests. Stub AI **only in tests**, clearly mark stubs, verify unavailable/error states and valid exports. Do not touch implementation modules.

## Required handoff format

```
Agent: [A/B/C/D]
Files changed: ...
Interfaces implemented: ...
Tests/commands run: ...
Results: ...
Remaining limitations / blocking issues: ...
```

## Directives
- Do not claim a prerecorded set has a track at a timestamp without actual recognition evidence.
- Never silently replace ML results with DSP features or fixture values.
- Keep output synchronized to seconds; missing estimates must be `None`/null, not zero unless zero is meaningful.
- Do not add heavy functionality before meeting P0.
- Prefer documented APIs and tests over experimental abstractions.
- Report whether each acceptance gate passed; do not assert success without executing it.

## Kickoff prompt (paste to Codex coordinator)

Implement SetMap according to `CR_PLAN.md`, `DESIGN_IMPLEMENTATION.md`, and `AGENTS.md`. First freeze `setmap/schema.py` and scaffold files, then spawn up to four agents with exclusive ownership A/B/C/D in parallel. Integrate and verify the core one-day demo: upload audio/video, BPM, key/Camelot, energy, real pretrained danceability inference, interactive synchronized roadmap, playback and export. Explicitly surface unavailable models and low-confidence estimates. Execute test suite and smoke checks, fix issues, report verified versus unverified behaviors, and only then consider track recognition or Camelot wheel stretch features.
