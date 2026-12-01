# SetMap — CR Plan (Change Request + Parallel Agent Execution)

**Status:** Ready for implementation  
**Priority:** One-day working proof of concept  
**Target:** Python 3.11, Streamlit, FFmpeg, librosa, Plotly; pretrained music classification via Essentia when supported  
**Primary deliverable:** Local app that converts a recorded DJ set into a time-aligned BPM, key/Camelot, energy, and AI-danceability roadmap.

> CR = coordinated change request. This plan is an implementation contract for Codex agents, not a request to fabricate outputs. Read `DESIGN_IMPLEMENTATION.md` and `AGENTS.md` before editing.

## 1. Scope and definition of done

### Required P0
1. Upload an MP3/WAV/MP4 and process the extracted audio (15–30 min input is the showcase target, with a configurable shorter quick-demo limit).
2. Analyze overlapping 30 s windows at 15 s hop. Produce real timestamped **BPM**, **key and Camelot code**, **relative energy**, and **AI danceability** values (or an explicitly unavailable AI state).
3. Interactive Streamlit/Plotly roadmap: time-synchronized BPM, energy, key, and ML prediction; timestamp navigation and audio playback.
4. Cache by content hash + pipeline configuration, expose progress/errors, and export JSON/CSV.
5. Tests for schema contracts, window boundaries, key mapping, tempo handling, silent audio, chart construction, and unavailable model behavior.
6. README with exact local/WSL setup, model setup, limitations, and demo steps.

**AI demo release gate:** Show at least one *real pretrained model prediction* with model name and output meaning. Do **not** quietly replace AI predictions with DSP energy or mock numbers. If Essentia install fails, the DSP dashboard may run, but AI release gate remains incomplete until a verified alternative is integrated.

### P1 stretch (only after P0 green)
1. **Track recognition** using ShazamIO or AudD adapter; best effort, opt-in, network-dependent, unresolved windows shown as unknown.
2. Actual interactive Camelot wheel and transition markers from changes in track recognition / features.
3. Drop/breakdown candidates (relative energy + onset changes) and confidence warnings.
4. Grounded set-structure narrative from measured feature trends.

### Explicitly out of scope
Real-time/microphone analysis; VST/FL Studio integration; training a custom model; perfect track ID; automated DJ beatmatching; audio source separation; full-video synchronized playback; fabricated scores or claims of precise musical ground truth.

## 2. Agent topology and nonoverlapping ownership

Use **one coordinator** and up to **four workers**. Codex subagents can work simultaneously **only if file ownership is enforced**. The coordinator owns integration and final app/README. Avoid multiple agents editing the same file.

| Agent | Responsible for | Exclusive file ownership | Depends on |
|---|---|---|---|
| **A — Audio/DSP** | FFmpeg decode, windowing, BPM, chroma-key, energy, Camelot and confidence | `setmap/audio.py`, `setmap/features.py`, `tests/test_audio.py`, `tests/test_features.py` | Shared schema |
| **B — Pretrained AI** | Essentia danceability model adapter, model checks, caching-friendly inference, error handling | `setmap/ai_model.py`, `tests/test_ai_model.py`, `scripts/setup_model.py` | Shared schema |
| **C — Dashboard** | Streamlit layout, Plotly roadmap and key strip, seek/playback, visual export | `setmap/charts.py`, `setmap/ui_components.py`, `tests/test_charts.py` | Shared schema + fixtures |
| **D — QA / test assets** | Deterministic synthesized test audio, contract/integration tests, smoke commands | `tests/conftest.py`, `tests/test_contracts.py`, `tests/test_integration.py`, `scripts/make_demo_audio.py` | Shared schema |
| **Coordinator** | Bootstrap, shared data contracts, orchestration, app wiring, docs, CI-ish smoke | `setmap/schema.py`, `setmap/pipeline.py`, `app.py`, `requirements*.txt`, `README.md`, `.gitignore`, `AGENTS.md` | Workers |

**Alternative for no subagent support:** Run the tasks sequentially A → C → B → D; coordinator handles wiring after A/C contracts exist.

## 3. Contracts freeze before parallel development

Coordinator creates package structure and `setmap/schema.py` first. All agents accept these contracts exactly (see technical spec):

```python
@dataclass
class WindowConfig:
    window_seconds: float = 30.0
    hop_seconds: float = 15.0
    sample_rate: int = 22050
    max_duration_seconds: float = 1800.0

@dataclass
class WindowFeatures:
    start_s: float
    end_s: float
    center_s: float
    bpm: float | None
    bpm_confidence: float | None
    key: str | None
    camelot: str | None
    key_confidence: float | None
    energy: float | None
    danceability: float | None
    ai_status: str  # ok | unavailable | error | not_run
```

Functions to provide:
- `setmap.audio.decode_audio(path: Path, sample_rate: int) -> np.ndarray`: mono float32 `[-1, 1]`; FFmpeg-backed.
- `setmap.audio.make_windows(y: np.ndarray, sr: int, config: WindowConfig) -> list[tuple[float,float,np.ndarray]]`: windows in seconds; explicit policy for short tail.
- `setmap.features.extract_dsp_features(y: np.ndarray, sr: int, start_s: float, end_s: float) -> dict`: BPM/confidence, key/Camelot/confidence, raw RMS/ons​​et features; no ML.
- `setmap.ai_model.predict_danceability(y: np.ndarray, sr: int) -> float | None`: real model inference only; errors reflected in pipeline status.
- `setmap.charts.build_roadmap(records: list[WindowFeatures]) -> dict[str, plotly.graph_objects.Figure]`.
- `setmap.pipeline.analyze_file(path: Path, config: WindowConfig, use_ai: bool=True) -> AnalysisResult`.

No worker may expand or change signatures without coordinator approval. Workers should create tiny deterministic fixtures and tests before integration.

## 4. Execution waves and gates

### Wave 0 — Coordinator bootstrap (first)
- Create `setmap/__init__.py`, `schema.py`, directory skeleton and requirements split into `requirements.txt` (core) and `requirements-ai.txt` (optional platform-specific).
- Specify exception policy, standard output units, model metadata and normalization.
- Commit as `CR0: contracts and skeleton`. Agents now start in parallel.

### Wave 1 — Agents A, B, C, D parallel
- **A:** complete audio DSP and test on synthetic pulse and sine signals; flags low-confidence tempo/key instead of inventing readings.
- **B:** prove the exact model and local inference path in a standalone smoke script; return calibrated class probability only when model output semantics verified; otherwise mark unavailable.
- **C:** build charts from *fixture records*, including Nones and no-ML states, without assuming backend exists.
- **D:** create deterministic demo audio, schema contract and integration test skeleton; avoid test fixtures depending on licensed copyrighted recordings.
- Agents report: changed files; tests executed; exact blockers; integration caveats.

### Wave 2 — Coordinator integration
- Wire decode → windows → DSP extraction → AI adapter → normalization → dataframe/JSON → charts/UI.
- Cache by SHA-256 content + settings + model identifier. Show progress and make cache results reproducible.
- Build audio navigation with Streamlit `st.audio(..., start_time=selected_second)`; handle safe playback paths and upload lifetimes.
- Run tests and static import checks, fix regressions **in owned integration files**, ask worker to fix their owned files when needed.

### Wave 3 — Demo verification
- Generate synthetic pulse-based test audio; analyze and verify valid charts and no exceptions.
- Analyze one legally usable music sample or the user's own 10–15 min DJ recording; verify that real-valued scores and ML status are visible.
- Run `pytest -q`, `streamlit run app.py`, and smoke upload with MP3/WAV (MP4 if FFmpeg installed).
- Screenshots / screen recording optional; never present sample/fixture values as actual inference.

### Wave 4 — Stretches, only if all P0 gates pass
- Pick **at most one**: track ID is highest product value; wheel is safest to complete.
- Extension agent edits only its own files (`setmap/recognition.py` or `setmap/camelot_wheel.py`); coordinator integrates.

## 5. Agent handoff checklist (every worker)

1. Confirm no edits to another agent's files.
2. State API/function names and any deviations (expected: none).
3. Provide commands and results for tests run.
4. Flag dependencies, install problems, or model provenance concerns.
5. Do not check in downloaded models, uploaded audio, large temporary outputs, or API secrets.
6. Do not invent example predictions, track IDs, keys, or scores to make UI look complete.

## 6. Acceptance criteria / minimum demo script

1. Launch app, upload a 10–15-minute audio recording, start analysis.
2. Timeline renders BPM/key/energy; key is shown as Camelot (or unknown when uncertain).
3. The user selects a minute, the detail panel updates, and playback starts at the requested time.
4. AI danceability curve shows genuine pretrained predictions; model name/status is visible. If unavailable, UI says so explicitly (and AI gate is not considered complete).
5. CSV/JSON export fields use seconds and documented ranges.
6. The app survives silence, short clips, decoding errors, and missing model files without showing fabricated results.

## 7. Risks and kill switches

| Risk | Mitigation | Stop rule |
|---|---|---|
| Essentia+TensorFlow packaging on Windows | Prefer WSL2 Ubuntu or Linux venv; install AI dependencies separately; smoke-test model immediately | Do not sink the whole day into packaging; keep dashboard working and switch to a **verified** pretrained model adapter only if realistic |
| Tempo half/double errors | Constrain DJ-tempo candidate range where configured; retain confidence; smooth only credible estimates | Never hardcode a monotonic BPM curve |
| Key flicker from percussion/mixed tracks | Chroma aggregation, persistence/hysteresis, low-confidence `None` | Display unknown rather than arbitrary Camelot cells |
| 30-minute inference slow | Resample, batch, optional 10-min quick demo, run AI on sparser windows with honest interpolation/markers | Do not claim each window was ML-inferred if it wasn't |
| Optional Shazam unreliable | Separate opt-in integration and show unknown labels | Never block core analysis |

## 8. Coordinator kickoff prompt for Codex

> You are the SetMap technical coordinator. Read `CR_PLAN.md`, `DESIGN_IMPLEMENTATION.md`, and `AGENTS.md`. Implement Wave 0 and freeze schemas. Then delegate independent tasks to four workers A/B/C/D using the exact ownership table, launching them in parallel only if supported. Do not allow two agents to edit the same file. Integrate in Wave 2, run tests, and deliver a real functioning Streamlit demo. Use no mock music-analysis results in production. If model inference cannot run, keep the DSP demo operational but surface AI as unavailable and report the failed AI release gate. Prioritize P0 features over stretch goals.
