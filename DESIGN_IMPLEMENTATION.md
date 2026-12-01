# SetMap — Technical Design & Implementation Specification

**Purpose:** Build a one-day, presentation-ready AI-assisted DJ set roadmap from uploaded MP3/WAV/MP4 recordings.  
**Audience:** Codex coordinator + specialized subagents.  
**Authority:** If there is ambiguity, honor `CR_PLAN.md` scope and the contracts here. No fake inference, no fabricated benchmarks.

## 1. Product story and user flow

1. User uploads an MP3/WAV/MP4 set, selects analysis range (default first 15 min; up to 30 min supported) and starts analysis.
2. App extracts mono audio with FFmpeg (22,050 Hz sample rate for standard DSP).
3. System computes sliding-window features and optional pretrained-ML danceability predictions.
4. Dashboard displays **BPM**, **relative energy**, **Camelot-key progression**, **AI danceability** on a common time axis; labels unknown estimates.
5. Clicking/selecting a time bucket updates details and gives audio playback from that timestamp.
6. User exports real feature records as CSV/JSON.

Track recognition, transition detection, Camelot wheel, and set summarization are optional P1 features; they must not block P0.

## 2. Architecture

```mermaid
flowchart TD
  A[Upload audio or video] --> B[FFmpeg decode / resample]
  B --> C[Sliding 30-second windows, hop 15 seconds]
  C --> D[DSP: tempo, key/chroma, RMS/onset]
  C --> E[Pretrained AI: danceability model]
  D --> F[Normalize + validate schema]
  E --> F
  F --> G[Content-hash cache + CSV/JSON]
  G --> H[Streamlit/Plotly roadmap]
  H --> I[Selected timestamp + audio playback]
  G -. optional .-> J[Track recognition / transition labels]
```

No database or backend server is necessary; single-process Streamlit + local cache suffices. Keep `setmap` processing functions UI-agnostic.

## 3. Data contracts

### `WindowConfig`
```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class WindowConfig:
    window_seconds: float = 30.0
    hop_seconds: float = 15.0
    sample_rate: int = 22050
    max_duration_seconds: float = 1800.0
    min_window_seconds: float = 10.0
    tempo_min_bpm: float = 70.0
    tempo_max_bpm: float = 200.0
```

### `WindowFeatures`
```python
@dataclass
class WindowFeatures:
    start_s: float
    end_s: float
    center_s: float
    bpm: float | None = None
    bpm_confidence: float | None = None
    key: str | None = None             # e.g. 'A minor'
    camelot: str | None = None         # e.g. '8A'
    key_confidence: float | None = None
    energy: float | None = None        # relative to uploaded set, in [0,1]
    danceability: float | None = None  # pretrained output, normalized [0,1] only if semantics verified
    ai_status: str = 'not_run'         # ok | unavailable | error | not_run
    raw_rms: float | None = None       # for normalization/audit
    onset_strength: float | None = None
```

### `AnalysisResult`
```python
@dataclass
class AnalysisResult:
    source_name: str
    duration_s: float
    analyzed_duration_s: float
    config: WindowConfig
    windows: list[WindowFeatures]
    model_name: str | None = None
    warnings: list[str] = field(default_factory=list)
    cache_key: str | None = None
```

**Unit standards:** times seconds; audio amplitude linear in [-1, 1]; BPM beats/min; scores [0, 1] only when valid, missing values serialized as null (never NaN); timestamp list sorted ascending; end_s > start_s; `center_s=(start_s+end_s)/2`.

## 4. Audio ingestion and windowing (Agent A)

- Accept uploaded audio/video via `tempfile`/a unique hashed cache path; never trust original filenames or shell-interpolate them.
- Use `subprocess.run([...], check=True, timeout=..., capture_output=True)` for FFmpeg; call `ffmpeg -nostdin -y -i INPUT -vn -ac 1 -ar 22050 -f wav OUTPUT`; consider `-t` for chosen cap. Validate existence and nonempty decoded samples; show actionable error if FFmpeg absent.
- Use `soundfile.read` or librosa to produce 1-D `np.float32` mono samples; clip to [-1,1] only if necessary; avoid repeated decoding.
- Sliding windows 30 s with 15 s hop. Include final shorter window **only** when >=10 s; avoid duplicate last window. For recordings shorter than 30 s, create a single window if >=10 s. Reject shorter clips with user-facing explanation.
- Source audio remains available in the temporary/cache location for `st.audio` selection; clean unused uploaded temp files appropriately.
- Generate at least one deterministic test tone/pulse fixture and a silence fixture without any copyrighted recording.

## 5. DSP features (Agent A)

### BPM
- Derive onset envelope with librosa; estimate BPM with `librosa.beat.beat_track` (tempo output may be a NumPy array, normalize with `float(np.asarray(tempo).reshape(-1)[0])`).
- Guard empty/silent windows, warnings and NaNs; emit `None` with confidence for unreliable estimates.
- BPM trajectories: support resolving half/double tempo candidates to a configured DJ-oriented range; avoid aggressive changes based only on previous BPM. Use median smoothing on credible windows, recording if smoothing applied.
- Detect *changes* only when values persist across at least two windows or a configurable hysteresis threshold. Do not assume the set continuously accelerates.

### Key / Camelot
- Compute `librosa.feature.chroma_stft` (optionally harmonic component from HPSS only if performance allows). Average chroma across the window.
- Compare 12 rotations of major/minor Krumhansl-style profiles via normalized correlation; choose highest label with score confidence derived from top-two margin. If weak or percussion dominated, `key=None` and `camelot=None`.
- Ensure correct 24-key mapping. Canonical examples: C major=8B, A minor=8A, G major=9B, E minor=9A, F major=7B, D minor=7A, C minor=5A.
- Suppress one-window flicker for the display but retain raw estimates for diagnostics; overlapping tracks may make true key indeterminate.

### Energy
- Compute per-window RMS and onset-strength summary; derive a *within-this-set* relative energy (0–1) using robust 5th–95th percentile normalization. For constant/silent input use zero or unavailable, not division by zero.
- Explain that this is a DSP proxy for energy, **not** a learned AI energy score. Use separate curves for RMS/energy and model danceability.

## 6. AI model component (Agent B)

**P0 model:** pretrained Essentia danceability classifier (MusiCNN). The documented examples include `TensorflowPredictMusiCNN` and model file `danceability-musicnn-msd-2.pb` (verify compatibility, expected input sample rate and output node with installed Essentia). Useful sources:
- https://essentia.upf.edu/models.html
- https://essentia.upf.edu/essentia_python_examples.html
- https://essentia.upf.edu/tutorial_tensorflow_auto-tagging_classification_embeddings.html

Implementation guidance:
1. AI inference must be in `setmap/ai_model.py`, with lazy model loading and clear `ModelUnavailable`/`ModelInferenceError` types.
2. Never check in model weights. Document/download allowed model file from its official source and record model version.
3. Essentia TensorFlow build is more practical under WSL2/Linux than native Windows. Keep core dependencies independent from it.
4. Resample to the model's actual documented rate (often 16 kHz for MusiCNN examples—verify before using). Do not assume the DSP sample rate meets model requirements.
5. Verify whether the predicted output is two-class `danceable/not danceable`, class order, and required tensor shape. Only expose `[0,1]` **danceability probability** after verifying model metadata/output semantics; otherwise expose raw labeled outputs with descriptive names and leave normalized danceability absent.
6. For long recordings, support AI inference on 30 s windows at coarser 30–60 s cadence; chart only genuinely inferred times. No silent interpolation represented as measurements.
7. `ai_status='unavailable'` plus warning if model missing; `error` for failed inference; no fallback that silently substitutes energy values.
8. Add a smoke script to run one real window and print model name, tensor shape, model outputs and valid inferred scalar; integration gate requires successful real inference.

**Contingency:** If Essentia cannot install, coordinator may substitute another *verified* pretrained audio tagging classifier (e.g. an official open model), preserving interface and updating documentation/model semantics. Do not silently relabel a genre classifier as danceability. If none functions, mark AI unavailable and report that required AI demo gate remains unsatisfied.

## 7. Dashboard and interaction (Agent C)

Layout:
- Sidebar: upload, analysis duration, window/hop settings (advanced), Run Analysis, model availability, download.
- Header: filename, analyzed length, windows, AI model/status.
- Shared time axis: (1) BPM step/line with gaps for unknown, (2) normalized energy curve, (3) horizontal categorical Camelot timeline with unknown state, (4) ML danceability where available.
- Detail panel: selected time, BPM/confidence, key/Camelot/confidence, relative energy, danceability/status.
- Audio player: `st.audio` on decoded/retained audio with `start_time` as integer seconds. Can use selectbox/slider if Plotly selection API is not stable. UI controls must genuinely update view.
- Exports: windows.csv and analysis.json; include warnings, model provenance, params in JSON.

Implementation:
- `setmap/charts.py` pure Plotly functions based only on `WindowFeatures` list, not Streamlit state.
- `setmap/ui_components.py` reusable display helpers; coordinator writes top-level `app.py`.
- Use actual numeric values, null gaps, consistent colors. Do not imply numeric linearity for Camelot codes or use Camelot key numbers as chronological pitch frequencies.
- Render empty state, unavailable AI, bad input and silent recordings thoughtfully.
- `st.plotly_chart(fig, on_select='rerun', selection_mode='points')` is optional; slider/selector is a robust default.

## 8. Pipeline, errors and caching (Coordinator)

- `analyze_file` validates config; decode once; compute DSP by window; compute AI where enabled and supported; normalize across entire set; construct `AnalysisResult`.
- Cache key is SHA-256 of uploaded bytes + normalized config + algorithm version + model ID/weights version. Only cache valid results; never let one file reuse another's outputs.
- Use `st.cache_data` for results, `st.cache_resource` only for stable model resources if supported. Avoid storing user audio forever; provide clear cleanup rules.
- Display progress. Safe exceptions include `DecodeError`, `InvalidAudioError`, `ModelUnavailable`, `ModelInferenceError`, and `AnalysisError`; UI shows useful messages without tracebacks in normal mode.
- JSON serializes numpy scalars and arrays explicitly to Python values. Reject non-finite values.

## 9. Tests and sample files (Agent D + owner-specific tests)

| Test | Expected outcome |
|---|---|
| 120 s waveform, 30 s windows/15 s hop | Correct increasing timestamps and boundary policy |
| 7 s input | Clear validation failure |
| Silence | No invented BPM/key; stable energy |
| Synthetic click track at 128 BPM | Tempo is near 128 or documented half/double candidate within tolerance |
| Pure C major and A minor chord-like signals | Key mapper is correct; key estimator confidence may be uncertain |
| 24-key Camelot mapping | Exact known mappings + uniqueness |
| Constant energy | No divide-by-zero, bounded scores |
| Fake AI adapter returns unavailable | UI/pipeline marks unavailable; never inserts default probability |
| Fixture records with nulls | Chart creation and timestamp navigation do not crash |
| WAV smoke test | End-to-end pipeline outputs valid schema and exports |

Testing shouldn't depend on downloading proprietary DJ recordings or external API calls. Network-dependent recognition/model acquisition can have separately marked smoke tests.

## 10. Repository tree

```text
setmap/
  __init__.py
  schema.py            # coordinator shared contracts
  audio.py             # Agent A decode/windowing
  features.py          # Agent A DSP/key/tempo/energy
  ai_model.py          # Agent B pretrained model adapter
  charts.py            # Agent C Plotly figs
  ui_components.py     # Agent C UI helpers
  pipeline.py          # coordinator orchestration/cache
  recognition.py       # OPTIONAL stretch agent
app.py                 # coordinator Streamlit entrypoint
scripts/
  setup_model.py       # Agent B
  make_demo_audio.py   # Agent D
  smoke_ai.py          # Agent B
requirements.txt
requirements-ai.txt
README.md
AGENTS.md
CR_PLAN.md
DESIGN_IMPLEMENTATION.md
tests/
  conftest.py
  test_audio.py
  test_features.py
  test_ai_model.py
  test_charts.py
  test_contracts.py
  test_integration.py
```

## 11. Setup assumptions / commands

```bash
# On Linux or WSL2 Ubuntu with Python 3.11 and FFmpeg installed:
sudo apt-get update && sudo apt-get install -y ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
# AI model setup is platform-specific: see README + requirements-ai.txt
pytest -q
streamlit run app.py
```

Core dependencies: `streamlit`, `numpy`, `scipy`, `librosa`, `soundfile`, `plotly`, `pandas`, `pytest`. Pin a tested compatible set during integration; do not guess that latest versions will always work together.

## 12. Evaluation for demonstration (not formal report)

- **Synthetic signal check:** Click track tempo detection produces plausible BPM; silence produces missing/zero safely.
- **Real set:** Show at least three regions with meaningfully different energy and inspect them via playback.
- **AI check:** Show classifier output for at least two distinct windows, with real model provenance and no claims of human-validated accuracy.
- **Caveats to show in UI:** mixed-track key can be unstable; breakdown tempo may be ambiguous; energy is relative; danceability is a pretrained prediction, not a universal truth.

## 13. Stretch implementation interface

### Track recognition (P1)
- Opt-in adapter `recognize_windows(audio_path: Path, timestamps_s: list[float]) -> list[TrackMatch]`.
- Request only a few 10–15 s samples (e.g. once per minute); store `timestamp`, `artist`, `title`, `provider`, `confidence?` (only if returned), `status`.
- Avoid duplicates within contiguous sections; no hallucinated labels. Limit network calls, respect provider terms.
- ShazamIO unofficial interface can break or fail on layered DJ audio; fallback to unknown.

### Interactive Camelot wheel (P1)
- Render 24 segments with correct keys. Highlight selected key; if low-confidence/missing, highlight none. Wheel is visualization only, not additional inference.

### Transition annotations (P1)
- Only label **candidate transitions** when stable changes persist. Track ID transitions (if available) are stronger evidence than raw key/BPM changes; use confidence/uncertainty wording.

## 14. Reference documentation

- Librosa beats/tempo: https://librosa.org/doc/latest/generated/librosa.beat.beat_track.html
- Essentia models: https://essentia.upf.edu/models.html
- Essentia TensorFlow classifiers: https://essentia.upf.edu/tutorial_tensorflow_auto-tagging_classification_embeddings.html
- Streamlit `st.audio`: https://docs.streamlit.io/develop/api-reference/media/st.audio
- Streamlit Plotly charts: https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart
- ShazamIO (optional): https://github.com/shazamio/ShazamIO
