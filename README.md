# SetMap

SetMap turns an uploaded WAV, MP3, MP4, or MPEG4 file into a time-aligned roadmap of BPM, musical key and Camelot code, relative energy, pretrained danceability scores when available, candidate musical events, and optional Shazam track recognition.

## Run with Docker

Build the default image with FFmpeg and the pretrained danceability model, then open http://localhost:8501.

```bash
docker build --platform linux/amd64 -t setmap .
docker run --rm --platform linux/amd64 -p 127.0.0.1:8501:8501 setmap
```

The default build downloads the model from Essentia. On an ARM host, Docker needs AMD64 emulation for this image. To build without the optional AI runtime and model, use the native-platform core image.

```bash
docker build --target core -t setmap-core .
docker run --rm -p 127.0.0.1:8501:8501 setmap-core
```

To generate a 10-minute demo WAV on the host, run this from a writable directory and then upload `demo.wav` in the app.

```bash
docker run --rm --platform linux/amd64 --user "$(id -u):$(id -g)" \
  -v "$PWD:/demo" setmap python -m scripts.make_demo_audio /demo/demo.wav
```

## Run locally on Linux or WSL2

From the repository root, use Python 3.11 or 3.12. The optional TensorFlow runtime was exercised on Linux x86-64 with Python 3.12.

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

For pretrained danceability, stop Streamlit, install the optional runtime and model, then restart the app.

```bash
python -m pip install -r requirements-ai.txt
python -m scripts.setup_model
python -m scripts.smoke_ai /path/to/audio.wav
streamlit run app.py
```

Model setup downloads the official MusiCNN graph and metadata to `models/`. Set `SETMAP_MODEL_DIR` to use a different location. The model uses 16 kHz mono audio and returns two class activations per patch. SetMap averages the danceable class sigmoid activation across patches. The result is a classifier score in [0, 1], with no established probability calibration. [Essentia model metadata](https://essentia.upf.edu/models/classifiers/danceability/danceability-musicnn-msd-2.json)

## Demo

```bash
python -m scripts.make_demo_audio
```

1. Upload the generated WAV or your own recording. MP4 and MPEG4 uploads use their first audio stream. The upload limit is 200 MB by default. An MP3 or compressed MP4 can fit longer recordings where an uncompressed WAV exceeds the limit.
2. Leave the default 15-minute analysis limit or adjust it to between 1 and 30 minutes. Select **Run Analysis**.
3. Use the timestamp slider, a track jump, a key segment, or an event seek button to position the shared timeline. Press Play to listen from that point. Drop navigation starts seven seconds early by default so you can hear the lead-in.
4. Download **feature CSV** for one row per feature window with its actual timestamps. **CSV** retains the original shared grid for existing consumers. **JSON** includes both views, analysis metadata, and separate `events`, `key_segments`, and `recognized_tracks` collections. Download events as CSV or JSON, key segments as CSV, and track segments from the tracklist CSV. The dedicated event JSON includes the candidates before consolidation.

## Identify tracks

In the sidebar, open **Track recognition**, select **Enable automatic track identification**, and click **Recognize Tracks**. It can run on an upload before or after feature analysis and shares the same duration limit. Both Docker images include recognition support. For a local Python installation, install the optional adapter with `python -m pip install -r requirements-recognition.txt`.

SetMap samples up to 12 seconds every 45 seconds by default. The sidebar supports 30–60-second intervals. Up to two requests run at once, with a 15-second timeout and at most two retries per clip. ShazamIO 0.9.0 generates fingerprints locally and sends them to the unofficial Shazam recognition service. An internet connection is required for uncached samples. Misses and service errors have separate statuses. Persistent rate limiting pauses remaining requests for that run. [ShazamIO 0.9.0](https://pypi.org/project/shazamio/0.9.0/)

Use a recording that contains released songs to exercise recognition. The generated demo uses original synthesized audio.

The track lane shows approximate spans. Repeated matches support a span, and a single miss between matching observations can be bridged. Different tracks can leave a possible transition region. Other unsupported intervals appear as Unknown. The evidence level describes the number of detections. A jump button seeks to the first matching sample. Sparse sampling can miss short tracks, overlaps, remixes, or edits.

The app caches matches and explicit misses by source hash, clip bounds, provider version, and recognition settings. Running recognition again retries the failed clips. Select **Refresh cached results** to request every clip again. For Docker cache persistence across container restarts, add this named volume to your run command.

```bash
-v setmap-recognition-cache:/home/setmap/.cache/setmap/recognition
```

The **Download recognition JSON**, **Download raw recognition CSV**, and **Download tracklist CSV** buttons export observations and estimates separately from the feature exports.

## Explore musical structure

The **Musical structure** controls filter candidate types, toggle overlays on the energy lane, and adjust detector sensitivity. Events show their approximate range, a heuristic evidence score, and the measurements that contributed to the decision.

- SetMap measures RMS, energy below 160 Hz, positive spectral flux, and octave-band spectral balance from the decoded preview using 2-second windows and a 1-second hop. It caches these measurements separately from event predictions. Sensitivity changes reuse the measurements, and navigation reuses both caches.
- **Breakdowns** require at least six seconds of reduced intensity, supported by two of RMS, bass RMS, and spectral flux. A five-second median suppresses brief spikes. At default sensitivity, the reduction threshold is 35% relative to louder contexts on both sides within 45 seconds.
- **Drops** require a return after a breakdown. At default sensitivity, two measurements must rise by at least 30% of their recovered level. The rise must be sustained, with 65% of the measured change arriving within one feature window. Nearby duplicate drop candidates use an eight-second cooldown.
- **Transitions** can use repeated detections of two different tracks. A singleton needs corroborating spectral evidence. The time between the last detection of one track and the first of the next defines an uncertainty interval. Audio-only candidates compare spectral distributions across stable five-second contexts with a one-second guard per side. At default sensitivity the novelty threshold starts at 0.30 and may rise against the recording baseline. Either type can be approximate, and a timbral change can happen within one track.

The Camelot strip groups consecutive equivalent estimates and shows uncovered sections as Unknown. The wheel highlights the current key and shows the conventional key name and confidence. Choose **Find a key** to highlight a sector and its conventional harmonic neighbors, then choose a matching segment to seek. **Raw key predictions** lists the underlying observations. Click a plotted observation, a segment, or an event marker to seek. The shared slider and jump controls also provide navigation when a chart has no selectable measurements.

## Reading the roadmap

| Feature | Default window | Default hop |
|---|---:|---:|
| BPM | 45 s | 15 s |
| Key / Camelot | 60 s | 15 s |
| Relative energy | 15 s | 10 s |
| MusiCNN danceability | 30 s | 30 s |

Adjust each window and hop independently under **Window settings**. All times are seconds. Clips under 10 seconds are rejected. A feature uses one partial window for a short clip, or one trailing partial window when it covers new audio and contains at least 10 seconds. The chart places numeric measurements at their window centers. Details show the actual window spans, and Camelot segments merge adjacent matching cells. The legacy controls still format the 30 s / 15 s compatibility grid. Its DSP columns project nearby covering observations, so use the feature CSV or JSON's `feature_windows` for independent measurements. Each AI prediction appears at most once in the compatibility view. Missing values are JSON nulls or blank CSV cells.

- **BPM.** The old smoother acted only when its three estimates were within 8 BPM, so a large isolated disagreement passed through. The new estimator uses onset autocorrelation to refine the beat tracker's raw estimate and evaluate half/double pulses. Neighbor consistency can resolve octave ambiguity or flag isolated conflicts, including truncated tails. Consecutive reliable changes remain visible. Raw BPM remains in the detail panel, exports, and optional chart overlay. Synthetic click tests use a ±2 BPM tolerance. Confidence is a heuristic.
- **Key.** Full-spectrum chroma could be diluted by percussion. The estimator now uses tuned spectral peaks from tonal frames and compares them with the existing 24 key profiles. Two agreeing, confident neighbors can support an isolated ambiguous observation when its own raw candidate agrees. Sustained uncertainty remains Unknown. Mixed tracks can still be ambiguous, and a 60-second window blurs change boundaries. The detail panel and exports preserve raw estimates.
- **Energy.** Relative energy combines RMS (80%) and onset activity (20%), each scaled within the recording using its 5th and 95th percentiles. A constant component drops out of the blend. The measured curve preserves peaks and valleys, and a centered 60-second average uses available observations near the edges. Both are DSP measures in [0, 1].
- **Danceability.** MusiCNN processes 16 kHz mono audio in overlapping patches of 187 frames by 96 bands. The app averages the first output column (`danceable`) from the model's two sigmoid class activations. The score is in [0, 1] and has no established probability calibration. Scores near 1 can reflect model saturation. The chart shows actual inference markers at their window centers with the original scale. [Essentia model metadata](https://essentia.upf.edu/models/classifiers/danceability/danceability-musicnn-msd-2.json) · [Essentia predictor specification](https://essentia.upf.edu/reference/std_TensorflowPredictMusiCNN.html)

The app reuses the active result within the browser session when the upload contents, settings, and model files match. Temporary source files are removed after analysis. The session retains the decoded preview and results until the input changes or the session ends.


### CR-02 verification

The original DJ recording was unavailable. On the original 10-minute synthetic demo, the corrected tempo tracked the three authored regions at about 120, 128, and 134 BPM. On 20 identical 60-second excerpts, the previous key estimator returned 13 Unknown results and the updated estimator returned one. Real MusiCNN outputs on 20 separate inputs ranged from 0.408 to 0.999, with seven at or above 0.99. In two warmed, DSP-only runs on the same host, the previous version took 6.55–6.64 seconds and the updated version took 6.17–6.75 seconds. A separate 30-minute synthetic recording completed DSP analysis and chart construction in about 24 seconds.
