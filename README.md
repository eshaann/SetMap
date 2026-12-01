# SetMap

SetMap turns an uploaded WAV, MP3, or MP4 into a time-aligned roadmap of BPM, musical key and Camelot code, relative energy, and optional pretrained danceability scores.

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

1. Upload the generated WAV or your own recording. MP4 uploads use their first audio stream. The upload limit is 200 MB by default. An MP3 or compressed MP4 can fit longer recordings where an uncompressed WAV exceeds the limit.
2. Leave the default 15-minute analysis limit or adjust it to between 1 and 30 minutes. Select **Run Analysis**.
3. Move the timestamp slider to inspect the same second across all charts and in the detail panel. Press Play to listen from the selected second using the decoded mono audio.
4. Download CSV for per-window rows or JSON for the rows, source and analyzed durations, settings, model name, and warnings.

## Reading the roadmap

- Window times and export timestamps use seconds. Defaults are 30-second windows and a 15-second hop. A trailing partial window must cover new audio and last at least 10 seconds. Clips under 10 seconds are rejected.
- BPM is in beats per minute. Breakdowns, changing rhythm, and half-time or double-time interpretations can make tempo uncertain. Mixed tracks and percussion can also make key estimates uncertain. Low-confidence estimates appear as Unknown. Confidence values are heuristic scores in [0, 1]. The Camelot strip suppresses isolated key changes between matching neighboring keys. Details and exports preserve the window estimates.
- Relative energy combines RMS and onset activity, each scaled within the recording using its 5th and 95th percentiles. Scores are in [0, 1]. Constant and silent recordings can have zero energy throughout.
- Danceability runs on a subset of windows, typically every 30 seconds. Chart markers represent inferred windows. Missing estimates are JSON nulls or blank CSV cells. AI status is `ok`, `unavailable`, `error`, or `not_run`.
- The app reuses the active result within the browser session when the upload contents, settings, and model files match. Temporary source files are removed after analysis. The session retains the decoded preview and results until the input changes or the session ends.
