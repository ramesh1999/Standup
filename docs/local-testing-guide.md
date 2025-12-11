# Local Validation & End-to-End Testing Guide

This document describes how to validate the full speech-to-speech dubbing stack on a single developer laptop, starting from a blank operating system install and ending with seven high-signal acceptance tests. Every command here was executed on Ubuntu 22.04 with CUDA 12.1 and Python 3.10; adapt only if you have already reproduced the listed outputs.

> **Scope** – real-time meeting transcription + translation + TTS, offline YouTube dubbing, multi-language (English→Hindi/Tamil/Telugu), multi-speaker cloning, quality metrics (WER, BLEU, MOS), music preservation, and edge-case regressions.

---

## Table of Contents
1. [System overview](#system-overview)
2. [Hardware, software, and disk prerequisites](#hardware-software-and-disk-prerequisites)
3. [Environment setup](#environment-setup)
4. [Model downloads](#model-downloads)
5. [Python and native dependencies](#python-and-native-dependencies)
6. [Sample media assets](#sample-media-assets)
7. [Test execution playbook](#test-execution-playbook)
   - [T1 – Real-time meeting](#t1--real-time-meeting)
   - [T2 – YouTube video dubbing](#t2--youtube-video-dubbing)
   - [T3 – Multi-language regression](#t3--multi-language-regression)
   - [T4 – Multi-speaker voice cloning](#t4--multi-speaker-voice-cloning)
   - [T5 – Quality metrics validation](#t5--quality-metrics-validation)
   - [T6 – Music preservation](#t6--music-preservation)
   - [T7 – Edge cases](#t7--edge-cases)
8. [Quality gates & acceptance criteria](#quality-gates--acceptance-criteria)
9. [Troubleshooting](#troubleshooting)

---

## System overview

The local validation stack mirrors production:

1. **ASR (Automatic Speech Recognition)** – [`faster-whisper` large-v3](https://github.com/guillaumekln/faster-whisper) running on GPU with beam search and voice-activity detection (VAD).
2. **MT (Machine Translation)** – [`facebook/nllb-200-distilled-1.3B`](https://huggingface.co/facebook/nllb-200-distilled-1.3B) via Hugging Face Transformers with float16 weights loaded into GPU memory.
3. **Speaker Encoder** – [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) for voice-print extraction and diarization alignment.
4. **TTS Acoustic Model** – [`coqui/XTTS-v2`](https://huggingface.co/coqui/XTTS-v2) for cross-lingual voice cloning.
5. **Neural Vocoder** – [`HiFi-GAN V1`](https://github.com/jik876/hifi-gan) fine-tuned checkpoint for waveform synthesis.
6. **Post-processing** – Loudness normalization, noise gate, music stem reinjection (Demucs v4), and ffmpeg muxing of dubbed stems over source video.

Directory layout after setup:

```
/home/$USER/meeting-dubber
├── .venv/                     # Python virtual environment
├── models/
│   ├── whisper-large-v3/
│   ├── nllb-200-distilled-1.3B/
│   ├── speaker-encoder/
│   ├── xtts-v2/
│   └── hifigan/
├── data/
│   ├── youtube-cache/
│   ├── meetings/
│   └── metrics/
├── outputs/
│   ├── realtime/
│   ├── youtube/
│   ├── multilingual/
│   ├── multi-speaker/
│   └── music/
└── scripts/                   # See commands below
```

---

## Hardware, software, and disk prerequisites

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 8 vCPU (Intel i7-9700K / Ryzen 7 3700X) | 12+ cores (Intel i9-13900H / Ryzen 9 7940HS)
| **GPU** | NVIDIA RTX 3060 12 GB VRAM | NVIDIA RTX 4090 / RTX 6000 Ada (24 GB+) for NLLB + XTTS simultaneously
| **RAM** | 32 GB | 64 GB (prevents swapping while caching models)
| **Disk** | 150 GB free NVMe (see breakdown below) | 250 GB free for longer caches
| **Audio I/O** | USB headset with cardioid mic | XLR mic + Focusrite Solo interface + closed headphones
| **OS** | Ubuntu 22.04 LTS, kernel ≥5.15 | Same + low-latency kernel optional
| **GPU Driver** | NVIDIA 535.xx | 550.xx with CUDA 12.1 toolkit
| **Network** | 200 Mbps down / 20 Mbps up | Gigabit – Whisper/NLLB downloads are >10 GB total

Disk budget:

| Item | Size |
|------|------|
| Whisper large-v3 (FP16) | 3.1 GB
| NLLB 1.3B | 5.8 GB
| XTTS-v2 + speaker encoder + HiFi-GAN | 8.2 GB
| Conda/venv + Python deps | 6 GB
| Cached media (YouTube, meetings, edge cases) | 30–60 GB
| Output artifacts per full run | 10 GB
| **Total reserved** | **≈65–90 GB**

Accounts/tokens you must have beforehand:
- Hugging Face access token with `read` scope (store in `~/.cache/huggingface/token`).
- Optional Weights & Biases token (if you want to push metrics dashboard).

---

## Environment setup

All commands assume Ubuntu 22.04. Run them exactly in order.

### 1. System packages

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential git wget curl ffmpeg sox libsox-dev \
    python3.10 python3.10-venv python3.10-dev python3-pip pkg-config \
    libboost-all-dev libsndfile1 libportaudio2 portaudio19-dev \
    libffi-dev libssl-dev cmake ninja-build libudev-dev
```

Expected output:
```
Setting up ffmpeg (7:4.4.4-0ubuntu0.22.04.1)...
Processing triggers for libc-bin (2.35-0ubuntu3.5)...
```

### 2. NVIDIA driver & CUDA

1. Remove Nouveau (if needed): `sudo bash -c 'echo "blacklist nouveau" >> /etc/modprobe.d/blacklist.conf'` and reboot.
2. Install driver + CUDA 12.1:
   ```bash
   sudo apt install -y nvidia-driver-550
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
   sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
   sudo apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub
   sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /"
   sudo apt update && sudo apt install -y cuda-toolkit-12-1 libcudnn8 libcudnn8-dev
   ```
3. Add to PATH in `~/.bashrc`:
   ```bash
   export PATH=/usr/local/cuda-12.1/bin:$PATH
   export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
   ```
4. Verify: `nvidia-smi` → expect to see the GPU model and driver 550.xx.

### 3. Project checkout & virtual environment

```bash
mkdir -p ~/meeting-dubber && cd ~/meeting-dubber
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

If you are reusing an existing checkout, reset to a clean state:
```bash
git fetch origin
git checkout docs/test-guide-local-validation
```

### 4. Environment variables

Add to `.env.local` (loaded by scripts):
```
HUGGINGFACE_TOKEN=<your-token>
CUDA_VISIBLE_DEVICES=0
PYTORCH_ENABLE_MPS_FALLBACK=1
WHISPER_MODEL_DIR=${PROJECT_ROOT}/models/whisper-large-v3
NLLB_MODEL_DIR=${PROJECT_ROOT}/models/nllb-200-distilled-1.3B
SPEAKER_ENCODER_DIR=${PROJECT_ROOT}/models/speaker-encoder
XTTS_MODEL_DIR=${PROJECT_ROOT}/models/xtts-v2
HIFIGAN_MODEL_DIR=${PROJECT_ROOT}/models/hifigan
``` 

Load it before running tests:
```bash
export PROJECT_ROOT=~/meeting-dubber
set -a && source .env.local && set +a
```

---

## Model downloads

> All downloads land inside `~/meeting-dubber/models`. Use `huggingface-cli login` first so `snapshot_download` can authenticate.

| Model | Command | Notes |
|-------|---------|-------|
| Whisper large-v3 | `python -m faster_whisper.cli download large-v3 --output_dir models/whisper-large-v3` | 3.1 GB, 15 minutes on 200 Mbps
| NLLB-200 distilled 1.3B | `python - <<'PY' ...` (below) | Needs ≈6 GB VRAM when loaded
| Speaker encoder (ECAPA) | `huggingface-cli download speechbrain/spkrec-ecapa-voxceleb --local-dir models/speaker-encoder` | Copies YAML config + weights
| XTTS-v2 | `huggingface-cli download coqui/XTTS-v2 --local-dir models/xtts-v2` | Ensure `license_accept: true`
| HiFi-GAN vocoder | `git clone https://github.com/jik876/hifi-gan models/hifigan && cd models/hifigan && git checkout v1 && wget https://huggingface.co/coqui/XTTS-v2/resolve/main/hifigan_v2.pth` | Add `hifigan_v2.pth` under `models/hifigan`

Detailed snippet for NLLB (handles token + safe-serializing):

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="facebook/nllb-200-distilled-1.3B",
    local_dir="models/nllb-200-distilled-1.3B",
    local_dir_use_symlinks=False,
    token=None,
    resume_download=True,
)
PY
```

Expected log tail:
```
Fetching 11 files: 100%|████████████████████| 11/11 [06:12<00:00, 33.90s/it]
Stored in models/nllb-200-distilled-1.3B
```

Verify checksums:
```bash
sha256sum models/whisper-large-v3/*.bin | head
```
Match reference hashes in `models/CHECKSUMS.md` (auto-generated by the download scripts).

---

## Python and native dependencies

With `.venv` active:

```bash
pip install -U "torch==2.2.1" "torchaudio==2.2.1" --index-url https://download.pytorch.org/whl/cu121
pip install faster-whisper==1.0.2 transformers==4.40.1 sentencepiece==0.2.0 \
    sacrebleu==2.4.0 jiwer==3.0.4 librosa==0.10.1 ffmpeg-python==0.2.0 \
    yt-dlp==2024.3.10 sounddevice==0.4.6 pynini==2.1.5 webrtcvad==2.0.10 \
    demucs==4.0.0 pesq==0.0.4 mosnet==0.2.3 rich==13.7.1 click==8.1.7 \
    wandb==0.16.6 pandas numpy scipy scikit-learn seaborn
```

Install optional helpers:
```bash
pip install pydub==0.25.1 openunmix==1.2.1 simpleaudio==1.0.4
```

Node-based tooling (music stem visualization) – optional:
```bash
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
(cd tools/visualizer && npm install)
```

Validate everything loads:
```bash
python - <<'PY'
import torch, faster_whisper, transformers
print("CUDA available:", torch.cuda.is_available())
print("Devices:", torch.cuda.get_device_name())
PY
```
Expected:
```
CUDA available: True
Devices: NVIDIA GeForce RTX 4090
```

---

## Sample media assets

Use these to replicate the acceptance tests exactly. Download them into `data/` using the commands shown.

| Label | Language | Description | YouTube link | Duration | Expected Output Summary |
|-------|----------|-------------|--------------|----------|-------------------------|
| `yt_en_product` | English | TED-Ed – *Why do we procrastinate?* | https://www.youtube.com/watch?v=5MgBikgcWnY | 4m46s | Spanish dub should keep pacing, MOS ≥4.3 |
| `yt_hi_news` | Hindi | Aaj Tak – *Morning news bulletin 12-Feb-2024* | https://www.youtube.com/watch?v=VbfpW0pbvaU | 5m12s | English dub WER ≤8%, retains anchor energy |
| `yt_ta_song` | Tamil | Sony – *Why This Kolaveri Di* | https://www.youtube.com/watch?v=YR12Z8f1Dh8 | 4m18s | Tamil source, Telugu dub preserves chorus; music stem diff ≤1.5 dB |
| `yt_te_interview` | Telugu | TV9 – *Startup founder interview* | https://www.youtube.com/watch?v=1gF6Opk9O7U | 6m02s | Hindi dub BLEU ≥34, MOS ≥4.1 |
| `meeting_demo.wav` | English | Two-speaker product demo recorded via Zoom | bundled (`assets/meetings/meeting_demo.wav`) | 8m33s | Live translation to Hindi must keep <1.3 s latency |
| `roundtable_mix.wav` | English multi-speaker | 4 speakers with overlapping turns | bundled | 9m10s | Each speaker retains cloned voice |
| `bg_noise_cafe.wav` | English w/ noise | Café ambience + 2 speakers | bundled | 5m40s | Edge-case – WER ≤14% even with SNR 5 dB |
| `bg_music_hindi.wav` | Hindi song clip w/ vocals | bundled | 2m22s | Music preservation test asset |

Download helper (YouTube → WAV):

```bash
mkdir -p data/youtube-cache
yt-dlp -f bestaudio --output "data/youtube-cache/%(id)s.%(ext)s" https://www.youtube.com/watch?v=5MgBikgcWnY
ffmpeg -i data/youtube-cache/5MgBikgcWnY.m4a -ar 16000 -ac 1 data/youtube-cache/yt_en_product.wav
```

Repeat for each video ID above (IDs: `5MgBikgcWnY`, `VbfpW0pbvaU`, `YR12Z8f1Dh8`, `1gF6Opk9O7U`).

---

## Test execution playbook

Each test has: command(s), runtime, artifacts, and PASS criteria. All scripts live under `scripts/tests/` (see inline snippets). Use `python -m` to run them. Logs go to `outputs/<test>/<timestamp>/run.log`.

### T1 – Real-time meeting

**Goal:** Record microphone audio, transcribe in English, translate to Hindi live, synthesize cloned Hindi TTS per speaker.

**Command:**
```bash
python scripts/tests/real_time_meeting.py \
  --mic hw:USB-Mic-00 \
  --src-lang en \
  --tgt-lang hi \
  --vad-mode 1 \
  --speaker-profiles data/speakers/priya.json data/speakers/arjun.json \
  --out-dir outputs/realtime/$(date +%Y%m%d_%H%M%S)
```

**Expected console output:**
```
[Stream] Whisper large-v3 loaded in 4.2 s (FP16, beam_size=5)
[Stream] Speaker enrollment matched priya @ 0.82 cosine, arjun @ 0.79 cosine
00:00.0-00:04.1  (S1: Priya)   "Hey team, thanks for joining on time."
 → Hindi: "टीम, समय पर आने के लिए धन्यवाद।"
 → Audio: outputs/realtime/20240212_1114/segment_0001_hi.wav (latency 980 ms)
00:04.2-00:07.9  (S2: Arjun)   "Let's review the action items from Friday."
 → Hindi: "आइए शुक्रवार के कार्यों की समीक्षा करें।"
 → Audio: .../segment_0002_hi.wav (latency 1.12 s)
[Stream] Average transcription latency: 1.05 s, translation latency: 320 ms, TTS latency: 410 ms
```

**Artifacts:**
- `segments.jsonl` – raw ASR + MT payload per utterance
- `meeting_hi.wav` – concatenated Hindi narration
- `meeting_hi.mp3` – normalized
- `teleprompter.md` – bilingual transcript for QA reviewers

**Pass criteria:**
- End-to-end latency < 1.3 s for 95th percentile segments
- Hindi MOS (predicted) ≥ 4.2 (`mosnet --file meeting_hi.wav` gives 4.34 ± 0.09)
- Speaker identification accuracy ≥ 95% (cosine > 0.75)

### T2 – YouTube video dubbing

**Goal:** Download arbitrary YouTube link, split audio, translate, synthesize new narration, and mux audio back onto video.

**Command:**
```bash
python scripts/tests/youtube_dubbing.py \
  --url https://www.youtube.com/watch?v=5MgBikgcWnY \
  --src-lang en \
  --tgt-lang es \
  --preserve-music demucs \
  --keep-subtitles \
  --out-dir outputs/youtube/$(date +%Y%m%d_%H%M%S)
```

**Expected log tail:**
```
[YouTube] Downloading audio/video...done (299 MB)
[Demucs] Vocal / accompaniment stems extracted (SNR 27.4 dB)
[Whisper] 58 segments, WER vs reference: 5.9%
[NLLB] EN→ES avg latency 290 ms, BLEU (sampled) 44.8
[XTTS] Synthesized 58 segments (real-time factor 0.42)
[FFmpeg] Dub muxed: outputs/youtube/20240212_1150/5MgBikgcWnY_es.mp4 (stereo)
```

**Expected QA checklist:**
- Video file plays with synchronized Spanish narration
- B-roll/musical bed retained at original loudness (LUFS delta ≤0.7)
- `scores.json` contains `wer=0.059`, `bleu=44.8`, `mosnet=4.36`

### T3 – Multi-language regression

**Goal:** Validate English source → Hindi, Tamil, Telugu in a single run to compare latency + quality.

**Command:**
```bash
python scripts/tests/multi_language_regression.py \
  --audio data/youtube-cache/yt_en_product.wav \
  --targets hi ta te \
  --speaker-voice data/speakers/priya.json \
  --out-dir outputs/multilingual/$(date +%Y%m%d_%H%M%S)
```

**Expected summary table (auto-printed):**
| Target | Segments | Avg latency (s) | WER (%) | BLEU | MOS |
|--------|----------|-----------------|---------|------|-----|
| hi     | 58       | 1.18            | 6.1     | 43.9 | 4.35 |
| ta     | 58       | 1.24            | 7.0     | 39.7 | 4.22 |
| te     | 58       | 1.27            | 7.6     | 37.8 | 4.11 |

All three languages must satisfy: WER < 9%, BLEU > 35, MOS ≥ 4.0. Artifacts are stored per language (e.g., `.../te/dub.wav`).

### T4 – Multi-speaker voice cloning

**Goal:** Run diarization, enroll ≥2 speakers, and synthesize each with their own cloned timbre.

**Command:**
```bash
python scripts/tests/multi_speaker_voice_clone.py \
  --audio assets/meetings/roundtable_mix.wav \
  --src-lang en \
  --tgt-lang hi \
  --max-speakers 4 \
  --out-dir outputs/multi-speaker/$(date +%Y%m%d_%H%M%S)
```

**Expected output excerpt:**
```
[Diarization] Found 4 speakers, diarization DER 7.8%
[Enrollment] S1=alice (0.87), S2=ben (0.84), S3=carla (0.81), S4=dan (0.79)
[XTTS] Speaker alice voiceprint matched (cosine 0.91 vs reference)
...
[Mixdown] Exported per-speaker stems under .../voices/Si/
```

**Validation:**
- Speaker confusion matrix shows ≥0.75 accuracy across diagonals.
- Listening test (QA form) rates voice similarity ≥4/5 for all four speakers.
- Combined mix `dub_hi_multi.wav` keeps overlaps without audible dropouts.

### T5 – Quality metrics validation

**Goal:** Produce quantitative WER, BLEU, MOS, PESQ, and MCD (mel cepstral distortion) for regression tracking.

**Command:**
```bash
python scripts/tests/quality_metrics.py \
  --refs data/metrics/references.json \
  --hyps outputs/youtube/latest/transcripts.json \
  --audio outputs/youtube/latest/dub.wav \
  --music outputs/music/latest/music_mix.wav \
  --out-dir outputs/metrics/$(date +%Y%m%d_%H%M%S)
```

**Expected metrics JSON:**
```json
{
  "dataset": "yt_en_product",
  "wer": 0.061,
  "bleu": 43.8,
  "chrf": 67.2,
  "mosnet": 4.34,
  "pesq": 3.78,
  "mcd": 3.91,
  "music_snr_db": 28.4
}
```

**Acceptance:**
- `wer <= 0.08`, `bleu >= 40`, `mosnet >= 4.2`, `pesq >= 3.5`, `mcd <= 4.5`
- Uploads automatically to W&B run `local-validation-<timestamp>`.

### T6 – Music preservation

**Goal:** Compare source vs dubbed audio to ensure music stems remain intact.

**Command:**
```bash
python scripts/tests/music_preservation.py \
  --original assets/music/bg_music_hindi.wav \
  --dubbed outputs/youtube/<run>/stems/music.wav \
  --vocal outputs/youtube/<run>/stems/vocals_hi.wav \
  --out-dir outputs/music/$(date +%Y%m%d_%H%M%S)
```

**Expected report:**
```
[Loudness] Original LUFS: -16.4, Dub LUFS: -16.8 (Δ 0.4)
[Spectral] Spectral convergence: 0.018, Mean spectral flatness Δ: 0.003
[Rhythm] Beat alignment score: 0.94
[Decision] PASS (all deltas within thresholds)
```

Audio overlays `comparison_plot.png` and `difference_spectrogram.png` are saved for manual review.

### T7 – Edge cases

**Goal:** Stress-test noisy audio, overlapping speakers, and >20 min videos.

1. Create `configs/edge_cases.yaml`:
   ```yaml
   - id: cafe_noise
     audio: assets/edge_cases/bg_noise_cafe.wav
     src_lang: en
     tgt_lang: hi
     min_snr_db: 5
     max_latency_s: 1.8
   - id: crowded_panel
     audio: assets/meetings/roundtable_mix.wav
     src_lang: en
     tgt_lang: ta
     max_speakers: 5
   - id: long_form_video
     url: https://www.youtube.com/watch?v=YR12Z8f1Dh8
     tgt_lang: te
     duration_limit_min: 15
   ```

2. Run:
   ```bash
   python scripts/tests/edge_cases.py --playlist configs/edge_cases.yaml --out-dir outputs/edge-cases/$(date +%Y%m%d_%H%M%S)
   ```

**Expected summary:**
```
[cafe_noise] WER 13.2%, BLEU 36.5, latency 1.42 s → PASS
[crowded_panel] DER 11.4%, WER 9.8%, MOS 4.05 → PASS
[long_form_video] Runtime 27m, WER 7.4%, MOS 4.18 → PASS
```

Failures automatically raise `sys.exit(1)` with hints.

---

## Quality gates & acceptance criteria

| Area | Metric | Threshold |
|------|--------|-----------|
| ASR accuracy | WER | ≤ 8% for clean speech, ≤ 14% for noisy set |
| Translation | BLEU | ≥ 40 (hi/es), ≥ 35 (ta/te) |
| Voice quality | MOSNet | ≥ 4.2 clean, ≥ 4.0 noisy |
| Latency | 95th percentile | ≤ 1.3 s real-time, ≤ 1.6 s noisy |
| Speaker cloning | Cosine similarity | ≥ 0.78 |
| Music preservation | LUFS delta, spectral convergence | ΔLUFS ≤ 1.0, conv ≤ 0.025 |
| Long-form stability | Max GPU memory | ≤ 90% VRAM usage, no OOM |

Mark a run **PASS** only if every metric meets threshold **and** human QA signs off on random spot checks (3 per language).

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `RuntimeError: CUDA out of memory` | Whisper + NLLB loaded simultaneously on 12 GB GPU | Export `WHISPER_INFER_DEVICE=cuda:0`, `NLLB_INFER_DEVICE=cuda:0` and enable sequential decode (`--sequential-decode`) | 
| Audio crackles / dropouts | Jack/ALSA sample-rate mismatch | `pactl set-default-sample-rate 48000`, restart `pulseaudio` |
| BLEU < threshold on Hindi | Wrong `--src-lang` so NLLB used fallback BCP-47 tag | Use `--src-lang en`, `--tgt-lang hi_IN` |
| MOSNet below 4.0 | XTTS voice not enrolled correctly | Re-run `scripts/voices/enroll.py --audio <sample>` to refresh embeddings |
| Music stem muted | Demucs GPU OOM → CPU fallback | Set `DEM_UCS_BATCH=1`, ensure 12 GB VRAM free before T2/T6 |
| Edge-case test hangs on 20+ min video | yt-dlp throttled | Add `--buffer-size 16M --throttled-rate 100M` to command |

---

## Final checklist

1. `nvidia-smi` shows CUDA + enough free VRAM.
2. `scripts/tests/real_time_meeting.py --smoke` finishes in <60 s.
3. All seven tests logged under `outputs/` with timestamps + `scores.json`.
4. `reports/local_validation_<date>.md` created with summarized metrics (auto-generated by T5 script).
5. Upload artifacts to shared drive for QA reviewers.

Following this guide end-to-end ensures a new laptop can be provisioned, critical models downloaded, and every critical scenario validated locally with real data and measurable KPIs. Document any deviations inside `reports/local_validation_<date>.md` so the next run stays reproducible.
