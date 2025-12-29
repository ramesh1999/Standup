from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from .orchestration import (
    Artifact,
    FileQueue,
    JobCheckpointStore,
    JobState,
    PipelineContext,
    PipelineError,
    PipelineStep,
    StepResult,
    job_runner,
    require_dependency,
)
from .quality_validator import QualityValidator
from .realtime_orchestrator import (
    GlowTTSHiFiGANStep,
    NLLBTranslationStep,
    SpeakerExtractionStep,
    WhisperASRStep,
)

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SpeakerSegment:
    speaker_id: str
    start: float
    end: float
    text: str
    audio: Optional["np.ndarray"] = None


class VideoDownloadStep(PipelineStep):
    """Download video from YouTube/Instagram using yt-dlp."""

    name = "video_download"

    def run(self, ctx: PipelineContext, url: str) -> StepResult:
        ytdlp = require_dependency("yt_dlp", "pip install yt-dlp")

        output_path = ctx.store.artifacts_dir(ctx.job.job_id) / "downloaded_video.mp4"
        ydl_opts = {
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "outtmpl": str(output_path.with_suffix("")),
            "quiet": True,
            "no_warnings": True,
        }

        try:
            with ytdlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            raise PipelineError(f"Failed to download video: {e}") from e

        possible_paths = [
            output_path,
            output_path.with_suffix(".mkv"),
            output_path.with_suffix(".webm"),
        ]
        video_path = None
        for p in possible_paths:
            if p.exists():
                video_path = p
                break

        if not video_path or not video_path.exists():
            raise PipelineError(f"Downloaded video not found at expected paths")

        artifact = Artifact(name="downloaded_video", path=str(video_path))
        return StepResult(outputs={"video_path": str(video_path)}, artifacts=[artifact])


class AudioExtractionStep(PipelineStep):
    """Extract audio track from video."""

    name = "audio_extraction"

    def run(self, ctx: PipelineContext, video_path: str) -> StepResult:
        import librosa
        import soundfile as sf

        output_path = ctx.store.artifacts_dir(ctx.job.job_id) / "extracted_audio.wav"

        try:
            cmd = [
                "ffmpeg",
                "-i",
                video_path,
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-y",
                str(output_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise PipelineError(f"FFmpeg failed: {result.stderr}")
        except FileNotFoundError:
            y, sr = librosa.load(video_path, sr=16000, mono=True)
            sf.write(str(output_path), y, sr)

        artifact = Artifact(name="extracted_audio", path=str(output_path))
        return StepResult(outputs={"audio_path": str(output_path)}, artifacts=[artifact])


class MusicSeparationStep(PipelineStep):
    """Separate music from speech using Demucs."""

    name = "music_separation"

    def __init__(self, model_name: str = "htdemucs", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            demucs = require_dependency("demucs", "pip install demucs")
            from demucs.pretrained import get_model
            self._model = get_model(self.model_name)
            self._model.to(self.device)
        return self._model

    def run(self, ctx: PipelineContext, audio_path: str) -> StepResult:
        import numpy as np
        import torch

        model = self._load_model()
        import librosa
        import soundfile as sf

        y, sr = librosa.load(audio_path, sr=44100, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])

        wav = torch.from_numpy(y).unsqueeze(0).to(self.device)

        with torch.no_grad():
            sources = model(wav)

        sources_np = sources.squeeze(0).cpu().numpy()

        vocals_idx = 3
        other_idx = 0

        vocals = sources_np[vocals_idx]
        accompaniment = sources_np[other_idx]

        vocals_path = ctx.store.artifacts_dir(ctx.job.job_id) / "vocals.wav"
        music_path = ctx.store.artifacts_dir(ctx.job.job_id) / "music.wav"

        vocals_mono = librosa.to_mono(vocals) if vocals.ndim > 1 else vocals
        music_mono = librosa.to_mono(accompaniment) if accompaniment.ndim > 1 else accompaniment

        sf.write(str(vocals_path), vocals_mono, sr)
        sf.write(str(music_path), music_mono, sr)

        vocal_artifact = Artifact(name="vocals", path=str(vocals_path))
        music_artifact = Artifact(name="music", path=str(music_path))

        return StepResult(
            outputs={"vocals_path": str(vocals_path), "music_path": str(music_path)},
            artifacts=[vocal_artifact, music_artifact],
        )


class SpeakerDiarizationStep(PipelineStep):
    """Diarize speakers using pyannote.audio."""

    name = "speaker_diarization"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is None:
            try:
                from pyannote.audio import Pipeline
                import torch

                self._pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization")
                self._pipeline.to(torch.device(self.device))
            except Exception as e:
                logger.warning(f"Could not load pyannote pipeline: {e}. Using fallback single speaker.")
                self._pipeline = None
        return self._pipeline

    def run(self, ctx: PipelineContext, audio_path: str) -> StepResult:
        pipeline = self._load_pipeline()

        if pipeline is None:
            import librosa
            y, sr = librosa.load(audio_path, sr=16000)
            duration = len(y) / sr
            segments = [{"speaker": "SPEAKER_00", "start": 0.0, "end": duration}]
        else:
            diarization = pipeline(audio_path)
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({"speaker": speaker, "start": turn.start, "end": turn.end})

        return StepResult(outputs={"segments": segments})


class BatchVideoPipeline:
    """Complete batch video processing pipeline with dubbing."""

    def __init__(
        self,
        source_lang: str = "eng_Latn",
        target_lang: str = "hin_Deva",
        device: str = "cpu",
        checkpoint_dir: str = "/tmp/batch_checkpoints",
        queue_dir: str = "/tmp/batch_queue",
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.device = device
        self.store = JobCheckpointStore(checkpoint_dir)
        self.queue = FileQueue(queue_dir)

        self.download_step = VideoDownloadStep()
        self.audio_extract_step = AudioExtractionStep()
        self.music_sep_step = MusicSeparationStep(device=device)
        self.diarization_step = SpeakerDiarizationStep(device=device)
        self.asr_step = WhisperASRStep(device=device)
        self.nmt_step = NLLBTranslationStep(device=device)
        self.speaker_step = SpeakerExtractionStep(device=device)
        self.tts_step = GlowTTSHiFiGANStep(device=device)

    def process_video(self, url: str) -> JobState:
        """Process a single video end-to-end."""
        state = self.store.create_job(
            inputs={
                "url": url,
                "source_lang": self.source_lang,
                "target_lang": self.target_lang,
                "mode": "batch",
            }
        )

        ctx = PipelineContext(job=state, store=self.store, logger=logger.info)

        with job_runner(self.store, state, logger.info):
            if not state.is_step_done("download"):
                result = self.download_step.run(ctx, url=url)
                state.mark_step_done("download", result)
                self.store.save_state(state)

            video_path = state.get_step_outputs("download")["video_path"]

            if not state.is_step_done("audio_extraction"):
                result = self.audio_extract_step.run(ctx, video_path=video_path)
                state.mark_step_done("audio_extraction", result)
                self.store.save_state(state)

            audio_path = state.get_step_outputs("audio_extraction")["audio_path"]

            if not state.is_step_done("music_separation"):
                result = self.music_sep_step.run(ctx, audio_path=audio_path)
                state.mark_step_done("music_separation", result)
                self.store.save_state(state)

            vocals_path = state.get_step_outputs("music_separation")["vocals_path"]
            music_path = state.get_step_outputs("music_separation")["music_path"]

            if not state.is_step_done("diarization"):
                result = self.diarization_step.run(ctx, audio_path=vocals_path)
                state.mark_step_done("diarization", result)
                self.store.save_state(state)

            diarization_segments = state.get_step_outputs("diarization")["segments"]

            if not state.is_step_done("asr"):
                import librosa
                y, sr = librosa.load(vocals_path, sr=16000)
                result = self.asr_step.run(ctx, audio=y, sample_rate=sr)
                state.mark_step_done("asr", result)
                self.store.save_state(state)

            transcription = state.get_step_outputs("asr")["text"]
            asr_segments = state.get_step_outputs("asr").get("segments", [])

            speaker_segments = self._align_speakers_with_transcription(diarization_segments, asr_segments)

            speaker_embeddings: Dict[str, Any] = {}
            speaker_refs: Dict[str, str] = {}
            for seg in speaker_segments:
                speaker_id = seg.speaker_id
                if speaker_id not in speaker_embeddings and not state.is_step_done(f"speaker_{speaker_id}"):
                    import librosa

                    y_full, sr = librosa.load(vocals_path, sr=16000)
                    start_sample = int(seg.start * sr)
                    end_sample = int(seg.end * sr)
                    y_seg = y_full[start_sample:end_sample]
                    result = self.speaker_step.run(ctx, audio=y_seg, sample_rate=sr, speaker_id=speaker_id)
                    state.mark_step_done(f"speaker_{speaker_id}", result)
                    self.store.save_state(state)
                    speaker_embeddings[speaker_id] = result.outputs["speaker_embedding"]
                    speaker_refs[speaker_id] = result.outputs.get("speaker_wav_path")
                elif speaker_id in speaker_embeddings:
                    continue
                else:
                    step_out = state.get_step_outputs(f"speaker_{speaker_id}")
                    speaker_embeddings[speaker_id] = step_out["speaker_embedding"]
                    if step_out.get("speaker_wav_path"):
                        speaker_refs[speaker_id] = step_out["speaker_wav_path"]

            dubbed_segments = []
            for i, seg in enumerate(speaker_segments):
                step_name = f"nmt_{i}"
                if not state.is_step_done(step_name):
                    result = self.nmt_step.run(ctx, text=seg.text, source_lang=self.source_lang, target_lang=self.target_lang)
                    state.mark_step_done(step_name, result)
                    self.store.save_state(state)

                translated_text = state.get_step_outputs(step_name)["translated_text"]

                step_name = f"tts_{i}"
                if not state.is_step_done(step_name):
                    speaker_emb = speaker_embeddings.get(seg.speaker_id)
                    speaker_ref = speaker_refs.get(seg.speaker_id)
                    result = self.tts_step.run(ctx, text=translated_text, speaker_embedding=speaker_emb, speaker_wav_path=speaker_ref)
                    state.mark_step_done(step_name, result)
                    self.store.save_state(state)

                import numpy as np

                tts_audio = np.array(state.get_step_outputs(step_name)["audio"])
                tts_sr = state.get_step_outputs(step_name)["sample_rate"]
                dubbed_segments.append((seg.start, seg.end, tts_audio, tts_sr))

            if not state.is_step_done("remix"):
                result = self._remix_audio(ctx, dubbed_segments, music_path, audio_path)
                state.mark_step_done("remix", result)
                self.store.save_state(state)

            dubbed_audio_path = state.get_step_outputs("remix")["dubbed_audio_path"]

            if not state.is_step_done("video_creation"):
                result = self._create_dubbed_video(ctx, video_path, dubbed_audio_path)
                state.mark_step_done("video_creation", result)
                self.store.save_state(state)

        return state

    def _align_speakers_with_transcription(
        self, diarization_segments: List[Dict[str, Any]], asr_segments: List[Dict[str, Any]]
    ) -> List[SpeakerSegment]:
        """Align diarization with ASR transcription."""
        result = []
        for asr_seg in asr_segments:
            start = asr_seg["start"]
            end = asr_seg["end"]
            text = asr_seg["text"]

            speaker_id = "SPEAKER_00"
            for diar_seg in diarization_segments:
                if diar_seg["start"] <= start < diar_seg["end"]:
                    speaker_id = diar_seg["speaker"]
                    break

            result.append(SpeakerSegment(speaker_id=speaker_id, start=start, end=end, text=text))

        return result

    def _remix_audio(
        self,
        ctx: PipelineContext,
        dubbed_segments: List[Tuple[float, float, "np.ndarray", int]],
        music_path: str,
        original_audio_path: str,
    ) -> StepResult:
        """Combine dubbed speech with original music."""
        import numpy as np

        import librosa
        import soundfile as sf

        music, music_sr = librosa.load(music_path, sr=None, mono=True)

        target_sr = 22050
        duration = len(music) / music_sr

        final_audio = np.zeros(int(duration * target_sr), dtype=np.float32)

        music_resampled = librosa.resample(music, orig_sr=music_sr, target_sr=target_sr)
        final_audio[: len(music_resampled)] += music_resampled * 0.3

        for start, end, audio, sr in dubbed_segments:
            if sr != target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

            start_sample = int(start * target_sr)
            end_sample = min(start_sample + len(audio), len(final_audio))
            audio_trimmed = audio[: end_sample - start_sample]
            final_audio[start_sample:end_sample] += audio_trimmed

        dubbed_path = ctx.store.artifacts_dir(ctx.job.job_id) / "dubbed_audio.wav"
        sf.write(str(dubbed_path), final_audio, target_sr)

        music_preservation = QualityValidator.compute_music_preservation(music_path, dubbed_path)
        artifact = Artifact(name="dubbed_audio", path=str(dubbed_path))

        return StepResult(
            outputs={"dubbed_audio_path": str(dubbed_path)},
            artifacts=[artifact],
            metrics={"music_preservation": music_preservation},
        )

    def _create_dubbed_video(self, ctx: PipelineContext, video_path: str, dubbed_audio_path: str) -> StepResult:
        """Create final dubbed video."""
        output_path = ctx.store.artifacts_dir(ctx.job.job_id) / "dubbed_video.mp4"

        cmd = [
            "ffmpeg",
            "-i",
            video_path,
            "-i",
            dubbed_audio_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            "-y",
            str(output_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise PipelineError(f"FFmpeg video creation failed: {result.stderr}")

        artifact = Artifact(name="dubbed_video", path=str(output_path))
        return StepResult(outputs={"dubbed_video_path": str(output_path)}, artifacts=[artifact])

    def enqueue_video(self, url: str) -> str:
        """Add video to processing queue."""
        state = self.store.create_job(
            inputs={
                "url": url,
                "source_lang": self.source_lang,
                "target_lang": self.target_lang,
            }
        )
        self.queue.enqueue(state.job_id)
        return state.job_id

    def process_queue(self, max_jobs: Optional[int] = None) -> List[JobState]:
        """Process videos from the queue."""
        results = []
        processed = 0

        while max_jobs is None or processed < max_jobs:
            job_id = self.queue.take_next()
            if job_id is None:
                break

            try:
                state = self.store.load_state(job_id)
                url = state.inputs["url"]
                logger.info(f"Processing job {job_id}: {url}")
                state = self.process_video(url)
                self.queue.mark_done(job_id)
                results.append(state)
            except Exception as e:
                logger.error(f"Job {job_id} failed: {e}")
                self.queue.mark_failed(job_id)
            finally:
                processed += 1

        return results


def create_batch_pipeline(
    source_lang: str = "eng_Latn",
    target_lang: str = "hin_Deva",
    device: str = "cpu",
    checkpoint_dir: str = "/tmp/batch_checkpoints",
    queue_dir: str = "/tmp/batch_queue",
) -> BatchVideoPipeline:
    """Factory function to create a batch pipeline."""
    return BatchVideoPipeline(
        source_lang=source_lang,
        target_lang=target_lang,
        device=device,
        checkpoint_dir=checkpoint_dir,
        queue_dir=queue_dir,
    )
