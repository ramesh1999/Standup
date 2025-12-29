from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Generator, Iterator, List, Optional, TYPE_CHECKING

from .orchestration import (
    JobCheckpointStore,
    PipelineContext,
    PipelineStep,
    StepResult,
    job_runner,
    require_dependency,
)
from .quality_validator import QualityValidator

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    data: "np.ndarray"
    sample_rate: int
    timestamp: float
    speaker_id: Optional[str] = None


@dataclass
class SynthesizedSegment:
    audio: "np.ndarray"
    sample_rate: int
    start: float
    end: float
    speaker_id: Optional[str] = None


class RealtimeAudioBuffer:
    """Thread-safe circular buffer for streaming audio."""

    def __init__(self, max_duration_sec: float = 30.0, sample_rate: int = 16000):
        import numpy as np

        self.sample_rate = sample_rate
        self.max_samples = int(max_duration_sec * sample_rate)
        self._buffer = np.zeros(self.max_samples, dtype=np.float32)
        self._write_pos = 0
        self._lock = threading.Lock()

    def append(self, samples: "np.ndarray") -> None:
        import numpy as np

        with self._lock:
            n = int(len(samples))
            if n <= 0:
                return
            if n > self.max_samples:
                samples = samples[-self.max_samples :]
                n = self.max_samples

            end_pos = self._write_pos + n
            if end_pos <= self.max_samples:
                self._buffer[self._write_pos : end_pos] = samples
            else:
                first = self.max_samples - self._write_pos
                self._buffer[self._write_pos :] = samples[:first]
                self._buffer[: n - first] = samples[first:]
            self._write_pos = end_pos % self.max_samples

    def get_latest(self, duration_sec: float) -> "np.ndarray":
        import numpy as np

        with self._lock:
            n = min(int(duration_sec * self.sample_rate), self.max_samples)
            start = (self._write_pos - n) % self.max_samples
            if start + n <= self.max_samples:
                return self._buffer[start : start + n].copy()
            part1 = self._buffer[start:]
            part2 = self._buffer[: n - len(part1)]
            return np.concatenate([part1, part2])


class WhisperASRStep(PipelineStep):
    """Real ASR using OpenAI Whisper."""

    name = "whisper_asr"

    def __init__(self, model_name: str = "base", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            whisper = require_dependency("whisper", "pip install openai-whisper")
            self._model = whisper.load_model(self.model_name, device=self.device)
        return self._model

    def run(self, ctx: PipelineContext, audio: "np.ndarray", sample_rate: int = 16000) -> StepResult:
        import numpy as np

        model = self._load_model()
        audio_f32 = audio.astype(np.float32)

        if sample_rate != 16000:
            require_dependency("librosa", "pip install librosa")
            import librosa

            audio_f32 = librosa.resample(audio_f32, orig_sr=sample_rate, target_sr=16000)

        result = model.transcribe(audio_f32, language=None, task="transcribe")
        text = (result.get("text") or "").strip()

        segments: List[Dict[str, Any]] = []
        for seg in result.get("segments", []) or []:
            segments.append(
                {
                    "text": (seg.get("text") or "").strip(),
                    "start": float(seg.get("start") or 0.0),
                    "end": float(seg.get("end") or 0.0),
                }
            )

        metrics: Dict[str, float] = {}
        ref = ctx.job.inputs.get("reference_text")
        if isinstance(ref, str) and ref.strip():
            metrics["wer"] = QualityValidator.compute_wer(ref, text)

        return StepResult(outputs={"text": text, "segments": segments}, metrics=metrics)


class NLLBTranslationStep(PipelineStep):
    """Real NMT using Meta NLLB-200."""

    name = "nllb_translation"

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model: Any = None
        self._tokenizer: Any = None

    def _load_model(self) -> tuple[Any, Any]:
        if self._model is None:
            transformers = require_dependency("transformers", "pip install transformers")
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name)
            self._model = transformers.AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
        return self._model, self._tokenizer

    def run(self, ctx: PipelineContext, text: str, source_lang: str, target_lang: str) -> StepResult:
        model, tokenizer = self._load_model()

        tokenizer.src_lang = source_lang
        forced_bos_token_id = getattr(tokenizer, "lang_code_to_id", {}).get(target_lang)
        if forced_bos_token_id is None:
            raise ValueError(f"Unsupported target_lang for NLLB tokenizer: {target_lang}")

        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        outputs = model.generate(**inputs, forced_bos_token_id=forced_bos_token_id, max_length=512)
        translated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

        metrics: Dict[str, float] = {}
        ref = ctx.job.inputs.get("reference_translation")
        if isinstance(ref, str) and ref.strip():
            metrics["bleu"] = QualityValidator.compute_bleu(ref, translated_text)

        return StepResult(outputs={"translated_text": translated_text}, metrics=metrics)


class SpeakerExtractionStep(PipelineStep):
    """Extract speaker voice characteristics for cloning.

    Produces both:
      * a speaker embedding (for downstream bookkeeping)
      * a reference speaker WAV snippet (for optional voice conversion / cloning)
    """

    name = "speaker_extraction"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._encoder: Any = None

    def _load_encoder(self) -> Any:
        if self._encoder is None:
            require_dependency("resemblyzer", "pip install resemblyzer")
            from resemblyzer import VoiceEncoder

            self._encoder = VoiceEncoder(device=self.device)
        return self._encoder

    def run(
        self,
        ctx: PipelineContext,
        audio: "np.ndarray",
        sample_rate: int = 16000,
        speaker_id: str | None = None,
    ) -> StepResult:
        import numpy as np

        encoder = self._load_encoder()
        audio_f32 = audio.astype(np.float32)

        if sample_rate != 16000:
            require_dependency("librosa", "pip install librosa")
            import librosa

            audio_f32 = librosa.resample(audio_f32, orig_sr=sample_rate, target_sr=16000)

        embedding = encoder.embed_utterance(audio_f32)

        require_dependency("soundfile", "pip install soundfile")
        import soundfile as sf

        sid = speaker_id or "default"
        ref_path = ctx.store.artifacts_dir(ctx.job.job_id) / f"speaker_ref_{sid}_{int(time.time() * 1000)}.wav"
        sf.write(str(ref_path), audio_f32, 16000)
        ref_artifact = ctx.store.persist_path(ctx.job.job_id, ref_path.name, ref_path)

        return StepResult(
            outputs={"speaker_embedding": embedding.tolist(), "speaker_wav_path": ref_artifact.path},
            artifacts=[ref_artifact],
        )


class GlowTTSHiFiGANStep(PipelineStep):
    """Real TTS using Glow-TTS + HiFi-GAN via coqui-ai/TTS.

    To enable *voice cloning*, this step can optionally apply a real voice-conversion model
    (FreeVC via coqui-ai/TTS) to convert the synthesized voice into a target speaker's voice.
    """

    name = "glow_tts_hifigan"

    def __init__(self, device: str = "cpu", model_name: str = "tts_models/en/ljspeech/glow-tts"):
        self.device = device
        self.model_name = model_name
        self._tts: Any = None
        self._vc: Any = None

    def _load_tts(self) -> Any:
        if self._tts is None:
            require_dependency("TTS", "pip install TTS")
            from TTS.api import TTS as TTSApi

            self._tts = TTSApi(model_name=self.model_name, progress_bar=False).to(self.device)
        return self._tts

    def _load_vc(self) -> Any:
        if self._vc is None:
            require_dependency("TTS", "pip install TTS")
            from TTS.api import TTS as TTSApi

            self._vc = TTSApi(model_name="voice_conversion_models/multilingual/vctk/freevc24", progress_bar=False).to(
                self.device
            )
        return self._vc

    def run(
        self,
        ctx: PipelineContext,
        text: str,
        speaker_embedding: Optional[List[float]] = None,
        speaker_wav_path: str | None = None,
    ) -> StepResult:
        import numpy as np

        tts = self._load_tts()
        wav = tts.tts(text=text)
        audio = np.asarray(wav, dtype=np.float32)

        require_dependency("soundfile", "pip install soundfile")
        import soundfile as sf

        ts = int(time.time() * 1000)
        raw_path = ctx.store.artifacts_dir(ctx.job.job_id) / f"tts_raw_{ts}.wav"
        sf.write(str(raw_path), audio, 22050)

        final_path = raw_path
        if speaker_wav_path:
            try:
                vc = self._load_vc()
                vc_path = ctx.store.artifacts_dir(ctx.job.job_id) / f"tts_vc_{ts}.wav"
                vc.voice_conversion_to_file(source_wav=str(raw_path), target_wav=speaker_wav_path, file_path=str(vc_path))
                final_path = vc_path
                audio, sr = sf.read(str(final_path), dtype="float32")
                audio = np.asarray(audio, dtype=np.float32)
                sample_rate = int(sr)
            except Exception as e:  # noqa: BLE001
                logger.warning("voice conversion unavailable/failed; falling back to raw TTS: %s", e)
                sample_rate = 22050
        else:
            sample_rate = 22050

        mos = QualityValidator.compute_mos_estimate(final_path)
        artifact = ctx.store.persist_path(ctx.job.job_id, final_path.name, final_path)

        return StepResult(
            outputs={"audio": audio.tolist(), "sample_rate": sample_rate, "audio_path": artifact.path},
            artifacts=[artifact],
            metrics={"mos": mos},
        )


class RealtimePipeline:
    """End-to-end real-time pipeline.

    This pipeline is chunk-based (pseudo-streaming): each incoming chunk produces an output segment.
    """

    def __init__(
        self,
        source_lang: str = "eng_Latn",
        target_lang: str = "hin_Deva",
        device: str = "cpu",
        checkpoint_dir: str = "/tmp/realtime_checkpoints",
    ):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.device = device
        self.store = JobCheckpointStore(checkpoint_dir)

        self.asr_step = WhisperASRStep(model_name="base", device=device)
        self.nmt_step = NLLBTranslationStep(device=device)
        self.speaker_step = SpeakerExtractionStep(device=device)
        self.tts_step = GlowTTSHiFiGANStep(device=device)

        self.audio_buffer = RealtimeAudioBuffer(max_duration_sec=30.0)
        self._speaker_embeddings: Dict[str, List[float]] = {}
        self._speaker_refs: Dict[str, str] = {}

        self.input_queue: "queue.Queue[AudioChunk]" = queue.Queue()
        self.output_queue: "queue.Queue[SynthesizedSegment]" = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def process_audio_stream(self, audio_iterator: Iterator[AudioChunk]) -> Generator[SynthesizedSegment, None, None]:
        import numpy as np

        state = self.store.create_job(
            inputs={"source_lang": self.source_lang, "target_lang": self.target_lang, "mode": "realtime"}
        )
        ctx = PipelineContext(job=state, store=self.store, logger=logger.info)

        with job_runner(self.store, state, logger.info):
            for chunk in audio_iterator:
                self.audio_buffer.append(chunk.data)

                if len(chunk.data) < int(chunk.sample_rate * 0.2):
                    continue

                speaker_key = chunk.speaker_id or "default"

                if speaker_key not in self._speaker_embeddings:
                    try:
                        spk_res = self.speaker_step.run(ctx, chunk.data, chunk.sample_rate, speaker_id=speaker_key)
                        self._speaker_embeddings[speaker_key] = spk_res.outputs["speaker_embedding"]
                        self._speaker_refs[speaker_key] = spk_res.outputs["speaker_wav_path"]
                        state.mark_step_done(f"speaker_{speaker_key}", spk_res)
                        self.store.save_state(state)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("speaker extraction failed: %s", e)

                try:
                    asr_res = self.asr_step.run(ctx, chunk.data, chunk.sample_rate)
                    text = asr_res.outputs["text"]
                    if not text:
                        continue

                    nmt_res = self.nmt_step.run(ctx, text=text, source_lang=self.source_lang, target_lang=self.target_lang)
                    translated = nmt_res.outputs["translated_text"]

                    emb = self._speaker_embeddings.get(speaker_key)
                    ref_wav = self._speaker_refs.get(speaker_key)
                    tts_res = self.tts_step.run(ctx, text=translated, speaker_embedding=emb, speaker_wav_path=ref_wav)

                    out = SynthesizedSegment(
                        audio=np.asarray(tts_res.outputs["audio"], dtype=np.float32),
                        sample_rate=int(tts_res.outputs["sample_rate"]),
                        start=float(chunk.timestamp),
                        end=float(chunk.timestamp + (len(chunk.data) / chunk.sample_rate)),
                        speaker_id=chunk.speaker_id,
                    )
                    yield out
                except Exception as e:  # noqa: BLE001
                    logger.error("Error processing chunk: %s", e)
                    continue

    def start_stream(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._stream_worker, daemon=True)
        self._thread.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def add_audio_chunk(self, chunk: AudioChunk) -> None:
        self.input_queue.put(chunk)

    def get_output_segment(self, timeout: float = 1.0) -> Optional[SynthesizedSegment]:
        try:
            return self.output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _stream_worker(self) -> None:
        state = self.store.create_job(
            inputs={"source_lang": self.source_lang, "target_lang": self.target_lang, "mode": "realtime_worker"}
        )
        ctx = PipelineContext(job=state, store=self.store, logger=logger.info)

        with job_runner(self.store, state, logger.info):
            while not self._stop_event.is_set():
                try:
                    chunk = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                for out in self.process_audio_stream(iter([chunk])):
                    self.output_queue.put(out)


def create_realtime_pipeline(
    source_lang: str = "eng_Latn",
    target_lang: str = "hin_Deva",
    device: str = "cpu",
    checkpoint_dir: str = "/tmp/realtime_checkpoints",
) -> RealtimePipeline:
    return RealtimePipeline(
        source_lang=source_lang,
        target_lang=target_lang,
        device=device,
        checkpoint_dir=checkpoint_dir,
    )
