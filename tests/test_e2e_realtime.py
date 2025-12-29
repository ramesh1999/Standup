import os
import unittest


class TestRealtimePipelineImports(unittest.TestCase):
    def test_imports(self):
        import src.pipelines.realtime_orchestrator as rt

        self.assertTrue(hasattr(rt, "create_realtime_pipeline"))
        self.assertTrue(hasattr(rt, "WhisperASRStep"))
        self.assertTrue(hasattr(rt, "NLLBTranslationStep"))
        self.assertTrue(hasattr(rt, "GlowTTSHiFiGANStep"))


class TestRealtimePipelineE2E(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("E2E_REAL_MODELS") == "1",
        "Set E2E_REAL_MODELS=1 to run real-model E2E tests (downloads large models).",
    )
    def test_realtime_pipeline_e2e(self):
        from src.pipelines.realtime_orchestrator import AudioChunk, create_realtime_pipeline

        import numpy as np

        pipeline = create_realtime_pipeline(source_lang="eng_Latn", target_lang="hin_Deva", device="cpu")

        # NOTE: Replace with real speech chunks for meaningful ASR/NMT/TTS validation.
        sample_rate = 16000
        t = np.linspace(0, 2, sample_rate * 2, endpoint=False)
        audio = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

        chunks = [AudioChunk(data=audio, sample_rate=sample_rate, timestamp=0.0, speaker_id="SPEAKER_00")]
        outputs = list(pipeline.process_audio_stream(iter(chunks)))
        self.assertIsInstance(outputs, list)

    @unittest.skipUnless(
        os.environ.get("E2E_REAL_MODELS") == "1",
        "Set E2E_REAL_MODELS=1 to run multilingual E2E tests.",
    )
    def test_realtime_pipeline_language_pairs(self):
        from src.pipelines.realtime_orchestrator import AudioChunk, create_realtime_pipeline

        import numpy as np

        for target_lang in ("hin_Deva", "tam_Taml", "tel_Telu"):
            pipeline = create_realtime_pipeline(source_lang="eng_Latn", target_lang=target_lang, device="cpu")
            sample_rate = 16000
            t = np.linspace(0, 2, sample_rate * 2, endpoint=False)
            audio = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            chunks = [AudioChunk(data=audio, sample_rate=sample_rate, timestamp=0.0, speaker_id="SPEAKER_00")]
            _ = list(pipeline.process_audio_stream(iter(chunks)))


if __name__ == "__main__":
    unittest.main()
