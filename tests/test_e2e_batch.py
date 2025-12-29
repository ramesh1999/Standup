import os
import unittest


class TestBatchPipelineImports(unittest.TestCase):
    def test_imports(self):
        import src.pipelines.batch_orchestrator as bo

        self.assertTrue(hasattr(bo, "create_batch_pipeline"))
        self.assertTrue(hasattr(bo, "VideoDownloadStep"))
        self.assertTrue(hasattr(bo, "MusicSeparationStep"))


class TestBatchPipelineE2E(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("E2E_REAL_MODELS") == "1",
        "Set E2E_REAL_MODELS=1 to run real-model E2E tests (downloads models and video).",
    )
    def test_batch_pipeline_e2e(self):
        from src.pipelines.batch_orchestrator import create_batch_pipeline

        pipeline = create_batch_pipeline(
            source_lang="eng_Latn",
            target_lang="hin_Deva",
            device="cpu",
            checkpoint_dir="/tmp/test_batch_checkpoints",
            queue_dir="/tmp/test_batch_queue",
        )

        test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        state = pipeline.process_video(test_url)
        self.assertIn(state.status, {"done", "failed"})

    @unittest.skipUnless(
        os.environ.get("E2E_REAL_MODELS") == "1",
        "Set E2E_REAL_MODELS=1 to run multilingual batch E2E tests.",
    )
    def test_batch_pipeline_language_pairs(self):
        from src.pipelines.batch_orchestrator import create_batch_pipeline

        for target_lang in ("hin_Deva", "tam_Taml", "tel_Telu"):
            pipeline = create_batch_pipeline(
                source_lang="eng_Latn",
                target_lang=target_lang,
                device="cpu",
                checkpoint_dir=f"/tmp/test_batch_checkpoints_{target_lang}",
                queue_dir=f"/tmp/test_batch_queue_{target_lang}",
            )
            test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            state = pipeline.process_video(test_url)
            self.assertIn(state.status, {"done", "failed"})


class TestBatchPipelineQueue(unittest.TestCase):
    def test_batch_pipeline_queue(self):
        from src.pipelines.batch_orchestrator import create_batch_pipeline

        pipeline = create_batch_pipeline(
            source_lang="eng_Latn",
            target_lang="hin_Deva",
            device="cpu",
            checkpoint_dir="/tmp/test_batch_checkpoints_queue",
            queue_dir="/tmp/test_batch_queue_test",
        )

        job_id1 = pipeline.enqueue_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        job_id2 = pipeline.enqueue_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        self.assertNotEqual(job_id1, job_id2)

        state1 = pipeline.store.load_state(job_id1)
        self.assertEqual(state1.job_id, job_id1)
        self.assertEqual(state1.status, "pending")


class TestQualityValidator(unittest.TestCase):
    def test_quality_validator_passing(self):
        from src.pipelines.quality_validator import QualityValidator

        metrics = {
            "wer": 0.02,
            "bleu": 0.80,
            "mos": 4.5,
            "music_preservation": 99.5,
        }

        report = QualityValidator.validate_all(metrics)
        self.assertTrue(report.passed)
        self.assertTrue(report.checks["asr"])
        self.assertTrue(report.checks["nmt"])
        self.assertTrue(report.checks["tts"])
        self.assertTrue(report.checks["music"])

    def test_quality_validator_failing(self):
        from src.pipelines.quality_validator import QualityValidator

        metrics = {
            "wer": 0.05,
            "bleu": 0.70,
            "mos": 4.0,
            "music_preservation": 98.0,
        }

        report = QualityValidator.validate_all(metrics)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["asr"])
        self.assertFalse(report.checks["nmt"])
        self.assertFalse(report.checks["tts"])
        self.assertFalse(report.checks["music"])

    def test_wer_computation(self):
        from src.pipelines.quality_validator import QualityValidator

        ref = "hello world"
        hyp = "hello world"
        wer = QualityValidator.compute_wer(ref, hyp)
        self.assertEqual(wer, 0.0)

        ref = "hello world"
        hyp = "hello earth"
        wer = QualityValidator.compute_wer(ref, hyp)
        self.assertGreater(wer, 0.0)

    def test_bleu_computation(self):
        from src.pipelines.quality_validator import QualityValidator

        ref = "the cat sat on the mat"
        hyp = "the cat sat on the mat"
        bleu = QualityValidator.compute_bleu(ref, hyp)
        self.assertEqual(bleu, 1.0)

        ref = "the cat sat on the mat"
        hyp = "a dog stood on a rug"
        bleu = QualityValidator.compute_bleu(ref, hyp)
        self.assertLess(bleu, 1.0)


if __name__ == "__main__":
    unittest.main()
