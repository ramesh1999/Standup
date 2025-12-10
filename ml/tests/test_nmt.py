"""
Tests for NMT module
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from ml.nmt import NMTOrchestrator, NLLBNMT, MarianNMT, BLEUEvaluator
from ml.nmt.base import TranslationResult
from ml.nmt.language_pairs import INDIAN_LANGUAGE_PAIRS, get_language_pair_priority
from ml.common import RedisModelCache, ModelRegistry


class TestNMTBase:
    """Test NMT base functionality"""
    
    def test_translation_result_creation(self):
        """Test translation result dataclass"""
        result = TranslationResult(
            source_text="Hello",
            translated_text="नमस्ते",
            source_lang="en",
            target_lang="hi",
            score=0.95
        )
        assert result.source_text == "Hello"
        assert result.translated_text == "नमस्ते"
        assert result.source_lang == "en"
        assert result.target_lang == "hi"


class TestLanguagePairs:
    """Test language pair definitions"""
    
    def test_indian_language_pairs(self):
        """Test Indian language pairs are defined"""
        assert "en-hi" in INDIAN_LANGUAGE_PAIRS
        assert "hi-en" in INDIAN_LANGUAGE_PAIRS
        assert "en-ta" in INDIAN_LANGUAGE_PAIRS
        assert "en-bn" in INDIAN_LANGUAGE_PAIRS
    
    def test_language_pair_priority(self):
        """Test language pair priority"""
        priority_hi = get_language_pair_priority("en", "hi")
        priority_unknown = get_language_pair_priority("en", "xx")
        
        assert priority_hi == 1
        assert priority_unknown == 99


class TestNLLBNMT:
    """Test NLLB NMT model"""
    
    @patch('ml.nmt.nllb_model.AutoTokenizer')
    @patch('ml.nmt.nllb_model.AutoModelForSeq2SeqLM')
    def test_nllb_initialization(self, mock_model, mock_tokenizer):
        """Test NLLB model initialization"""
        nllb = NLLBNMT(cache=None)
        assert nllb.model_name == "facebook/nllb-200-distilled-600M"
        assert nllb.device == "cpu"
        assert nllb.max_length == 512
    
    @patch('ml.nmt.nllb_model.AutoTokenizer')
    @patch('ml.nmt.nllb_model.AutoModelForSeq2SeqLM')
    def test_nllb_translate(self, mock_model_class, mock_tokenizer_class):
        """Test NLLB translation"""
        mock_tokenizer = MagicMock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        mock_model = MagicMock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        mock_tokenizer.return_value = MagicMock(to=Mock(return_value=MagicMock()))
        mock_tokenizer.convert_tokens_to_ids.return_value = 123
        mock_model.generate.return_value = [[1, 2, 3]]
        mock_tokenizer.batch_decode.return_value = ["नमस्ते"]
        
        nllb = NLLBNMT(cache=None)
        nllb.load_model()
        
        result = nllb.translate("Hello", "en", "hi")
        
        assert isinstance(result, TranslationResult)
        assert result.translated_text == "नमस्ते"
        assert result.source_lang == "en"
        assert result.target_lang == "hi"


class TestMarianNMT:
    """Test Marian NMT model"""
    
    @patch('ml.nmt.marian_model.MarianTokenizer')
    @patch('ml.nmt.marian_model.MarianMTModel')
    def test_marian_initialization(self, mock_model, mock_tokenizer):
        """Test Marian model initialization"""
        marian = MarianNMT(cache=None)
        assert "Helsinki-NLP" in marian.model_name
        assert marian.device == "cpu"


class TestBLEUEvaluator:
    """Test BLEU evaluation"""
    
    def test_bleu_evaluator_initialization(self):
        """Test BLEU evaluator initialization"""
        evaluator = BLEUEvaluator(max_order=4, smooth=True)
        assert evaluator.max_order == 4
        assert evaluator.smooth is True
    
    def test_bleu_fallback_computation(self):
        """Test fallback BLEU computation"""
        evaluator = BLEUEvaluator()
        
        predictions = ["hello world", "test sentence"]
        references = [["hello world"], ["test sentence"]]
        
        scores = evaluator._compute_bleu_fallback(predictions, references)
        
        assert "bleu" in scores
        assert "precisions" in scores
        assert scores["bleu"] >= 0
    
    @patch('ml.nmt.evaluation.corpus_bleu')
    def test_bleu_with_sacrebleu(self, mock_corpus_bleu):
        """Test BLEU computation with sacrebleu"""
        mock_result = MagicMock()
        mock_result.score = 75.5
        mock_result.precisions = [0.9, 0.8, 0.7, 0.6]
        mock_result.bp = 1.0
        mock_result.sys_len = 10
        mock_result.ref_len = 10
        mock_corpus_bleu.return_value = mock_result
        
        evaluator = BLEUEvaluator()
        
        predictions = ["hello world"]
        references = [["hello world"]]
        
        with patch('ml.nmt.evaluation.corpus_bleu', mock_corpus_bleu):
            scores = evaluator.compute_bleu(predictions, references)
        
        assert scores["bleu"] == 75.5


class TestNMTOrchestrator:
    """Test NMT orchestrator"""
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initialization"""
        orchestrator = NMTOrchestrator()
        assert orchestrator.default_model == "nllb-200-distilled"
        assert isinstance(orchestrator.registry, ModelRegistry)
    
    def test_list_available_models(self):
        """Test listing available NMT models"""
        orchestrator = NMTOrchestrator()
        models = orchestrator.list_available_models()
        assert "nllb-200-distilled" in models
        assert "nllb-200-1.3B" in models
    
    def test_get_supported_language_pairs(self):
        """Test getting supported language pairs"""
        orchestrator = NMTOrchestrator()
        pairs = orchestrator.get_supported_language_pairs()
        assert "en-hi" in pairs
        assert "hi-en" in pairs
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_translate_with_default_model(self, mock_nllb_class):
        """Test translation with default model"""
        mock_nllb = MagicMock()
        mock_nllb.translate.return_value = TranslationResult(
            source_text="Hello",
            translated_text="नमस्ते",
            source_lang="en",
            target_lang="hi"
        )
        mock_nllb_class.return_value = mock_nllb
        
        orchestrator = NMTOrchestrator()
        result = orchestrator.translate("Hello", "en", "hi")
        
        assert result.translated_text == "नमस्ते"
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_batch_translate(self, mock_nllb_class, sample_text_batch):
        """Test batch translation"""
        mock_nllb = MagicMock()
        mock_nllb.translate_batch.return_value = [
            TranslationResult(
                source_text=text,
                translated_text=f"Translated: {text}",
                source_lang="en",
                target_lang="hi"
            )
            for text in sample_text_batch
        ]
        mock_nllb_class.return_value = mock_nllb
        
        orchestrator = NMTOrchestrator()
        results = orchestrator.translate_batch(sample_text_batch, "en", "hi")
        
        assert len(results) == len(sample_text_batch)
        assert all(isinstance(r, TranslationResult) for r in results)


class TestNMTPipelineSequencing:
    """Test NMT pipeline sequencing"""
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_pipeline_flow(self, mock_nllb_class):
        """Test complete NMT pipeline flow"""
        mock_nllb = MagicMock()
        mock_result = TranslationResult(
            source_text="Hello world",
            translated_text="नमस्ते दुनिया",
            source_lang="en",
            target_lang="hi"
        )
        mock_nllb.translate.return_value = mock_result
        mock_nllb_class.return_value = mock_nllb
        
        cache = RedisModelCache(redis_client=None)
        orchestrator = NMTOrchestrator(cache=cache)
        
        result = orchestrator.translate("Hello world", "en", "hi")
        
        assert isinstance(result, TranslationResult)
        assert result.source_text == "Hello world"
        assert result.translated_text == "नमस्ते दुनिया"
    
    @patch('ml.nmt.orchestrator.NLLBNMT')
    def test_nmt_with_bleu_evaluation(self, mock_nllb_class):
        """Test NMT with BLEU evaluation"""
        mock_nllb = MagicMock()
        mock_nllb.translate.return_value = TranslationResult(
            source_text="Hello",
            translated_text="नमस्ते",
            source_lang="en",
            target_lang="hi"
        )
        mock_nllb_class.return_value = mock_nllb
        
        orchestrator = NMTOrchestrator()
        evaluator = BLEUEvaluator()
        
        test_pairs = [
            {"source": "Hello", "target": "नमस्ते"},
            {"source": "Thank you", "target": "धन्यवाद"}
        ]
        
        mock_nllb_instance = mock_nllb_class.return_value
        results = evaluator.evaluate_model(
            mock_nllb_instance,
            test_pairs,
            "en",
            "hi"
        )
        
        assert "bleu_scores" in results
        assert results["num_samples"] == 2
