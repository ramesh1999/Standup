"""
BLEU evaluation hooks for NMT models
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class BLEUEvaluator:
    """BLEU score evaluator for translation quality"""
    
    def __init__(self, max_order: int = 4, smooth: bool = True):
        """
        Initialize BLEU evaluator
        
        Args:
            max_order: Maximum n-gram order
            smooth: Whether to use smoothing
        """
        self.max_order = max_order
        self.smooth = smooth
    
    def compute_bleu(
        self,
        predictions: List[str],
        references: List[List[str]],
        **kwargs
    ) -> Dict[str, float]:
        """
        Compute BLEU score
        
        Args:
            predictions: List of predicted translations
            references: List of reference translations (each can have multiple references)
            **kwargs: Additional arguments
        
        Returns:
            Dictionary with BLEU scores
        """
        try:
            from sacrebleu import corpus_bleu
            
            if not isinstance(references[0], list):
                references = [[ref] for ref in references]
            
            refs_transposed = list(zip(*references))
            
            bleu = corpus_bleu(predictions, refs_transposed)
            
            return {
                "bleu": bleu.score,
                "precisions": bleu.precisions,
                "bp": bleu.bp,
                "sys_len": bleu.sys_len,
                "ref_len": bleu.ref_len,
            }
            
        except ImportError:
            logger.warning("sacrebleu not available, using fallback BLEU implementation")
            return self._compute_bleu_fallback(predictions, references)
        except Exception as e:
            logger.error(f"BLEU computation error: {e}")
            return {"bleu": 0.0, "error": str(e)}
    
    def _compute_bleu_fallback(
        self,
        predictions: List[str],
        references: List[List[str]]
    ) -> Dict[str, float]:
        """Fallback BLEU computation without sacrebleu"""
        import math
        from collections import Counter
        
        def get_ngrams(tokens: List[str], n: int) -> Counter:
            return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
        
        def modified_precision(pred_tokens, ref_tokens_list, n):
            pred_ngrams = get_ngrams(pred_tokens, n)
            max_ref_counts = Counter()
            
            for ref_tokens in ref_tokens_list:
                ref_ngrams = get_ngrams(ref_tokens, n)
                for ngram in pred_ngrams:
                    max_ref_counts[ngram] = max(max_ref_counts[ngram], ref_ngrams[ngram])
            
            clipped_counts = {
                ngram: min(count, max_ref_counts[ngram])
                for ngram, count in pred_ngrams.items()
            }
            
            return sum(clipped_counts.values()), sum(pred_ngrams.values())
        
        precisions = []
        total_pred_len = 0
        total_ref_len = 0
        
        for pred, refs in zip(predictions, references):
            pred_tokens = pred.split()
            refs_tokens = [ref.split() for ref in refs]
            
            total_pred_len += len(pred_tokens)
            total_ref_len += min(len(ref_tokens) for ref_tokens in refs_tokens)
            
            for n in range(1, self.max_order + 1):
                clipped, total = modified_precision(pred_tokens, refs_tokens, n)
                if total > 0:
                    if len(precisions) < n:
                        precisions.append([clipped, total])
                    else:
                        precisions[n-1][0] += clipped
                        precisions[n-1][1] += total
        
        precision_scores = []
        for clipped, total in precisions:
            if total > 0:
                if self.smooth and clipped == 0:
                    precision_scores.append(1.0 / (2 * total))
                else:
                    precision_scores.append(clipped / total)
            else:
                precision_scores.append(0.0)
        
        if total_pred_len < total_ref_len:
            bp = math.exp(1 - total_ref_len / total_pred_len) if total_pred_len > 0 else 0
        else:
            bp = 1.0
        
        if len(precision_scores) > 0 and all(p > 0 for p in precision_scores):
            geo_mean = math.exp(sum(math.log(p) for p in precision_scores) / len(precision_scores))
            bleu_score = bp * geo_mean * 100
        else:
            bleu_score = 0.0
        
        return {
            "bleu": bleu_score,
            "precisions": precision_scores,
            "bp": bp,
            "sys_len": total_pred_len,
            "ref_len": total_ref_len,
        }
    
    def evaluate_model(
        self,
        model,
        test_pairs: List[Dict[str, Any]],
        source_lang: str,
        target_lang: str
    ) -> Dict[str, Any]:
        """
        Evaluate model on test set
        
        Args:
            model: NMT model instance
            test_pairs: List of dicts with 'source' and 'target' keys
            source_lang: Source language code
            target_lang: Target language code
        
        Returns:
            Evaluation results with BLEU scores
        """
        predictions = []
        references = []
        
        for pair in test_pairs:
            source_text = pair["source"]
            reference_text = pair["target"]
            
            result = model.translate(source_text, source_lang, target_lang)
            predictions.append(result.translated_text)
            
            if isinstance(reference_text, list):
                references.append(reference_text)
            else:
                references.append([reference_text])
        
        bleu_scores = self.compute_bleu(predictions, references)
        
        return {
            "bleu_scores": bleu_scores,
            "num_samples": len(test_pairs),
            "source_lang": source_lang,
            "target_lang": target_lang,
        }


def create_evaluation_hook(evaluator: BLEUEvaluator):
    """
    Create an evaluation hook for use during training/inference
    
    Args:
        evaluator: BLEUEvaluator instance
    
    Returns:
        Evaluation hook function
    """
    def evaluation_hook(
        predictions: List[str],
        references: List[str],
        **kwargs
    ) -> Dict[str, float]:
        """Evaluation hook that computes BLEU scores"""
        refs = [[ref] for ref in references] if references else None
        if refs:
            return evaluator.compute_bleu(predictions, refs, **kwargs)
        return {"bleu": 0.0}
    
    return evaluation_hook
