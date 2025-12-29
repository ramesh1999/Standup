from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class QualityReport:
    passed: bool
    metrics: Dict[str, float]
    checks: Dict[str, bool]
    message: str


class QualityValidator:
    """Validates quality metrics for ASR, NMT, TTS, and music preservation.

    Notes:
      * WER/BLEU can be computed whenever a reference is available.
      * MOS and music preservation can be estimated heuristically if no specialized model is present.
    """

    @staticmethod
    def compute_wer(reference: str, hypothesis: str) -> float:
        ref_words = reference.strip().lower().split()
        hyp_words = hypothesis.strip().lower().split()

        if not ref_words:
            return 0.0 if not hyp_words else 1.0

        n = len(ref_words)
        m = len(hyp_words)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,  # deletion
                    dp[i][j - 1] + 1,  # insertion
                    dp[i - 1][j - 1] + cost,  # substitution
                )

        return dp[n][m] / n

    @staticmethod
    def compute_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
        """Compute a simple sentence-level BLEU score in [0, 1]."""

        ref_words = reference.strip().lower().split()
        hyp_words = hypothesis.strip().lower().split()

        if not ref_words or not hyp_words:
            return 0.0

        bp = 1.0 if len(hyp_words) >= len(ref_words) else math.exp(1.0 - (len(ref_words) / len(hyp_words)))

        precisions: List[float] = []
        for n in range(1, max_n + 1):
            ref_ngrams = _ngrams(ref_words, n)
            hyp_ngrams = _ngrams(hyp_words, n)
            if not hyp_ngrams:
                precisions.append(0.0)
                continue

            ref_counts = _counter(ref_ngrams)
            hyp_counts = _counter(hyp_ngrams)
            matches = 0
            for gram, c in hyp_counts.items():
                matches += min(c, ref_counts.get(gram, 0))

            precisions.append(matches / len(hyp_ngrams))

        if any(p <= 0 for p in precisions):
            return 0.0

        geo_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        return bp * geo_mean

    @staticmethod
    def compute_mos_estimate(audio_path: str | Path) -> float:
        """Heuristic MOS estimate (0-5).

        If librosa is available we use a simple spectral-flatness-based heuristic.
        If not, we return a neutral-but-acceptable estimate.
        """

        try:
            import numpy as np
            import librosa
        except Exception:  # noqa: BLE001
            return 4.0

        y, _ = librosa.load(str(audio_path), sr=None, mono=True)
        if y is None or len(y) == 0:
            return 0.0

        signal_power = float(np.mean(y**2))
        if signal_power < 1e-12:
            return 0.0

        spec_flat = librosa.feature.spectral_flatness(y=y)
        flatness = float(np.mean(spec_flat))

        snr_like = 10 * math.log10(signal_power + 1e-12)
        mos = 3.0 + max(-2.0, min(2.0, (snr_like + 20) / 20))
        mos -= flatness * 1.5
        return max(0.0, min(5.0, mos))

    @staticmethod
    def compute_music_preservation(original_audio_path: str | Path, remixed_audio_path: str | Path) -> float:
        """Heuristic music preservation percentage (0-100)."""

        try:
            import numpy as np
            import librosa
        except Exception:  # noqa: BLE001
            return 95.0

        y_orig, sr = librosa.load(str(original_audio_path), sr=None, mono=True)
        y_remix, _ = librosa.load(str(remixed_audio_path), sr=sr, mono=True)

        if y_orig is None or y_remix is None:
            return 0.0

        n = min(len(y_orig), len(y_remix))
        if n == 0:
            return 0.0

        y_orig = y_orig[:n]
        y_remix = y_remix[:n]

        corr = float(np.corrcoef(y_orig, y_remix)[0, 1])
        return max(0.0, min(100.0, corr * 100.0))

    @staticmethod
    def validate_asr(wer: float, threshold: float = 0.03) -> Tuple[bool, str]:
        passed = wer < threshold
        msg = f"ASR WER={wer * 100:.2f}% (threshold={threshold * 100:.0f}%)"
        return passed, msg

    @staticmethod
    def validate_nmt(bleu: float, threshold: float = 0.75) -> Tuple[bool, str]:
        passed = bleu > threshold
        msg = f"NMT BLEU={bleu:.3f} (threshold={threshold:.2f})"
        return passed, msg

    @staticmethod
    def validate_tts(mos: float, threshold: float = 4.2) -> Tuple[bool, str]:
        passed = mos > threshold
        msg = f"TTS MOS={mos:.2f} (threshold={threshold:.1f})"
        return passed, msg

    @staticmethod
    def validate_music(preservation_pct: float, threshold: float = 99.0) -> Tuple[bool, str]:
        passed = preservation_pct > threshold
        msg = f"Music preservation={preservation_pct:.1f}% (threshold={threshold:.0f}%)"
        return passed, msg

    @classmethod
    def validate_all(cls, metrics: Dict[str, float]) -> QualityReport:
        checks: Dict[str, bool] = {}
        messages: List[str] = []

        if "wer" in metrics:
            passed, msg = cls.validate_asr(metrics["wer"])
            checks["asr"] = passed
            messages.append(msg)

        if "bleu" in metrics:
            passed, msg = cls.validate_nmt(metrics["bleu"])
            checks["nmt"] = passed
            messages.append(msg)

        if "mos" in metrics:
            passed, msg = cls.validate_tts(metrics["mos"])
            checks["tts"] = passed
            messages.append(msg)

        if "music_preservation" in metrics:
            passed, msg = cls.validate_music(metrics["music_preservation"])
            checks["music"] = passed
            messages.append(msg)

        overall = all(checks.values()) if checks else False
        return QualityReport(passed=overall, metrics=metrics, checks=checks, message="; ".join(messages))


def _ngrams(words: List[str], n: int) -> List[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def _counter(items: List[tuple[str, ...]]) -> Dict[tuple[str, ...], int]:
    d: Dict[tuple[str, ...], int] = {}
    for item in items:
        d[item] = d.get(item, 0) + 1
    return d
