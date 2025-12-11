"""Tests for voice analyzer module."""

import pytest
from voice_cloning.voice_analyzer import VoiceAnalyzer


class TestVoiceAnalyzer:
    """Test voice analyzer functionality."""
    
    @pytest.fixture
    def analyzer(self):
        """Get voice analyzer instance."""
        return VoiceAnalyzer()
    
    def test_analyzer_initialization(self, analyzer):
        """Test that analyzer initializes correctly."""
        assert analyzer is not None
        assert analyzer.fmin > 0
        assert analyzer.fmax > analyzer.fmin
    
    def test_analyze_pitch(self, analyzer, test_audio_file):
        """Test pitch analysis."""
        pitch_analysis = analyzer.analyze_pitch(test_audio_file)
        
        assert isinstance(pitch_analysis, dict)
        assert "mean_pitch_hz" in pitch_analysis
        assert "min_pitch_hz" in pitch_analysis
        assert "max_pitch_hz" in pitch_analysis
        assert "std_pitch_hz" in pitch_analysis
        
        # All values should be non-negative
        for key, value in pitch_analysis.items():
            assert value >= 0
    
    def test_analyze_speaking_rate(self, analyzer, test_audio_file):
        """Test speaking rate analysis."""
        rate_analysis = analyzer.analyze_speaking_rate(test_audio_file)
        
        assert isinstance(rate_analysis, dict)
        assert "speaking_rate_onsets_per_sec" in rate_analysis
        assert "total_duration_sec" in rate_analysis
        assert "num_speech_segments" in rate_analysis
        
        assert rate_analysis["total_duration_sec"] > 0
        assert rate_analysis["num_speech_segments"] >= 0
    
    def test_analyze_spectral_characteristics(self, analyzer, test_audio_file):
        """Test spectral characteristics analysis."""
        spectral_analysis = analyzer.analyze_spectral_characteristics(test_audio_file)
        
        assert isinstance(spectral_analysis, dict)
        assert "mean_spectral_centroid_hz" in spectral_analysis
        assert "std_spectral_centroid_hz" in spectral_analysis
        assert "mean_spectral_rolloff_hz" in spectral_analysis
        assert "mean_mfcc_0" in spectral_analysis
        assert "mean_mfcc_1" in spectral_analysis
        assert "mean_mfcc_2" in spectral_analysis
        
        # MFCC values should be reasonable
        for key, value in spectral_analysis.items():
            assert isinstance(value, float)
    
    def test_analyze_energy_dynamics(self, analyzer, test_audio_file):
        """Test energy dynamics analysis."""
        energy_analysis = analyzer.analyze_energy_dynamics(test_audio_file)
        
        assert isinstance(energy_analysis, dict)
        assert "mean_energy_rms" in energy_analysis
        assert "max_energy_rms" in energy_analysis
        assert "min_energy_rms" in energy_analysis
        assert "std_energy_rms" in energy_analysis
        
        # Energy values should be non-negative
        assert energy_analysis["mean_energy_rms"] >= 0
        assert energy_analysis["max_energy_rms"] >= energy_analysis["min_energy_rms"]
    
    def test_analyze_all_characteristics(self, analyzer, test_audio_file):
        """Test complete voice characteristic analysis."""
        characteristics = analyzer.analyze_all_characteristics(test_audio_file)
        
        assert isinstance(characteristics, dict)
        assert len(characteristics) > 10  # Should have many characteristics
        
        # Check for presence of key characteristics
        assert "mean_pitch_hz" in characteristics
        assert "total_duration_sec" in characteristics
        assert "mean_spectral_centroid_hz" in characteristics
        assert "mean_energy_rms" in characteristics
        
        # All values should be numbers
        for key, value in characteristics.items():
            assert isinstance(value, (int, float))
    
    def test_consistency_across_files(self, analyzer, test_audio_files):
        """Test consistency of analysis across multiple files."""
        all_characteristics = []
        
        for audio_file in test_audio_files[:2]:
            characteristics = analyzer.analyze_all_characteristics(audio_file)
            all_characteristics.append(characteristics)
        
        # Each should have same keys
        assert set(all_characteristics[0].keys()) == set(all_characteristics[1].keys())
