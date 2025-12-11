"""Test script for speaker enrollment and voice cloning."""

import sys
import logging
import argparse
from pathlib import Path
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.multi_speaker_detector import MultiSpeakerDetector
from voice_cloning.db import init_db

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_speaker_enrollment(audio_path: str, speaker_name: str, language: str = "en"):
    """
    Test speaker enrollment.
    
    Args:
        audio_path: Path to audio file
        speaker_name: Name of the speaker
        language: Primary language
    """
    try:
        # Initialize database
        init_db()
        
        # Create manager
        manager = SpeakerManager()
        
        # Create speaker
        logger.info(f"Creating speaker: {speaker_name}")
        speaker = manager.create_speaker(
            name=speaker_name,
            language=language
        )
        
        # Enroll speaker
        logger.info(f"Enrolling speaker with audio: {audio_path}")
        enrollment = manager.enroll_speaker(
            speaker.id,
            audio_path,
            analyze_characteristics=True
        )
        
        # Get embeddings
        embeddings = manager.get_speaker_embeddings(speaker.id)
        logger.info(f"Extracted {len(embeddings)} embedding(s)")
        
        # Get characteristics
        characteristics = manager.get_speaker_characteristics(speaker.id)
        logger.info(f"Extracted voice characteristics:")
        for key, value in characteristics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        logger.info(f"Speaker enrollment successful! Speaker ID: {speaker.id}")
        
        manager.close()
        return speaker.id
        
    except Exception as e:
        logger.error(f"Speaker enrollment failed: {e}", exc_info=True)
        sys.exit(1)


def test_multi_speaker_detection(audio_path: str):
    """
    Test multi-speaker detection.
    
    Args:
        audio_path: Path to multi-speaker audio file
    """
    try:
        logger.info(f"Detecting speakers in: {audio_path}")
        
        detector = MultiSpeakerDetector()
        
        speaker_segments, embeddings = detector.detect_multiple_speakers(audio_path)
        
        logger.info(f"Detected {len(speaker_segments)} unique speakers")
        
        for speaker_id, segments in speaker_segments.items():
            logger.info(f"  Speaker {speaker_id}:")
            for start, end in segments:
                logger.info(f"    - {start:.2f}s to {end:.2f}s ({end-start:.2f}s duration)")
        
        logger.info("Multi-speaker detection successful!")
        
    except Exception as e:
        logger.error(f"Multi-speaker detection failed: {e}", exc_info=True)
        sys.exit(1)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Test speaker enrollment and voice cloning"
    )
    parser.add_argument(
        "audio_path",
        type=str,
        help="Path to audio file"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="Test Speaker",
        help="Speaker name"
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Primary language"
    )
    parser.add_argument(
        "--multi-speaker",
        action="store_true",
        help="Test multi-speaker detection"
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.audio_path).exists():
        logger.error(f"Audio file not found: {args.audio_path}")
        sys.exit(1)
    
    if args.multi_speaker:
        test_multi_speaker_detection(args.audio_path)
    else:
        test_speaker_enrollment(args.audio_path, args.name, args.language)


if __name__ == "__main__":
    main()
