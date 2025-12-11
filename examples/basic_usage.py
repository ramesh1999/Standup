"""Basic usage example for voice cloning system."""

import logging
from pathlib import Path
from voice_cloning.speaker_manager import SpeakerManager
from voice_cloning.multi_speaker_detector import MultiSpeakerDetector
from voice_cloning.db import init_db

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def example_single_speaker_enrollment():
    """Example: Single speaker enrollment and verification."""
    logger.info("=== Single Speaker Enrollment Example ===")
    
    # Initialize database
    init_db()
    
    # Create manager
    manager = SpeakerManager()
    
    try:
        # Create speaker
        speaker = manager.create_speaker(
            name="Jane Smith",
            language="en",
            gender="F",
            age=28
        )
        logger.info(f"Created speaker: {speaker.name} (ID: {speaker.id})")
        
        # In real usage, would enroll with actual audio files:
        # enrollment = manager.enroll_speaker(speaker.id, "path/to/audio.wav")
        
        logger.info("Speaker enrollment complete!")
        
    finally:
        manager.close()


def example_multiple_speakers():
    """Example: Create and manage multiple speakers."""
    logger.info("=== Multiple Speakers Example ===")
    
    # Initialize database
    init_db()
    
    # Create manager
    manager = SpeakerManager()
    
    try:
        # Create multiple speakers
        speakers_data = [
            {"name": "Speaker One", "gender": "M", "age": 35},
            {"name": "Speaker Two", "gender": "F", "age": 28},
            {"name": "Speaker Three", "gender": "M", "age": 42},
            {"name": "Speaker Four", "gender": "F", "age": 31},
            {"name": "Speaker Five", "gender": "M", "age": 26},
        ]
        
        speakers = []
        for data in speakers_data:
            speaker = manager.create_speaker(
                name=data["name"],
                gender=data["gender"],
                age=data["age"]
            )
            speakers.append(speaker)
            logger.info(f"Created: {speaker.name}")
        
        # Retrieve all speakers
        all_speakers = manager.get_all_speakers()
        logger.info(f"Total speakers in database: {len(all_speakers)}")
        
    finally:
        manager.close()


def example_voice_analysis():
    """Example: Analyze voice characteristics."""
    logger.info("=== Voice Analysis Example ===")
    
    from voice_cloning.voice_analyzer import VoiceAnalyzer
    
    analyzer = VoiceAnalyzer()
    
    # Would analyze with real audio file:
    # characteristics = analyzer.analyze_all_characteristics("path/to/audio.wav")
    # 
    # logger.info("Voice Characteristics:")
    # for key, value in characteristics.items():
    #     logger.info(f"  {key}: {value}")


def example_multi_speaker_detection():
    """Example: Detect multiple speakers in audio."""
    logger.info("=== Multi-Speaker Detection Example ===")
    
    detector = MultiSpeakerDetector()
    
    # Would detect speakers in real audio:
    # speaker_segments, embeddings = detector.detect_multiple_speakers(
    #     "path/to/multi_speaker_audio.wav"
    # )
    # 
    # logger.info(f"Detected {len(speaker_segments)} unique speakers")
    # 
    # for speaker_id, segments in speaker_segments.items():
    #     logger.info(f"  Speaker {speaker_id}: {len(segments)} segments")


def example_speaker_verification():
    """Example: Verify speakers."""
    logger.info("=== Speaker Verification Example ===")
    
    # Initialize database
    init_db()
    
    # Create manager
    manager = SpeakerManager()
    
    try:
        # Create speakers
        speaker1 = manager.create_speaker("Verification Speaker 1")
        speaker2 = manager.create_speaker("Verification Speaker 2")
        
        logger.info(f"Created speakers: {speaker1.name}, {speaker2.name}")
        
        # In real usage with enrolled speakers:
        # is_same, similarity = manager.verify_speaker_pair(
        #     speaker1.id,
        #     speaker2.id
        # )
        # logger.info(f"Same speaker: {is_same}, Similarity: {similarity:.4f}")
        
    finally:
        manager.close()


def main():
    """Run all examples."""
    logger.info("Starting voice cloning system examples...\n")
    
    example_single_speaker_enrollment()
    logger.info()
    
    example_multiple_speakers()
    logger.info()
    
    example_voice_analysis()
    logger.info()
    
    example_multi_speaker_detection()
    logger.info()
    
    example_speaker_verification()
    logger.info()
    
    logger.info("Examples completed!")


if __name__ == "__main__":
    main()
