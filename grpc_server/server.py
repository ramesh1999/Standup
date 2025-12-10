"""gRPC Server implementation for streaming audio services."""

import asyncio
import logging
from typing import AsyncGenerator, Dict, Any

import grpc
from grpc import aio
from grpc_server.generated import streaming_service_pb2, streaming_service_pb2_grpc

from orchestrators.asr_orchestrator import ASROrchestrator
from orchestrators.translation_orchestrator import TranslationOrchestrator
from orchestrators.tts_orchestrator import TTSOrchestrator
from queue.job_queue import JobQueue

logger = logging.getLogger(__name__)


class StreamingASRServiceImpl(streaming_service_pb2_grpc.StreamingASRServiceServicer):
    """Implementation of the Streaming ASR service."""
    
    def __init__(self, asr_orchestrator: ASROrchestrator):
        self.asr_orchestrator = asr_orchestrator
        self.active_sessions: Dict[str, Any] = {}
    
    async def StreamASR(self, request_iterator, context) -> AsyncGenerator[streaming_service_pb2.StreamingASRResponse, None]:
        """Handle streaming ASR requests."""
        session_id = None
        
        try:
            async for request in request_iterator:
                if not session_id:
                    session_id = request.session_id
                    logger.info(f"Starting ASR stream for session: {session_id}")
                
                # Process audio chunk through orchestrator
                response = await self.asr_orchestrator.process_audio_chunk(
                    session_id=session_id,
                    audio_data=request.audio_chunk.data,
                    timestamp=request.audio_chunk.timestamp,
                    language=request.language,
                    enable_vad=request.enable_vad,
                    is_final=request.audio_chunk.is_final
                )
                
                # Yield response
                yield streaming_service_pb2.StreamingASRResponse(
                    session_id=session_id,
                    transcript=response.get('transcript', ''),
                    confidence=response.get('confidence', 0.0),
                    is_final=response.get('is_final', False),
                    language=response.get('language', request.language)
                )
                
                # If this is final, end the session
                if response.get('is_final', False):
                    logger.info(f"ASR stream completed for session: {session_id}")
                    break
                    
        except Exception as e:
            logger.error(f"Error in ASR stream for session {session_id}: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"ASR processing error: {str(e)}")
        finally:
            # Clean up session
            if session_id and session_id in self.active_sessions:
                del self.active_sessions[session_id]


class StreamingTranslationServiceImpl(streaming_service_pb2_grpc.StreamingTranslationServiceServicer):
    """Implementation of the Streaming Translation service."""
    
    def __init__(self, translation_orchestrator: TranslationOrchestrator):
        self.translation_orchestrator = translation_orchestrator
        self.active_sessions: Dict[str, Any] = {}
    
    async def StreamTranslation(self, request_iterator, context) -> AsyncGenerator[streaming_service_pb2.StreamingTranslationResponse, None]:
        """Handle streaming translation requests."""
        session_id = None
        
        try:
            async for request in request_iterator:
                if not session_id:
                    session_id = request.session_id
                    logger.info(f"Starting translation stream for session: {session_id}")
                
                # Process text through orchestrator
                response = await self.translation_orchestrator.translate_text(
                    session_id=session_id,
                    text=request.text,
                    source_language=request.source_language,
                    target_language=request.target_language,
                    is_final=request.is_final
                )
                
                # Yield response
                yield streaming_service_pb2.StreamingTranslationResponse(
                    session_id=session_id,
                    translated_text=response.get('translated_text', ''),
                    confidence=response.get('confidence', 0.0),
                    source_language=response.get('source_language', request.source_language),
                    target_language=response.get('target_language', request.target_language),
                    is_final=response.get('is_final', False)
                )
                
                # If this is final, end the session
                if response.get('is_final', False):
                    logger.info(f"Translation stream completed for session: {session_id}")
                    break
                    
        except Exception as e:
            logger.error(f"Error in translation stream for session {session_id}: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Translation processing error: {str(e)}")
        finally:
            # Clean up session
            if session_id and session_id in self.active_sessions:
                del self.active_sessions[session_id]


class StreamingTTSServiceImpl(streaming_service_pb2_grpc.StreamingTTSServiceServicer):
    """Implementation of the Streaming TTS service."""
    
    def __init__(self, tts_orchestrator: TTSOrchestrator):
        self.tts_orchestrator = tts_orchestrator
        self.active_sessions: Dict[str, Any] = {}
    
    async def StreamTTS(self, request_iterator, context) -> AsyncGenerator[streaming_service_pb2.StreamingTTSResponse, None]:
        """Handle streaming TTS requests."""
        session_id = None
        
        try:
            async for request in request_iterator:
                if not session_id:
                    session_id = request.session_id
                    logger.info(f"Starting TTS stream for session: {session_id}")
                
                # Process text through orchestrator
                response = await self.tts_orchestrator.synthesize_speech(
                    session_id=session_id,
                    text=request.text,
                    voice_id=request.voice_id,
                    language=request.language,
                    speed=request.speed,
                    pitch=request.pitch
                )
                
                # Yield response
                yield streaming_service_pb2.StreamingTTSResponse(
                    session_id=session_id,
                    audio_data=response.get('audio_data', b''),
                    voice_id=response.get('voice_id', request.voice_id),
                    language=response.get('language', request.language),
                    duration_ms=response.get('duration_ms', 0),
                    is_final=response.get('is_final', True)
                )
                
                # TTS is typically processed in one go, so break after first response
                logger.info(f"TTS stream completed for session: {session_id}")
                break
                
        except Exception as e:
            logger.error(f"Error in TTS stream for session {session_id}: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"TTS processing error: {str(e)}")
        finally:
            # Clean up session
            if session_id and session_id in self.active_sessions:
                del self.active_sessions[session_id]


class StreamingServiceServer:
    """Main gRPC server for all streaming services."""
    
    def __init__(self, port: int = 50051):
        self.port = port
        self.server = None
        self.asr_orchestrator = ASROrchestrator()
        self.translation_orchestrator = TranslationOrchestrator()
        self.tts_orchestrator = TTSOrchestrator()
    
    async def start(self):
        """Start the gRPC server."""
        server = aio.server()
        
        # Add services
        streaming_service_pb2_grpc.add_StreamingASRServiceServicer_to_server(
            StreamingASRServiceImpl(self.asr_orchestrator), server
        )
        streaming_service_pb2_grpc.add_StreamingTranslationServiceServicer_to_server(
            StreamingTranslationServiceImpl(self.translation_orchestrator), server
        )
        streaming_service_pb2_grpc.add_StreamingTTSServiceServicer_to_server(
            StreamingTTSServiceImpl(self.tts_orchestrator), server
        )
        
        # Add listening port
        listen_addr = f'[::]:{self.port}'
        server.add_insecure_port(listen_addr)
        
        await server.start()
        logger.info(f"gRPC server started on {listen_addr}")
        
        self.server = server
        
        # Wait for termination
        await server.wait_for_termination()
    
    async def stop(self):
        """Stop the gRPC server."""
        if self.server:
            await self.server.stop(grace=5)
            logger.info("gRPC server stopped")


async def main():
    """Main entry point for the gRPC server."""
    logging.basicConfig(level=logging.INFO)
    
    server = StreamingServiceServer()
    try:
        await server.start()
    except KeyboardInterrupt:
        await server.stop()


if __name__ == "__main__":
    asyncio.run(main())