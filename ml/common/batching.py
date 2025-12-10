"""
Batching utilities for efficient inference
"""

from typing import List, Any, Callable, Optional
import logging

logger = logging.getLogger(__name__)


class BatchProcessor:
    """Batch processing utilities for efficient model inference"""
    
    def __init__(self, batch_size: int = 8, max_wait_time: float = 1.0):
        """
        Initialize batch processor
        
        Args:
            batch_size: Maximum batch size
            max_wait_time: Maximum time to wait for batch to fill (seconds)
        """
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self._queue = []
    
    def add_to_batch(self, item: Any) -> None:
        """Add an item to the batch queue"""
        self._queue.append(item)
    
    def get_batch(self, min_size: int = 1) -> List[Any]:
        """Get a batch of items from the queue"""
        if len(self._queue) < min_size:
            return []
        
        batch = self._queue[:self.batch_size]
        self._queue = self._queue[self.batch_size:]
        return batch
    
    def process_batch(
        self,
        items: List[Any],
        processor: Callable[[List[Any]], List[Any]],
    ) -> List[Any]:
        """Process a batch of items"""
        if not items:
            return []
        
        try:
            return processor(items)
        except Exception as e:
            logger.error(f"Batch processing error: {e}")
            return [None] * len(items)
    
    def process_items(
        self,
        items: List[Any],
        processor: Callable[[List[Any]], List[Any]],
        batch_size: Optional[int] = None,
    ) -> List[Any]:
        """Process items in batches"""
        batch_size = batch_size or self.batch_size
        results = []
        
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            batch_results = self.process_batch(batch, processor)
            results.extend(batch_results)
        
        return results
    
    def clear_queue(self) -> List[Any]:
        """Clear the queue and return remaining items"""
        remaining = self._queue.copy()
        self._queue.clear()
        return remaining
    
    @property
    def queue_size(self) -> int:
        """Get current queue size"""
        return len(self._queue)


def pad_batch(batch: List[Any], pad_value: Any = 0) -> List[Any]:
    """Pad batch items to same length"""
    if not batch:
        return batch
    
    max_len = max(len(item) if hasattr(item, '__len__') else 1 for item in batch)
    
    padded = []
    for item in batch:
        if hasattr(item, '__len__'):
            if len(item) < max_len:
                padding = [pad_value] * (max_len - len(item))
                if isinstance(item, list):
                    padded.append(item + padding)
                else:
                    import numpy as np
                    padded.append(np.concatenate([item, padding]))
            else:
                padded.append(item)
        else:
            padded.append(item)
    
    return padded


def collate_batch(batch: List[dict]) -> dict:
    """Collate a batch of dictionaries into a single dictionary of batches"""
    if not batch:
        return {}
    
    keys = batch[0].keys()
    return {key: [item[key] for item in batch] for key in keys}
