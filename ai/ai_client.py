"""
AI Client

Handles communication with the Ollama LLM,
with caching, error handling, and response tracking.
"""

import time
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional, Any

import ollama

# Import PromptObject from prompt builder
from ai.prompt_builder import PromptObject

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Structured response from the LLM."""
    response: str = ""
    success: bool = False
    error: Optional[str] = None
    model: str = ""
    response_time: float = 0.0
    prompt_tokens: int = 0
    response_tokens: int = 0
    total_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class AIClient:
    """
    Singleton client for interacting with the Ollama LLM.
    
    Features:
    - Thread-safe caching
    - Automatic retry/error handling
    - Response metrics tracking
    """
    
    _instance: Optional['AIClient'] = None
    _lock: threading.Lock = threading.Lock()
    
    def __new__(cls, *args: Any, **kwargs: Any) -> 'AIClient':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        model_name: str = "llama3",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        timeout: int = 30,
        max_cache_size: int = 100
    ) -> None:
        """
        Initialize the AI client.
        
        Args:
            model_name: Ollama model name
            temperature: Generation temperature (0-1)
            max_tokens: Maximum tokens in response
            timeout: Connection timeout in seconds
            max_cache_size: Maximum number of cached responses
        """
        # Prevent re-initialization of singleton
        if hasattr(self, '_initialized'):
            return
            
        self._initialized: bool = True
        self.model_name: str = model_name
        self.temperature: float = temperature
        self.max_tokens: int = max_tokens
        self.timeout: int = timeout
        self.max_cache_size: int = max_cache_size
        
        # Thread-safe OrderedDict cache (FIFO eviction)
        self._cache: OrderedDict[str, LLMResponse] = OrderedDict()
        self._cache_lock: threading.Lock = threading.Lock()
        
        # Initialize Ollama client
        self.client: ollama.Client = ollama.Client(timeout=timeout)
        
        logger.info(
            f"AIClient initialized: model={model_name}, "
            f"temperature={temperature}, max_tokens={max_tokens}, "
            f"cache_size={max_cache_size}"
        )
    
    def generate_response(self, prompt_obj: PromptObject) -> LLMResponse:
        """
        Generate an LLM response with caching, error handling, and timing.
        
        Args:
            prompt_obj: Prompt object containing the final prompt
            
        Returns:
            LLMResponse with response data and metadata
        """
        prompt_text = prompt_obj.final_prompt
        
        # Check cache first
        with self._cache_lock:
            if prompt_text in self._cache:
                cached_response = self._cache[prompt_text]
                logger.info(f"Cache hit for prompt: {prompt_text[:50]}...")
                # Mark as cached in metadata
                cached_response.metadata["cached"] = True
                return cached_response
        
        start_time = time.perf_counter()
        response_data = LLMResponse(
            model=self.model_name,
            metadata={
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "cached": False
            }
        )
        
        try:
            # Send request to Ollama
            stream = self.client.generate(
                model=self.model_name,
                prompt=prompt_text,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )
            
            response_text = stream.get("response", "")
            
            # Detect empty response
            if not response_text or response_text.strip() == "":
                response_data.success = False
                response_data.error = "Empty response from model"
                logger.warning("Received empty response from model")
            else:
                response_data.response = response_text
                response_data.success = True
            
            # Map token counts from Ollama response
            response_data.prompt_tokens = stream.get("prompt_eval_count", 0)
            response_data.response_tokens = stream.get("eval_count", 0)
            response_data.total_tokens = (
                response_data.prompt_tokens + response_data.response_tokens
            )
            
        except ollama.ResponseError as e:
            logger.error(f"Ollama response error: {e}")
            response_data.success = False
            response_data.error = f"Model error: {str(e)}"
            
        except (ConnectionError, TimeoutError) as e:
            logger.error(f"Connection/timeout error: {e}")
            response_data.success = False
            response_data.error = f"Connection failed: {str(e)}"
            
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            response_data.success = False
            response_data.error = f"Unexpected error: {str(e)}"
        
        # Finalize timing
        end_time = time.perf_counter()
        response_data.response_time = round(end_time - start_time, 4)
        
        # Log results
        logger.info(
            f"Model: {self.model_name} | Success: {response_data.success} | "
            f"Time: {response_data.response_time}s | "
            f"Tokens: {response_data.total_tokens}"
        )
        
        # Cache successful responses
        if response_data.success:
            with self._cache_lock:
                # Implement cache size limit (FIFO eviction)
                if len(self._cache) >= self.max_cache_size:
                    # Remove oldest entry (first in OrderedDict)
                    self._cache.popitem(last=False)
                    logger.debug("Cache eviction: removed oldest entry")
                
                self._cache[prompt_text] = response_data
        
        return response_data
    
    def clear_cache(self) -> None:
        """Clear all cached responses."""
        with self._cache_lock:
            self._cache.clear()
            logger.info("Cache cleared")
    
    def cache_size(self) -> int:
        """Get current cache size."""
        with self._cache_lock:
            return len(self._cache)
    
    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (useful for testing)."""
        with cls._lock:
            cls._instance = None