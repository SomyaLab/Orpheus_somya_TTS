"""
Orpheus TTS Configuration

Dataclasses for configuration management, replacing hardcoded paths and values.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from .constants import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_TOP_K,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPETITION_PENALTY,
)


@dataclass
class ModelConfig:
    """Configuration for model loading."""
    
    model_path: str = DEFAULT_MODEL_PATH
    tokenizer_path: Optional[str] = None  # Defaults to model_path if None
    adapter_path: Optional[str] = None  # LoRA adapter path
    
    device: str = "cuda"
    dtype: str = "bfloat16"
    
    # vLLM specific
    gpu_memory_utilization: float = 0.7
    max_model_len: int = 2048
    enable_lora: bool = False
    max_lora_rank: int = 128
    
    def __post_init__(self):
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path


@dataclass
class GenerationConfig:
    """Configuration for audio generation."""
    
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    max_tokens: int = DEFAULT_MAX_TOKENS
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    
    # Voice cloning specific
    ref_duration: float = 5.0  # Max seconds of reference audio


@dataclass
class ServerConfig:
    """Configuration for the TTS server."""
    
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Batching
    max_batch_size: int = 16
    batch_timeout: float = 0.01
    
    # Model
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    
    # Model paths
    model_name: str = "canopylabs/orpheus-3b-0.1-ft"
    tokenizer_path: str = "tokenizers/orpheus_hybrid_tokenizer"
    dataset_path: str = "processed_dataset"
    output_dir: str = "models/orpheus_finetuned"
    
    # LoRA config
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Training hyperparameters
    num_epochs: int = 0  # Use max_steps instead
    max_steps: int = 300
    batch_size: int = 2
    gradient_accumulation_steps: int = 64
    learning_rate: float = 2e-4
    warmup_steps: int = 20
    
    # Logging and saving
    logging_steps: int = 5
    save_steps: int = 75
    save_total_limit: int = 8
    
    # Memory optimization
    gradient_checkpointing: bool = True
    bf16: bool = True
    load_in_4bit: bool = True
    
    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps


@dataclass
class DataConfig:
    """Configuration for data processing."""
    
    # Input paths
    train_json: str = "data/train.json"
    val_json: str = "data/val.json"
    
    # Output path
    output_path: str = "processed_dataset"
    
    # Processing
    batch_size: int = 256
    sample_rate: int = 24000
    max_duration: float = 30.0  # Max audio duration in seconds
    
    # Zero-shot cloning specific
    ref_duration_min: float = 3.0
    ref_duration_max: float = 5.0
    min_duration: float = 6.0  # Minimum total audio duration
