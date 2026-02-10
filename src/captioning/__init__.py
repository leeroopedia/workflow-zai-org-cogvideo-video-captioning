"""Caption generation using CogVLM2."""

from src.captioning.model_loader import load_model
from src.captioning.generator import generate_caption

__all__ = ["load_model", "generate_caption"]
