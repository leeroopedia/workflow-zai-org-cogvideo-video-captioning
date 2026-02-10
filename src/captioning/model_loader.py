"""
CogVLM2 model loading.

Handles loading the CogVLM2-LLaMA3-Caption model and tokenizer from
HuggingFace Hub with configurable precision and quantization.
"""

import logging
from typing import Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def load_model(
    model_path: str = "THUDM/cogvlm2-llama3-caption",
    quantization: int = 0,
    device: str = "auto",
) -> Tuple[AutoModelForCausalLM, AutoTokenizer, torch.dtype, torch.device]:
    """Load the CogVLM2 model and tokenizer.

    Args:
        model_path: HuggingFace model ID or local path.
        quantization: Quantization level (0=none, 4=4-bit, 8=8-bit).
        device: Device to load model on. "auto" selects CUDA if available.

    Returns:
        Tuple of (model, tokenizer, torch_dtype, device).
    """
    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)

    torch_type = _select_precision(resolved_device)
    logger.info("Using device: %s, precision: %s", resolved_device, torch_type)

    logger.info("Loading tokenizer from %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    logger.info("Loading model from %s (quantization=%d)", model_path, quantization)
    load_kwargs = {
        "torch_dtype": torch_type,
        "trust_remote_code": True,
    }

    if quantization == 4:
        load_kwargs["load_in_4bit"] = True
    elif quantization == 8:
        load_kwargs["load_in_8bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model = model.eval()

    if quantization == 0:
        model = model.to(resolved_device)

    logger.info("Model loaded successfully")
    return model, tokenizer, torch_type, resolved_device


def _select_precision(device: torch.device) -> torch.dtype:
    """Select the best precision based on GPU capability."""
    if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16
