"""
Caption generation using CogVLM2.

Takes extracted video frames and generates natural language descriptions
using the CogVLM2 vision-language model.
"""

import logging
from typing import Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.video.frame_extractor import load_video

logger = logging.getLogger(__name__)


def generate_caption(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    video_data: bytes,
    torch_type: torch.dtype,
    prompt: str = "Please describe this video in detail.",
    temperature: float = 0.1,
    max_new_tokens: int = 2048,
    top_k: int = 1,
    top_p: float = 0.1,
    do_sample: bool = False,
    strategy: str = "chat",
    max_frames: int = 24,
) -> str:
    """Generate a text caption for a video.

    Args:
        model: Loaded CogVLM2 model.
        tokenizer: Associated tokenizer.
        video_data: Raw video file bytes.
        torch_type: Torch dtype for inference.
        prompt: Captioning prompt to guide generation.
        temperature: Sampling temperature.
        max_new_tokens: Maximum tokens to generate.
        top_k: Top-k sampling parameter.
        top_p: Nucleus sampling parameter.
        do_sample: Whether to use sampling (False = greedy).
        strategy: Frame sampling strategy ("chat" or "base").
        max_frames: Maximum frames to extract.

    Returns:
        Generated caption string.
    """
    video = load_video(video_data, strategy=strategy, max_frames=max_frames)

    history = []
    inputs = model.build_conversation_input_ids(
        tokenizer=tokenizer,
        query=prompt,
        images=[video],
        history=history,
        template_version=strategy,
    )

    device = next(model.parameters()).device
    inputs = {
        "input_ids": inputs["input_ids"].unsqueeze(0).to(device),
        "token_type_ids": inputs["token_type_ids"].unsqueeze(0).to(device),
        "attention_mask": inputs["attention_mask"].unsqueeze(0).to(device),
        "images": [[inputs["images"][0].to(device).to(torch_type)]],
    }

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": 128002,
        "top_k": top_k,
        "do_sample": do_sample,
        "top_p": top_p,
        "temperature": temperature,
    }

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
        outputs = outputs[:, inputs["input_ids"].shape[1] :]
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return response
