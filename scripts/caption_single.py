#!/usr/bin/env python3
"""
Caption a single video and print the result to stdout.

Usage:
    python scripts/caption_single.py video.mp4
    python scripts/caption_single.py video.mp4 --prompt "Describe the action in this video."
    python scripts/caption_single.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.captioning.model_loader import load_model
from src.captioning.generator import generate_caption

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "video",
        type=str,
        help="Path to the video file.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Please describe this video in detail.",
        help="Captioning prompt.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="THUDM/cogvlm2-llama3-caption",
        help="HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--quantization",
        type=int,
        choices=[0, 4, 8],
        default=0,
        help="Quantization level: 0=none, 4=4-bit, 8=8-bit.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Generation temperature.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        logger.error("Video file not found: %s", args.video)
        sys.exit(1)

    model, tokenizer, torch_type, device = load_model(
        model_path=args.model_path,
        quantization=args.quantization,
    )

    video_data = video_path.read_bytes()
    caption = generate_caption(
        model=model,
        tokenizer=tokenizer,
        video_data=video_data,
        torch_type=torch_type,
        prompt=args.prompt,
        temperature=args.temperature,
    )

    print(caption)


if __name__ == "__main__":
    main()
