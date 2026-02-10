#!/usr/bin/env python3
"""
Generate text captions for video files using CogVLM2.

Usage:
    python scripts/caption_videos.py --input /path/to/videos --output ./output
    python scripts/caption_videos.py --input video.mp4 --config config/default.yaml
    python scripts/caption_videos.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.io import find_videos, write_caption_txt, write_captions_csv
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
        "--input",
        type=str,
        required=True,
        help="Path to a video file or directory containing video files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for caption files (overrides config).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="HuggingFace model ID or local path (overrides config).",
    )
    parser.add_argument(
        "--quantization",
        type=int,
        choices=[0, 4, 8],
        default=None,
        help="Quantization level: 0=none, 4=4-bit, 8=8-bit (overrides config).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Captioning prompt (overrides config).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["chat", "base"],
        default=None,
        help="Frame sampling strategy (overrides config).",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["txt", "csv"],
        default=None,
        help="Output format: txt (one file per video) or csv (single file).",
    )
    args = parser.parse_args()

    # Load and merge configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.model_path is not None:
        config["model"]["path"] = args.model_path
    if args.quantization is not None:
        config["model"]["quantization"] = args.quantization
    if args.prompt is not None:
        config["generation"]["prompt"] = args.prompt
    if args.strategy is not None:
        config["video"]["strategy"] = args.strategy
    if args.output is not None:
        config["output"]["dir"] = args.output
    if args.format is not None:
        config["output"]["format"] = args.format

    # Find videos
    videos = find_videos(args.input)
    logger.info("Processing %d video(s)", len(videos))

    # Load model
    model, tokenizer, torch_type, device = load_model(
        model_path=config["model"]["path"],
        quantization=config["model"]["quantization"],
    )

    # Generate captions
    output_dir = Path(config["output"]["dir"])
    results = []

    for i, video_path in enumerate(videos, 1):
        logger.info("[%d/%d] Captioning: %s", i, len(videos), video_path.name)

        video_data = video_path.read_bytes()
        caption = generate_caption(
            model=model,
            tokenizer=tokenizer,
            video_data=video_data,
            torch_type=torch_type,
            prompt=config["generation"]["prompt"],
            temperature=config["generation"]["temperature"],
            max_new_tokens=config["generation"]["max_new_tokens"],
            top_k=config["generation"]["top_k"],
            top_p=config["generation"]["top_p"],
            do_sample=config["generation"]["do_sample"],
            strategy=config["video"]["strategy"],
            max_frames=config["video"]["max_frames"],
        )

        results.append((video_path.name, caption))
        logger.info("Caption: %s", caption[:120] + ("..." if len(caption) > 120 else ""))

        if config["output"]["format"] == "txt":
            write_caption_txt(caption, video_path, output_dir)

    # Write CSV if requested
    if config["output"]["format"] == "csv":
        write_captions_csv(results, output_dir)

    logger.info(
        "Captioning complete. %d captions written to %s", len(results), output_dir
    )


if __name__ == "__main__":
    main()
