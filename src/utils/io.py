"""
File I/O utilities for reading videos and writing captions.
"""

import csv
import logging
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}


def find_videos(input_path: str) -> List[Path]:
    """Find all video files in a directory or return a single file.

    Args:
        input_path: Path to a video file or directory containing videos.

    Returns:
        Sorted list of video file paths.

    Raises:
        FileNotFoundError: If the input path does not exist.
        ValueError: If no video files are found.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if path.is_file():
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            return [path]
        raise ValueError(f"Not a recognized video file: {path}")

    videos = sorted(
        p for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        raise ValueError(
            f"No video files found in {input_path}. "
            f"Supported formats: {', '.join(VIDEO_EXTENSIONS)}"
        )

    logger.info("Found %d video files in %s", len(videos), input_path)
    return videos


def write_caption_txt(caption: str, video_path: Path, output_dir: Path) -> Path:
    """Write a caption to a text file named after the video.

    Args:
        caption: Generated caption text.
        video_path: Original video file path (used for naming).
        output_dir: Directory to write the caption file.

    Returns:
        Path to the written caption file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    caption_path = output_dir / f"{video_path.stem}.txt"
    caption_path.write_text(caption, encoding="utf-8")
    logger.debug("Wrote caption to %s", caption_path)
    return caption_path


def write_captions_csv(
    results: List[Tuple[str, str]], output_dir: Path, filename: str = "captions.csv"
) -> Path:
    """Write all captions to a single CSV file.

    Args:
        results: List of (video_filename, caption) tuples.
        output_dir: Directory to write the CSV file.
        filename: Name of the CSV file.

    Returns:
        Path to the written CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / filename

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "caption"])
        for video_name, caption in results:
            writer.writerow([video_name, caption])

    logger.info("Wrote %d captions to %s", len(results), csv_path)
    return csv_path
