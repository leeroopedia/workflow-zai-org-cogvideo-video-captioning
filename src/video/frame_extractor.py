"""
Video frame extraction using decord.

Loads video files and extracts representative frames using configurable
sampling strategies for input to the CogVLM2 captioning model.
"""

import io
import logging
from typing import Optional

import numpy as np
import torch
from decord import VideoReader, cpu, bridge

logger = logging.getLogger(__name__)


def load_video(
    video_data: bytes,
    strategy: str = "chat",
    max_frames: int = 24,
    clip_start_sec: int = 0,
    clip_end_sec: int = 60,
) -> torch.Tensor:
    """Extract frames from video bytes using the specified sampling strategy.

    Args:
        video_data: Raw video file bytes.
        strategy: Frame sampling strategy.
            - "chat": Sample one frame per second up to max_frames.
            - "base": Uniformly sample max_frames from a clip range.
        max_frames: Maximum number of frames to extract.
        clip_start_sec: Start time in seconds for "base" strategy.
        clip_end_sec: End time in seconds for "base" strategy.

    Returns:
        Video tensor of shape [C, T, H, W] with extracted frames.

    Raises:
        ValueError: If an unknown strategy is provided.
    """
    bridge.set_bridge("torch")
    decord_vr = VideoReader(io.BytesIO(video_data), ctx=cpu(0))
    total_frames = len(decord_vr)

    logger.debug(
        "Video has %d frames at %.1f fps", total_frames, decord_vr.get_avg_fps()
    )

    if strategy == "base":
        frame_id_list = _sample_base(
            decord_vr, total_frames, max_frames, clip_start_sec, clip_end_sec
        )
    elif strategy == "chat":
        frame_id_list = _sample_chat(decord_vr, total_frames, max_frames)
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy!r}. Use 'chat' or 'base'.")

    logger.info("Extracted %d frames using '%s' strategy", len(frame_id_list), strategy)

    video_tensor = decord_vr.get_batch(frame_id_list)
    # Convert from [T, H, W, C] to [C, T, H, W]
    video_tensor = video_tensor.permute(3, 0, 1, 2)
    return video_tensor


def _sample_base(
    decord_vr: VideoReader,
    total_frames: int,
    num_frames: int,
    clip_start_sec: int,
    clip_end_sec: int,
) -> list:
    """Uniformly sample frames from a clip range."""
    fps = decord_vr.get_avg_fps()
    start_frame = int(clip_start_sec * fps)
    end_frame = min(total_frames, int(clip_end_sec * fps))
    frame_id_list = np.linspace(start_frame, end_frame - 1, num_frames, dtype=int)
    return frame_id_list.tolist()


def _sample_chat(
    decord_vr: VideoReader,
    total_frames: int,
    num_frames: int,
) -> list:
    """Sample one frame per second up to num_frames."""
    timestamps = decord_vr.get_frame_timestamp(np.arange(total_frames))
    timestamps = [t[0] for t in timestamps]
    max_second = round(max(timestamps)) + 1

    frame_id_list = []
    for second in range(max_second):
        closest_num = min(timestamps, key=lambda x: abs(x - second))
        index = timestamps.index(closest_num)
        frame_id_list.append(index)
        if len(frame_id_list) >= num_frames:
            break

    return frame_id_list
