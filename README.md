# CogVideo Video Captioning

> Automatically generate detailed text descriptions from video files using CogVLM2, for use as training data in CogVideoX fine-tuning.

## Overview

### What is this?

This workflow takes video files and produces natural language captions describing their content. It uses the CogVLM2-LLaMA3-Caption vision-language model to "watch" videos and write detailed descriptions of what happens in them.

### Why use this?

Manually writing captions for hundreds or thousands of training videos is impractical. This tool automates that process, producing high-quality text descriptions that can feed directly into CogVideoX fine-tuning pipelines. Without it, you would need to watch each video yourself and write a caption by hand.

### When to use this?

Use this workflow when you have a collection of video files that need text captions before fine-tuning a CogVideoX model. It is the typical first step in a dataset preparation pipeline.

**Example use cases:**

- Captioning a dataset of videos before LoRA fine-tuning CogVideoX
- Building a text-video paired dataset from unlabeled video collections
- Generating detailed descriptions for video search and retrieval systems

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with 20-30 GB VRAM (or 8-12 GB with quantization)
- GPU compute capability 8.0+ recommended for bfloat16 (Ampere or newer)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-zai-org-cogvideo-video-captioning.git
cd workflow-zai-org-cogvideo-video-captioning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Caption a single video
python scripts/caption_single.py my_video.mp4

# Caption all videos in a directory
python scripts/caption_videos.py --input /path/to/videos --output ./output

# Use a config file with custom settings
python scripts/caption_videos.py --input /path/to/videos --config config/default.yaml
```

---

## Project Structure

```
workflow-zai-org-cogvideo-video-captioning/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default configuration
├── src/
│   ├── __init__.py
│   ├── captioning/
│   │   ├── __init__.py
│   │   ├── model_loader.py       # CogVLM2 model loading and precision selection
│   │   └── generator.py          # Caption generation from video frames
│   ├── video/
│   │   ├── __init__.py
│   │   └── frame_extractor.py    # Video decoding and frame sampling
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and merging
│       └── io.py                 # Video discovery and caption file I/O
├── scripts/
│   ├── caption_videos.py         # Batch captioning entry point
│   └── caption_single.py         # Single-video captioning entry point
└── .gitignore
```

**Why this structure?** Video captioning is a data processing pipeline with distinct stages: video loading, model inference, and output writing. Separating these into `video/`, `captioning/`, and `utils/` makes each stage independently testable and lets you swap components (e.g., a different frame sampling strategy) without touching unrelated code.

---

## Configuration

All settings can be specified in a YAML config file or overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.path` | HuggingFace model ID or local path | `THUDM/cogvlm2-llama3-caption` |
| `model.quantization` | Quantization level (0, 4, or 8 bit) | `0` |
| `video.strategy` | Frame sampling: `chat` (1/sec) or `base` (uniform) | `chat` |
| `video.max_frames` | Maximum frames extracted per video | `24` |
| `generation.prompt` | Text prompt guiding caption generation | `Please describe this video in detail.` |
| `generation.temperature` | Sampling temperature (lower = more deterministic) | `0.1` |
| `generation.max_new_tokens` | Maximum caption length in tokens | `2048` |
| `output.format` | Output format: `txt` (per-video files) or `csv` | `txt` |

### Example Config

```yaml
model:
  path: "THUDM/cogvlm2-llama3-caption"
  quantization: 4  # Use 4-bit to reduce VRAM

video:
  strategy: "chat"
  max_frames: 24

generation:
  prompt: "Describe the visual content and actions in this video."
  temperature: 0.1

output:
  dir: "./captions"
  format: "csv"
```

---

## Detailed Usage

### Batch Captioning

Process an entire directory of videos:

```bash
python scripts/caption_videos.py \
    --input /data/my_videos/ \
    --output ./captions \
    --config config/default.yaml
```

Output structure (with `txt` format):
```
captions/
├── video_001.txt
├── video_002.txt
└── video_003.txt
```

### CLI Overrides

Any config value can be overridden from the command line:

```bash
python scripts/caption_videos.py \
    --input /data/my_videos/ \
    --output ./captions \
    --quantization 4 \
    --prompt "Summarize this video in one sentence." \
    --strategy base \
    --format csv
```

### Using Captions for CogVideoX Fine-tuning

The output text files are directly compatible with CogVideoX training datasets. Place the caption files alongside your videos and reference them in your training config:

```
data/
├── videos.txt      # List of video paths
├── prompts.txt     # List of caption file paths (generated by this tool)
├── video_001.mp4
├── video_001.txt   # Generated caption
├── video_002.mp4
└── video_002.txt   # Generated caption
```

### Reducing Memory Usage

If you have limited GPU memory, use quantization:

```bash
# 4-bit quantization (~8-12 GB VRAM)
python scripts/caption_videos.py --input ./videos --quantization 4

# 8-bit quantization (~12-16 GB VRAM)
python scripts/caption_videos.py --input ./videos --quantization 8
```

---

## References

- [CogVideo Repository](https://github.com/THUDM/CogVideo) - Original CogVideoX implementation
- [CogVLM2-LLaMA3-Caption](https://huggingface.co/THUDM/cogvlm2-llama3-caption) - Vision-language model used for captioning
- [CogVideoX Paper](https://arxiv.org/abs/2408.06072) - Technical details on CogVideoX

---

## License

This project follows the license terms of the [CogVideo repository](https://github.com/THUDM/CogVideo) and the [CogVLM2 model](https://huggingface.co/THUDM/cogvlm2-llama3-caption).
