# VLM from Scratch

A PyTorch implementation of PaliGemma (Vision Language Model) built from scratch following [Umar Jamil's tutorial](https://www.youtube.com/watch?v=vAmKB7iPkWw).

## What it does

Combines a vision encoder (SigLIP) with a language model (Gemma) to answer questions about images.

## Files

- `modeling_siglip.py` - Vision encoder
- `modeling_gemma.py` - Language model  
- `processing_paligemma.py` - Image/text preprocessing
- `utils.py` - Model loading
- `inference.py` - Main script

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python inference.py \
    --model_path "/path/to/paligemma/model" \
    --prompt "What is this?" \
    --image_file_path "test_images/pic1.png"
```

Or use the launch script:
```bash
./launch_inference.sh
```

## Notes

- Downloads PaliGemma model from Hugging Face
- Supports CPU and GPU (CUDA/MPS)
- Uses KV-cache for efficient generation