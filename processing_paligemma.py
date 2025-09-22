from typing import Iterable
import numpy as np
from PIL import Image
import torch

IMAGENET_STANDARD_MEAN = [0.5, 0.5, 0.5]
IMAGENET_STANDARD_STD = [0.5, 0.5, 0.5]


def add_image_tokens_to_prompt(prefix_prompt: str, bos_token: str, image_seq_len: int, image_token: str) -> str:
    # input text is tokenized normally.
    # <bos> added at the beginning, with additional \n appended.
    return f"{image_token * image_seq_len}{bos_token}{prefix_prompt}\n"


def resize(image: Image.Image, size: tuple[int, int], resample: Image.Resampling | None = None, reducing_gap: int | None = None) -> Image.Image:
    return image.resize(size, resample=resample, reducing_gap=reducing_gap)

def rescale(image: np.ndarray, scale: float, dtype: np.dtype = np.float32) -> np.ndarray:
    return (image * scale).astype(dtype)

def normalize(
    image: np.ndarray,
    mean: float | Iterable[float],
    std: float | Iterable[float],
) -> np.ndarray:
    mean = np.array(mean, dtype=image.dtype)
    std = np.array(std, dtype=image.dtype)
    image = (image - mean) / std
    return image

def process_images(
    images: list[Image.Image],
    size: dict[str, int] | None = None,
    resample: Image.Resampling | None = None,
    rescale_factor: float | None = None,
    image_mean: float | list[float] | None = None,
    image_std: float | list[float] | None = None,
) -> list[np.ndarray]:
    height, width = size[0], size[1]
    
    # Convert RGBA images to RGB if needed
    images = [image.convert("RGB") if image.mode in ["RGBA", "LA"] else image for image in images]
    
    images = [resize(image=image, size=(height, width), resample=resample) for image in images]

    images = [np.array(image) for image in images]
    images = [rescale(image=image, scale=rescale_factor) for image in images]
    images = [normalize(image=image, mean=image_mean, std=image_std) for image in images]
    images = [image.transpose(2, 0, 1) for image in images] # [h, w, c] -> [c, h, w]

    return images

class PaliGemmaProcessor:

    IMAGE_TOKEN = "<image>"

    def __init__(self, tokenizer, num_image_tokens: int, image_size: int):
        super().__init__()

        self.image_seq_length = num_image_tokens
        self.image_size = image_size

        # Tokenizer described here: https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/paligemma/README.md#tokenizer
        tokens_to_add = {"additional_special_tokens": [self.IMAGE_TOKEN]}
        tokenizer.add_special_tokens(tokens_to_add)
        EXTRA_TOKENS = [
            f"<loc{i:04d}>" for i in range(1024)
        ]  # These tokens are used for object detection (bounding boxes)
        EXTRA_TOKENS += [
            f"<seg{i:03d}>" for i in range(128)
        ]  # These tokens are used for object segmentation
        tokenizer.add_tokens(EXTRA_TOKENS)
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.IMAGE_TOKEN)
        # We will add the BOS and EOS tokens ourselves
        tokenizer.add_bos_token = False
        tokenizer.add_eos_token = False

        self.tokenizer = tokenizer

    def __call__(
        self,
        text: list[str],
        images: list[Image.Image],
        padding: str = "longest",
        truncation: bool = True,
    ) -> dict:
        assert len(images) == 1 and len(text) == 1, f"Received {len(images)} images and {len(text)} prompts"

        pixel_values = process_images(
            images,
            size=(self.image_size, self.image_size),
            resample=Image.Resampling.BICUBIC,
            rescale_factor=1 / 255.0,
            image_mean=IMAGENET_STANDARD_MEAN,
            image_std=IMAGENET_STANDARD_STD,
        )

        # list of np arrays to single np array [b, c, h, w]
        pixel_values = np.stack(pixel_values, axis=0)
        pixel_values = torch.tensor(pixel_values)

        input_strings = [
            add_image_tokens_to_prompt(
                prefix_prompt=prompt,
                bos_token=self.tokenizer.bos_token,
                image_seq_len=self.image_seq_length,
                image_token=self.IMAGE_TOKEN,
            )
            for prompt in text
        ]

        # Returns input_ids and attention_mask as Pytorch tensors
        input_ids = self.tokenizer(
            input_strings,
            return_tensors="pt",
            padding=padding,
            truncation=truncation,
        )

        return {
            "pixel_values": pixel_values,
            **input_ids,
        }