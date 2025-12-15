"""
Beginner-friendly patch extractor.
- Loads the source image.
- Slices into 128x128 patches (optionally overlap).
- Optionally saves patches to disk.
"""

import argparse
from pathlib import Path
from typing import List, Tuple

from PIL import Image


def extract_patches(
    image_path: str,
    patch_size: int = 128,
    overlap: int = 0,
    save_dir: str = "patches",
    save_files: bool = True,
) -> List[Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    stride = max(1, patch_size - overlap)
    coords: List[Tuple[int, int]] = []

    if save_files:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    count = 0
    for top in range(0, height - patch_size + 1, stride):
        for left in range(0, width - patch_size + 1, stride):
            box = (left, top, left + patch_size, top + patch_size)
            coords.append((left, top))
            patch = image.crop(box)
            if save_files:
                patch.save(Path(save_dir) / f"patch_{count:04d}.png")
            count += 1

    print(f"Extracted {len(coords)} patches from {image_path}")
    if save_files:
        print(f"Saved patches to {save_dir}")
    return coords


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract image patches.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to source image")
    parser.add_argument("--patch_size", type=int, default=128, help="Patch height/width")
    parser.add_argument("--overlap", type=int, default=0, help="Overlap pixels between patches")
    parser.add_argument(
        "--save_dir", type=str, default="patches", help="Folder to save patches (created if missing)"
    )
    parser.add_argument(
        "--no_save",
        action="store_true",
        help="If set, do not write patch files (still reports count).",
    )
    args = parser.parse_args()

    extract_patches(
        image_path=args.image_path,
        patch_size=args.patch_size,
        overlap=args.overlap,
        save_dir=args.save_dir,
        save_files=not args.no_save,
    )


if __name__ == "__main__":
    main()


