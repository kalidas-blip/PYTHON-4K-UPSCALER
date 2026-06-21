"""
Image Upscaler
==============

Put your images in the input folder, then run:

    python enhancer.py

Custom folders:

    python enhancer.py --input my_images --output fixed_images

Best quality mode:

    python enhancer.py --mode best
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
except ImportError:
    Image = None
    ImageEnhance = None
    ImageFilter = None
    ImageOps = None

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_INPUT_FOLDER = "."
DEFAULT_OUTPUT_FOLDER = "upscaled_images"
FOUR_K_LONG_EDGE = 3840


def pause_if_needed(no_pause: bool = False) -> None:
    if no_pause:
        return
    if sys.platform.startswith("win") and sys.stdin.isatty():
        input("\nPress Enter to close...")


def check_required_packages() -> bool:
    if Image is not None:
        return True

    print("Missing required package: pillow")
    print()
    print("no worries just paste this command in powershell and rerun the bat file:")
    print("  python -m pip install pillow")
    print()
    print("For more quality, install the optional packages too:")
    print("  python -m pip install pillow opencv-python numpy")
    return False


def find_images(folder: Path) -> list[Path]:
    images = []

    if not folder.exists():
        folder.mkdir(parents=True)
        return images

    for file_path in folder.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_FORMATS:
            images.append(file_path)

    return sorted(images)


def make_output_path(input_path: Path, output_folder: Path) -> Path:
    new_name = f"{input_path.stem}_upscaled{input_path.suffix.lower()}"
    return output_folder / new_name


def get_upscaled_size(width: int, height: int, target_long_edge: int) -> tuple[int, int]:
    longest_side = max(width, height)

    if longest_side >= target_long_edge:
        return width, height

    scale = target_long_edge / longest_side
    new_width = round(width * scale)
    new_height = round(height * scale)
    return new_width, new_height


def pillow_upscale(image: Image.Image, new_size: tuple[int, int], mode: str) -> Image.Image:
    if mode == "best":
        current = image
        while current.width * 2 < new_size[0] and current.height * 2 < new_size[1]:
            current = current.resize((current.width * 2, current.height * 2), Image.Resampling.LANCZOS)
        return current.resize(new_size, Image.Resampling.LANCZOS)

    return image.resize(new_size, Image.Resampling.LANCZOS)


def opencv_enhance(image: Image.Image, mode: str) -> Image.Image:
    if cv2 is None or np is None:
        return image

    rgb_image = np.array(image.convert("RGB"))
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    if mode == "best":
        denoised = cv2.fastNlMeansDenoisingColored(
            bgr_image,
            None,
            h=4,
            hColor=4,
            templateWindowSize=7,
            searchWindowSize=21,
        )
        detailed = cv2.detailEnhance(denoised, sigma_s=6, sigma_r=0.08)
    else:
        detailed = cv2.bilateralFilter(bgr_image, d=5, sigmaColor=30, sigmaSpace=30)

    rgb_result = cv2.cvtColor(detailed, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_result)


def final_polish(image: Image.Image, mode: str) -> Image.Image:
    if mode == "best":
        image = image.filter(ImageFilter.UnsharpMask(radius=1.6, percent=135, threshold=3))
        image = ImageEnhance.Sharpness(image).enhance(1.12)
        image = ImageEnhance.Contrast(image).enhance(1.04)
        image = ImageEnhance.Color(image).enhance(1.03)
    else:
        image = image.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=4))
        image = ImageEnhance.Sharpness(image).enhance(1.06)
        image = ImageEnhance.Contrast(image).enhance(1.02)

    return image


def save_image(image: Image.Image, output_path: Path) -> None:
    suffix = output_path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        image = image.convert("RGB")
        image.save(output_path, quality=95, optimize=True, progressive=True)
    elif suffix == ".png":
        image.save(output_path, optimize=True)
    elif suffix == ".webp":
        image.save(output_path, quality=95, method=6)
    else:
        image.save(output_path)


def upscale_with_fallback(input_path: Path, output_path: Path, mode: str, target_long_edge: int) -> None:
    with Image.open(input_path) as img:
        image = ImageOps.exif_transpose(img)
        image = image.convert("RGBA") if image.mode in {"RGBA", "LA"} else image.convert("RGB")

        new_size = get_upscaled_size(image.width, image.height, target_long_edge)
        image = pillow_upscale(image, new_size, mode)
        image = opencv_enhance(image, mode)
        image = final_polish(image, mode)
        save_image(image, output_path)


def process_image(
    input_path: Path,
    output_folder: Path,
    mode: str,
    target_long_edge: int,
) -> bool:
    output_path = make_output_path(input_path, output_folder)

    try:
        upscale_with_fallback(input_path, output_path, mode, target_long_edge)
        return True
    except Exception as error:
        print(f"  Failed: {input_path.name} ({error})")
        return False


def run_upscaler(args: argparse.Namespace) -> None:
    if not check_required_packages():
        return

    input_folder = Path(args.input)
    output_folder = Path(args.output)
    output_folder.mkdir(parents=True, exist_ok=True)

    images = find_images(input_folder)

    if not images and args.input == DEFAULT_INPUT_FOLDER:
        backup_input_folder = Path("input_images")
        backup_images = find_images(backup_input_folder)
        if backup_images:
            input_folder = backup_input_folder
            images = backup_images

    print("Image Upscaler")
    print("--------------")
    print(f"Input folder : {input_folder.resolve()}")
    print(f"Output folder: {output_folder.resolve()}")
    print(f"Mode         : {args.mode}")
    print()

    if not images:
        print("No images found.")
        print()
        print("What to do:")
        print(f"  1. Put your .jpg, .jpeg, .png, .webp images in: {input_folder.resolve()}")
        print("  2. Or choose another folder with --input")
        print("  3. Run this bat again.")
        print()
        print("Example:")
        print("  python enhancer.py")
        print("  python enhancer.py --input my_images --output upscaled_images")
        return

    success_count = 0

    for index, image_path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] Processing {image_path.name}...")
        ok = process_image(
            input_path=image_path,
            output_folder=output_folder,
            mode=args.mode,
            target_long_edge=args.target,
        )

        if ok:
            success_count += 1
            print("  Done")

    print()
    print(f"Finished. {success_count}/{len(images)} image(s) processed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch upscale and enhance images.")
    parser.add_argument("--input", default=DEFAULT_INPUT_FOLDER, help="Folder containing input images.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FOLDER, help="Folder for enhanced images.")
    parser.add_argument("--mode", choices=["fast", "best"], default="best", help="Enhancement quality mode.")
    parser.add_argument("--target", type=int, default=FOUR_K_LONG_EDGE, help="Target long edge size. 3840 is 4K-like.")
    parser.add_argument("--no-pause", action="store_true", help="Do not pause before closing on Windows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run_upscaler(args)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as error:
        print()
        print("Something went wrong:")
        print(error)
        print()
        print("Try installing dependencies:")
        print("  python -m pip install pillow opencv-python numpy")
    finally:
        pause_if_needed(args.no_pause)


if __name__ == "__main__":
    main()
