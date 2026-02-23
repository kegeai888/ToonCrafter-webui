import argparse
import os
import re
import sys
from glob import glob
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gradio.i2v_test_application import Image2Video  # noqa: E402


def load_rgb_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def find_test_pair(prompt_dir: Path) -> tuple[str, str]:
    frame1_files = sorted(glob(str(prompt_dir / "*_frame1.png")))
    if not frame1_files:
        raise FileNotFoundError(f"No *_frame1.png found in {prompt_dir}")

    for frame1 in frame1_files:
        frame3 = frame1.replace("_frame1.png", "_frame3.png")
        if os.path.exists(frame3):
            return frame1, frame3

    raise FileNotFoundError(f"No matching *_frame3.png found for files in {prompt_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="ToonCrafter inference functional test")
    parser.add_argument("--resolution", default="320_512", help="Model resolution, e.g. 320_512")
    parser.add_argument("--steps", type=int, default=10, help="DDIM sampling steps")
    parser.add_argument("--cfg-scale", type=float, default=7.5, help="CFG scale")
    parser.add_argument("--eta", type=float, default=1.0, help="DDIM eta")
    parser.add_argument("--fs", type=int, default=10, help="Frame stride condition")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--prompt", default="a girl walking in anime style", help="Text prompt")
    parser.add_argument(
        "--temporal-length",
        type=int,
        default=4,
        help="Override temporal length for lower VRAM usage",
    )
    parser.add_argument(
        "--decode-chunk-size",
        type=int,
        default=2,
        help="Frames to decode at once (lower = less VRAM, slower)",
    )
    parser.add_argument(
        "--prompt-dir",
        default=str(REPO_ROOT / "prompts" / "512_interp"),
        help="Directory that contains *_frame1.png and *_frame3.png",
    )
    args = parser.parse_args()

    prompt_dir = Path(args.prompt_dir)
    frame1_path, frame3_path = find_test_pair(prompt_dir)

    print(f"[INFO] Using frame1: {frame1_path}")
    print(f"[INFO] Using frame3: {frame3_path}")

    image1 = load_rgb_image(frame1_path)
    image2 = load_rgb_image(frame3_path)

    print("[INFO] Loading Image2Video model...")
    i2v = Image2Video(result_dir=str(REPO_ROOT / "outputs"), resolution=args.resolution)
    for model in i2v.model_list:
        if hasattr(model, "temporal_length"):
            model.temporal_length = args.temporal_length
        if hasattr(model, "en_and_decode_n_samples_a_time"):
            model.en_and_decode_n_samples_a_time = args.decode_chunk_size
            print(f"[INFO] decode_chunk_size={args.decode_chunk_size}")
    print(f"[INFO] temporal_length={args.temporal_length}")

    print("[INFO] Running inference...")
    out_path = i2v.get_image(
        image=image1,
        prompt=args.prompt,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        eta=args.eta,
        fs=args.fs,
        seed=args.seed,
        image2=image2,
    )

    out_file = Path(out_path)
    print(f"[INFO] Returned output: {out_file}")

    if not out_file.exists():
        print(f"[FAIL] Output file does not exist: {out_file}")
        return 1

    if out_file.stat().st_size <= 0:
        print(f"[FAIL] Output file is empty: {out_file}")
        return 1

    expected_dir = REPO_ROOT / "outputs"
    if out_file.parent.resolve() != expected_dir.resolve():
        print(f"[FAIL] Output directory mismatch. expected={expected_dir}, got={out_file.parent}")
        return 1

    if not re.match(r"^outputs_\d{14}_.+\.mp4$", out_file.name):
        print(f"[FAIL] Output filename format invalid: {out_file.name}")
        return 1

    print("[PASS] Inference test passed.")
    print(f"[PASS] File size: {out_file.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
