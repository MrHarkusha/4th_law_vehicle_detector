import argparse
from pathlib import Path
import cv2
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-label aerial frames with Grounding DINO into YOLO format."
    )
    parser.add_argument("--frames-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--auto-dir", type=Path, default=Path("data/labels_auto"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument(
        "--model-id",
        type=str,
        default="IDEA-Research/grounding-dino-base",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="car . truck . bus . van . motorcycle . vehicle .",
        help="Lowercase text prompt ending with a period.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument(
        "--overwrite-labels",
        action="store_true",
        help="Overwrite existing files in data/labels/.",
    )
    return parser.parse_args()


def collect_images(frames_dir: Path) -> list[Path]:
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    files = [
        p for p in sorted(frames_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not files:
        raise RuntimeError(f"No image files found in: {frames_dir}")
    return files


def box_xyxy_to_yolo(
    box: list[float], img_w: int, img_h: int
) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(float(x0), float(img_w)))
    x1 = max(0.0, min(float(x1), float(img_w)))
    y0 = max(0.0, min(float(y0), float(img_h)))
    y1 = max(0.0, min(float(y1), float(img_h)))

    w_px = x1 - x0
    h_px = y1 - y0
    if w_px <= 1.0 or h_px <= 1.0:
        return None

    cx = ((x0 + x1) / 2.0) / img_w
    cy = ((y0 + y1) / 2.0) / img_h
    w = w_px / img_w
    h = h_px / img_h
    return cx, cy, w, h


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    args.auto_dir.mkdir(parents=True, exist_ok=True)
    args.labels_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(args.frames_dir)
    print(f"Found {len(image_paths)} frames in {args.frames_dir}")

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model_id).to(device)
    model.eval()

    total_boxes = 0
    for idx, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as raw_img:
            pil_img = raw_img.convert("RGB")
        img_w, img_h = pil_img.size

        inputs = processor(images=pil_img, text=args.prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            target_sizes=[(img_h, img_w)],
        )[0]

        yolo_lines: list[str] = []
        boxes = results["boxes"].detach().cpu().tolist()
        for box in boxes:
            converted = box_xyxy_to_yolo(box, img_w, img_h)
            if converted is not None:
                cx, cy, w, h = converted
                # Single unified class `0` ("vehicle") for student detector training
                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        content = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
        auto_file = args.auto_dir / f"{img_path.stem}.txt"
        label_file = args.labels_dir / f"{img_path.stem}.txt"

        auto_file.write_text(content, encoding="utf-8")
        if args.overwrite_labels or not label_file.exists():
            label_file.write_text(content, encoding="utf-8")

        total_boxes += len(yolo_lines)
        if idx % 25 == 0 or idx == len(image_paths):
            print(f"[{idx}/{len(image_paths)}] {img_path.name}: {len(yolo_lines)} boxes")

    print(f"Done. Total detected vehicle boxes: {total_boxes}")


if __name__ == "__main__":
    main()