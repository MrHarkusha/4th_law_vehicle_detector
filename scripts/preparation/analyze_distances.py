import argparse
import math
from pathlib import Path
import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate object distances and distribution across range bands."
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/frames/eval"),
        help="Directory with frame images.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("data/labels/eval"),
        help="Directory with YOLO label .txt files.",
    )
    parser.add_argument(
        "--fov-deg",
        type=float,
        default=75.0,
        help="Horizontal camera FOV in degrees.",
    )
    parser.add_argument(
        "--ref-length-m",
        type=float,
        default=4.3,
        help="Reference vehicle length in meters.",
    )
    parser.add_argument(
        "--size-metric",
        choices=("max_side", "geom_mean"),
        default="max_side",
        help="Box pixel size metric: max(w_px, h_px) or sqrt(w_px * h_px).",
    )
    return parser.parse_args()


def focal_length_px(img_w: int, fov_deg: float) -> float:
    fov_rad = math.radians(fov_deg)
    return img_w / (2.0 * math.tan(fov_rad / 2.0))


def box_size_px(w_norm: float, h_norm: float, img_w: int, img_h: int, mode: str) -> float:
    w_px = w_norm * img_w
    h_px = h_norm * img_h
    if mode == "geom_mean":
        return math.sqrt(max(w_px * h_px, 1e-6))
    return max(w_px, h_px)


def main() -> None:
    args = parse_args()
    images = [
        p
        for p in sorted(args.frames_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not images:
        raise RuntimeError(f"No images found in {args.frames_dir}")

    buckets = {"0-200m": 0, "200-400m": 0, ">400m": 0}
    sizes_by_bucket: dict[str, list[float]] = {k: [] for k in buckets}
    resolutions: set[tuple[int, int]] = set()
    total_boxes = 0
    missing_labels = 0

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        img_h, img_w = frame.shape[:2]
        resolutions.add((img_w, img_h))
        f_px = focal_length_px(img_w, args.fov_deg)

        label_path = args.labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
            continue

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            _, _, _, w_n, h_n = map(float, parts[:5])
            s_px = box_size_px(w_n, h_n, img_w, img_h, args.size_metric)
            if s_px <= 1.0:
                continue

            dist_m = (args.ref_length_m * f_px) / s_px
            total_boxes += 1

            if dist_m <= 200.0:
                b = "0-200m"
            elif dist_m <= 400.0:
                b = "200-400m"
            else:
                b = ">400m"

            buckets[b] += 1
            sizes_by_bucket[b].append(s_px)

    res_str = ", ".join(f"{w}x{h}" for w, h in sorted(resolutions))
    print(f"Frames checked : {len(images)} | Resolutions (WxH): {res_str} | Missing labels: {missing_labels}")
    print(
        f"Assumptions    : FOV_h={args.fov_deg} deg, ref_length={args.ref_length_m} m, "
        f"size_metric={args.size_metric}, total_boxes={total_boxes}"
    )
    for b in ("0-200m", "200-400m", ">400m"):
        cnt = buckets[b]
        pct = (cnt / total_boxes * 100.0) if total_boxes else 0.0
        vals = sizes_by_bucket[b]
        min_s = min(vals) if vals else 0.0
        avg_s = sum(vals) / len(vals) if vals else 0.0
        max_s = max(vals) if vals else 0.0
        print(
            f"  {b:8s}: {cnt:4d} boxes ({pct:5.1f}%) | "
            f"box_px min={min_s:5.1f}, avg={avg_s:5.1f}, max={max_s:5.1f}"
        )


if __name__ == "__main__":
    main()