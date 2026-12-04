import csv
from pathlib import Path
import cv2

TARGET_FPS = 2  # Number of frames to save per second (e.g. 1 or 2)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_video"
OUT_DIR = PROJECT_ROOT / "data" / "frames"
META_PATH = OUT_DIR / "metadata.csv"


def extract_from_video(video_path: Path, split: str, writer: csv.writer) -> int:
    """Extract sampled frames from a video file and record metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video: {video_path}")
        return 0

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Frame sampling step: e.g., at 30 FPS and TARGET_FPS=1, take every 30th frame
    step = max(1, round(orig_fps / TARGET_FPS)) if orig_fps > 0 else 1

    split_out_dir = OUT_DIR / split
    split_out_dir.mkdir(parents=True, exist_ok=True)

    video_id = video_path.stem
    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            timestamp_sec = round(frame_idx / orig_fps, 2) if orig_fps > 0 else 0.0
            filename = f"{video_id}_f{frame_idx:06d}.jpg"
            out_path = split_out_dir / filename

            cv2.imwrite(str(out_path), frame)
            writer.writerow([
                split,
                video_id,
                filename,
                frame_idx,
                timestamp_sec,
                orig_fps,
                TARGET_FPS,
                width,
                height,
            ])
            saved_count += 1

        frame_idx += 1

    cap.release()
    print(
        f"[{split}] {video_path.name}: {orig_fps:.1f} FPS, total {total_frames} frames "
        f"-> saved {saved_count} frames ({width}x{height})"
    )
    return saved_count


def main() -> None:
    print(f"[DEBUG] RAW_DIR = {RAW_DIR.resolve()}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "split",
            "video_id",
            "filename",
            "frame_idx",
            "timestamp_sec",
            "orig_fps",
            "sampled_fps",
            "width",
            "height",
        ])

        total_saved = 0
        for split in ["train", "eval"]:
            split_dir = RAW_DIR / split

            if not split_dir.exists():
                continue

            for video_file in sorted(split_dir.glob("*.mp4")):
                total_saved += extract_from_video(video_file, split, writer)

    print(f"\nDone! Total frames saved: {total_saved}")

if __name__ == "__main__":
    main()