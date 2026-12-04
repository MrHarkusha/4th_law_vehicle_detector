import argparse
from pathlib import Path
import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Review and edit YOLO bounding boxes on frames using OpenCV."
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
        "--max-width",
        type=int,
        default=1600,
        help="Max display width in pixels for comfortable viewing.",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=950,
        help="Max display height in pixels for comfortable viewing.",
    )
    return parser.parse_args()


def collect_images(frames_dir: Path) -> list[Path]:
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    files = [
        p
        for p in sorted(frames_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not files:
        raise RuntimeError(f"No image files found in: {frames_dir}")
    return files


def load_yolo_boxes(
    label_path: Path, img_w: int, img_h: int
) -> list[tuple[int, int, int, int, int]]:
    """Returns list of (class_id, x0, y0, x1, y1) in original image pixel coords."""
    boxes: list[tuple[int, int, int, int, int]] = []
    if not label_path.exists():
        return boxes

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = map(float, parts[1:5])

        x0 = int(round((cx - w / 2.0) * img_w))
        y0 = int(round((cy - h / 2.0) * img_h))
        x1 = int(round((cx + w / 2.0) * img_w))
        y1 = int(round((cy + h / 2.0) * img_h))

        x0 = max(0, min(x0, img_w - 1))
        y0 = max(0, min(y0, img_h - 1))
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))

        if x1 > x0 and y1 > y0:
            boxes.append((cls_id, x0, y0, x1, y1))
    return boxes


def save_yolo_boxes(
    label_path: Path,
    boxes: list[tuple[int, int, int, int, int]],
    img_w: int,
    img_h: int,
) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for cls_id, x0, y0, x1, y1 in boxes:
        x0_c = max(0.0, min(float(x0), float(img_w)))
        y0_c = max(0.0, min(float(y0), float(img_h)))
        x1_c = max(0.0, min(float(x1), float(img_w)))
        y1_c = max(0.0, min(float(y1), float(img_h)))
        w_px = x1_c - x0_c
        h_px = y1_c - y0_c
        if w_px <= 1.0 or h_px <= 1.0:
            continue
        cx = ((x0_c + x1_c) / 2.0) / img_w
        cy = ((y0_c + y1_c) / 2.0) / img_h
        w = w_px / img_w
        h = h_px / img_h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    content = "\n".join(lines) + ("\n" if lines else "")
    label_path.write_text(content, encoding="utf-8")


def find_box_at(
    boxes: list[tuple[int, int, int, int, int]], px: int, py: int
) -> int | None:
    """Finds smallest box containing point (px, py) in original image coords."""
    best_idx: int | None = None
    best_area: int | None = None
    for idx, (_, x0, y0, x1, y1) in enumerate(boxes):
        if x0 <= px <= x1 and y0 <= py <= y1:
            area = max(1, (x1 - x0) * (y1 - y0))
            if best_area is None or area < best_area:
                best_area = area
                best_idx = idx
    return best_idx


def main() -> None:
    args = parse_args()
    image_paths = collect_images(args.frames_dir)
    args.labels_dir.mkdir(parents=True, exist_ok=True)

    window_name = "YOLO Label Reviewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    state = {
        "frame_idx": 0,
        "boxes": [],
        "selected": None,
        "dirty": False,
        "scale": 1.0,
        "img_w": 1,
        "img_h": 1,
        "drag_start": None,
        "drag_curr": None,
        "status_msg": "",
    }

    def load_frame(idx: int) -> None:
        idx = max(0, min(idx, len(image_paths) - 1))
        state["frame_idx"] = idx
        img_path = image_paths[idx]
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        img_h, img_w = frame.shape[:2]
        scale_w = args.max_width / img_w
        scale_h = args.max_height / img_h
        scale = min(1.0, scale_w, scale_h)

        label_path = args.labels_dir / f"{img_path.stem}.txt"
        boxes = load_yolo_boxes(label_path, img_w, img_h)

        state["frame"] = frame
        state["img_w"] = img_w
        state["img_h"] = img_h
        state["scale"] = scale
        state["boxes"] = boxes
        state["selected"] = 0 if boxes else None
        state["dirty"] = False
        state["drag_start"] = None
        state["drag_curr"] = None
        state["status_msg"] = ""

    def to_orig_coords(vx: int, vy: int) -> tuple[int, int]:
        ox = int(round(vx / state["scale"]))
        oy = int(round(vy / state["scale"]))
        ox = max(0, min(ox, state["img_w"] - 1))
        oy = max(0, min(oy, state["img_h"] - 1))
        return ox, oy

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        ox, oy = to_orig_coords(x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag_start"] = (ox, oy)
            state["drag_curr"] = (ox, oy)

        elif event == cv2.EVENT_MOUSEMOVE and state["drag_start"] is not None:
            state["drag_curr"] = (ox, oy)

        elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
            sx, sy = state["drag_start"]
            state["drag_start"] = None
            state["drag_curr"] = None

            if abs(ox - sx) <= 3 and abs(oy - sy) <= 3:
                hit = find_box_at(state["boxes"], ox, oy)
                state["selected"] = hit
            else:
                x0, x1 = sorted((sx, ox))
                y0, y1 = sorted((sy, oy))
                if x1 - x0 > 2 and y1 - y0 > 2:
                    state["boxes"].append((0, x0, y0, x1, y1))
                    state["selected"] = len(state["boxes"]) - 1
                    state["dirty"] = True
                    state["status_msg"] = "Added box (unsaved)"

        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = find_box_at(state["boxes"], ox, oy)
            if hit is not None:
                state["boxes"].pop(hit)
                if not state["boxes"]:
                    state["selected"] = None
                elif state["selected"] is not None:
                    state["selected"] = min(state["selected"], len(state["boxes"]) - 1)
                state["dirty"] = True
                state["status_msg"] = "Removed box on right-click (unsaved)"

    cv2.setMouseCallback(window_name, on_mouse)
    load_frame(0)

    while True:
        img_path = image_paths[state["frame_idx"]]
        label_path = args.labels_dir / f"{img_path.stem}.txt"
        canvas = state["frame"].copy()

        for idx, (cls_id, x0, y0, x1, y1) in enumerate(state["boxes"]):
            is_sel = idx == state["selected"]
            color = (0, 255, 255) if is_sel else (0, 220, 0)
            thickness = 2 if is_sel else 1
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness)

        if state["drag_start"] is not None and state["drag_curr"] is not None:
            sx, sy = state["drag_start"]
            cx, cy = state["drag_curr"]
            cv2.rectangle(canvas, (sx, sy), (cx, cy), (0, 165, 255), 2)

        if state["scale"] < 1.0:
            disp_w = int(round(state["img_w"] * state["scale"]))
            disp_h = int(round(state["img_h"] * state["scale"]))
            disp = cv2.resize(canvas, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        else:
            disp = canvas

        dirty_flag = " [UNSAVED]" if state["dirty"] else ""
        header = (
            f"[{state['frame_idx'] + 1}/{len(image_paths)}] {img_path.name} | "
            f"boxes: {len(state['boxes'])}{dirty_flag}"
        )
        controls = (
            "LMB drag: +box | LMB click: select | RMB click: del | "
            "x/Del: del sel | s: save | a/d: prev/next | q/Esc: quit"
        )
        if state["status_msg"]:
            controls = f"{state['status_msg']} | {controls}"

        cv2.rectangle(disp, (0, 0), (disp.shape[1], 52), (20, 20, 20), -1)
        cv2.putText(
            disp, header, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
        )
        cv2.putText(
            disp, controls, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1
        )

        cv2.imshow(window_name, disp)
        key = cv2.waitKeyEx(20)
        if key == -1:
            continue

        low = key & 0xFF
        if low in (ord("q"), 27):
            if state["dirty"]:
                save_yolo_boxes(label_path, state["boxes"], state["img_w"], state["img_h"])
            break
        elif low == ord("s"):
            save_yolo_boxes(label_path, state["boxes"], state["img_w"], state["img_h"])
            state["dirty"] = False
            state["status_msg"] = f"Saved {label_path.name}"
        elif low in (ord("d"), ord("n")) or key == 2555904:  # Right arrow
            if state["dirty"]:
                save_yolo_boxes(label_path, state["boxes"], state["img_w"], state["img_h"])
            load_frame(state["frame_idx"] + 1)
        elif low in (ord("a"), ord("p")) or key == 2424832:  # Left arrow
            if state["dirty"]:
                save_yolo_boxes(label_path, state["boxes"], state["img_w"], state["img_h"])
            load_frame(state["frame_idx"] - 1)
        elif low in (ord("x"), 8, 127) or key == 3014656:  # Backspace / Delete
            if state["selected"] is not None and 0 <= state["selected"] < len(state["boxes"]):
                state["boxes"].pop(state["selected"])
                if not state["boxes"]:
                    state["selected"] = None
                else:
                    state["selected"] = min(state["selected"], len(state["boxes"]) - 1)
                state["dirty"] = True
                state["status_msg"] = "Deleted selected box (unsaved)"

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()