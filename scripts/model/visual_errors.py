import argparse
from datetime import datetime
import glob
import math
import os
import sys
import cv2
import torch

if r"D:\Projects\4th_law_vehicle_detector\scripts\model_v3" not in sys.path:
    sys.path.insert(0, r"D:\Projects\4th_law_vehicle_detector\scripts\model_v3")
if r"D:\Projects\4th_law_vehicle_detector\scripts\model_v3\evaluation" not in sys.path:
    sys.path.insert(0, r"D:\Projects\4th_law_vehicle_detector\scripts\model_v3\evaluation")

from detector import VehicleDetector
from geometry import ( # type: ignore[import-not-found]
    compute_iou_matrix,
    decode_predictions,
    estimate_distance_meters,
    load_ground_truth_boxes,
    load_image,
)


def draw_box(image, box_xyxy, color, label: str, thickness: int = 2) -> None:
    image_height, image_width = image.shape[:2]
    x1 = int(box_xyxy[0].item() * image_width)
    y1 = int(box_xyxy[1].item() * image_height)
    x2 = int(box_xyxy[2].item() * image_width)
    y2 = int(box_xyxy[3].item() * image_height)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        text_y = max(y1 - 6, 16)
        cv2.putText(
            image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _score_frame(
    image_path: str,
    labels_dir: str,
    model: VehicleDetector,
    args,
    focal_length_px: float,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict:
    input_tensor = load_image(image_path, args.img_w, args.img_h, mean, std, device)
    raw_prediction = model(input_tensor)[0]
    pred_boxes, pred_scores = decode_predictions(raw_prediction, args.conf, args.nms)
    pred_distances = estimate_distance_meters(
        pred_boxes,
        args.img_w,
        args.img_h,
        focal_length_px,
        args.car_len_m,
    )

    file_stem = os.path.splitext(os.path.basename(image_path))[0]
    gt_boxes = load_ground_truth_boxes(os.path.join(labels_dir, file_stem + ".txt"), device)

    if len(pred_boxes) and len(gt_boxes):
        iou_matrix = compute_iou_matrix(pred_boxes, gt_boxes)
    else:
        iou_matrix = torch.zeros(
            (len(pred_boxes), len(gt_boxes)),
            dtype=torch.float32,
            device=device,
        )

    matched_gt_indices = set()
    tp_mask = torch.zeros((len(pred_boxes),), dtype=torch.bool, device=device)

    for pred_index in torch.argsort(pred_scores, descending=True).tolist():
        if len(gt_boxes) > 0:
            best_iou, best_gt_index = torch.max(iou_matrix[pred_index], dim=0)
            gt_index = int(best_gt_index.item())
            if float(best_iou.item()) >= args.iou and gt_index not in matched_gt_indices:
                matched_gt_indices.add(gt_index)
                tp_mask[pred_index] = True

    tp_count = int(tp_mask.sum().item())
    fp_count = len(pred_boxes) - tp_count
    fn_count = len(gt_boxes) - len(matched_gt_indices)

    return {
        "error_score": fp_count + fn_count,
        "path": image_path,
        "gt_boxes": gt_boxes.cpu(),
        "pred_boxes": pred_boxes.cpu(),
        "pred_scores": pred_scores.cpu(),
        "pred_distances": pred_distances.cpu(),
        "tp_mask": tp_mask.cpu(),
        "tp_count": tp_count,
        "fp_count": fp_count,
        "fn_count": fn_count,
    }


def _render_error_frame(item: dict, img_w: int, img_h: int):
    canvas = cv2.imread(item["path"])
    if canvas is None:
        return None
    if (canvas.shape[1], canvas.shape[0]) != (img_w, img_h):
        canvas = cv2.resize(canvas, (img_w, img_h))

    for box in item["gt_boxes"]:
        draw_box(canvas, box, (0, 220, 0), "GT", thickness=2)

    for index, box in enumerate(item["pred_boxes"]):
        is_tp = bool(item["tp_mask"][index].item())
        color = (255, 160, 0) if is_tp else (0, 0, 255)
        tag = (
            f"{'TP' if is_tp else 'FP'} "
            f"{item['pred_scores'][index].item():.2f} "
            f"({item['pred_distances'][index].item():.0f}m)"
        )
        draw_box(canvas, box, color, tag, thickness=2)

    summary = f"TP={item['tp_count']} FP={item['fp_count']} FN={item['fn_count']}"
    cv2.putText(
        canvas,
        summary,
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/model_v3/best_train_loss.pt")
    parser.add_argument("--images_dir", default="data/frames/eval")
    parser.add_argument("--labels_dir", default="data/labels/eval")
    parser.add_argument("--out-dir", default="runs/model_v3/visual_errors/")
    parser.add_argument("--max-save", type=int, default=5)
    parser.add_argument("--img-w", type=int, default=1920)
    parser.add_argument("--img-h", type=int, default=1080)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--car-len-m", type=float, default=4.5)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--nms", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    run_dir = os.path.join(args.out_dir, datetime.now().strftime("%Y_%m_%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    focal_length_px = args.img_w / (2.0 * math.tan(math.radians(args.fov_deg) / 2.0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.ckpt, map_location=device)
    model = VehicleDetector().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    image_paths = sorted(glob.glob(os.path.join(args.imgs_dir, "*.jpg")))
    scored_frames = []

    with torch.no_grad():
        for image_path in image_paths:
            scored_frames.append(
                _score_frame(
                    image_path,
                    args.lbls_dir,
                    model,
                    args,
                    focal_length_px,
                    mean,
                    std,
                    device,
                )
            )

    scored_frames.sort(key=lambda item: item["error_score"], reverse=True)

    for rank, item in enumerate(scored_frames[: args.max_save], start=1):
        canvas = _render_error_frame(item, args.img_w, args.img_h)
        if canvas is None:
            continue

        file_stem = os.path.splitext(os.path.basename(item["path"]))[0]
        out_path = os.path.join(
            run_dir,
            f"{rank:02d}_{file_stem}_fp{item['fp_count']}_fn{item['fn_count']}.jpg",
        )
        cv2.imwrite(out_path, canvas)

    saved_count = min(args.max_save, len(scored_frames))
    print(f"Saved {saved_count} frames to: {run_dir}")


if __name__ == "__main__":
    main()