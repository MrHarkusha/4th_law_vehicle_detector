import argparse
import glob
import math
import os
import sys
import cv2
import torch

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.dirname(EVAL_DIR)
for path in (EVAL_DIR, MODEL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from detector import VehicleDetector


def load_image(
    image_path: str,
    image_width: int,
    image_height: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    bgr_image = cv2.imread(image_path)
    if bgr_image is None:
        raise FileNotFoundError(f"Failed to open frame: {image_path}")

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    if (rgb_image.shape[1], rgb_image.shape[0]) != (image_width, image_height):
        rgb_image = cv2.resize(rgb_image, (image_width, image_height))

    image_tensor = (
        torch.from_numpy(rgb_image).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
    )
    return ((image_tensor - mean) / std).unsqueeze(0)


def load_ground_truth_boxes(label_path: str, device: torch.device) -> torch.Tensor:
    boxes_xyxy = []
    if os.path.exists(label_path):
        with open(label_path, encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) >= 5:
                    _, center_x, center_y, box_width, box_height = map(float, parts[:5])
                    if box_width > 0 and box_height > 0:
                        x1 = center_x - box_width / 2.0
                        y1 = center_y - box_height / 2.0
                        x2 = center_x + box_width / 2.0
                        y2 = center_y + box_height / 2.0
                        boxes_xyxy.append([x1, y1, x2, y2])

    if not boxes_xyxy:
        return torch.zeros((0, 4), dtype=torch.float32, device=device)
    return torch.tensor(boxes_xyxy, dtype=torch.float32, device=device).clamp(0.0, 1.0)


def estimate_distance_meters(
    boxes_xyxy: torch.Tensor,
    image_width: int,
    image_height: int,
    focal_length_px: float,
    car_length_meters: float,
) -> torch.Tensor:
    if len(boxes_xyxy) == 0:
        return torch.zeros((0,), dtype=torch.float32, device=boxes_xyxy.device)

    width_px = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * image_width
    height_px = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]) * image_height
    max_size_px = torch.maximum(width_px, height_px).clamp(min=1.0)
    return (car_length_meters * focal_length_px) / max_size_px


def compute_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return torch.zeros((len(boxes_a), len(boxes_b)), dtype=torch.float32, device=boxes_a.device)

    left_top = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    right_bottom = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection_area = (right_bottom - left_top).clamp(min=0.0).prod(dim=-1)

    area_a = ((boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))[:, None]
    area_b = ((boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))[None, :]
    union_area = (area_a + area_b - intersection_area).clamp(min=1e-9)
    return intersection_area / union_area


def decode_predictions(
    raw_prediction: torch.Tensor,
    confidence_threshold: float,
    nms_threshold: float,
):
    device = raw_prediction.device
    _, grid_height, grid_width = raw_prediction.shape

    objectness_scores = torch.sigmoid(raw_prediction[0])
    grid_y, grid_x = torch.where(objectness_scores >= confidence_threshold)
    if len(grid_x) == 0:
        return (
            torch.zeros((0, 4), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
        )

    box_deltas = raw_prediction[1:5, grid_y, grid_x]
    center_x = (grid_x.to(torch.float32) + torch.sigmoid(box_deltas[0])) / grid_width
    center_y = (grid_y.to(torch.float32) + torch.sigmoid(box_deltas[1])) / grid_height
    box_width = torch.exp(box_deltas[2].clamp(-6.0, 4.0)).clamp(0.0, 1.0)
    box_height = torch.exp(box_deltas[3].clamp(-6.0, 4.0)).clamp(0.0, 1.0)

    boxes = torch.stack(
        [
            center_x - box_width / 2.0,
            center_y - box_height / 2.0,
            center_x + box_width / 2.0,
            center_y + box_height / 2.0,
        ],
        dim=1,
    ).clamp(0.0, 1.0)
    confidences = objectness_scores[grid_y, grid_x]

    sorted_indices = torch.argsort(confidences, descending=True).tolist()
    kept_indices = []
    while sorted_indices:
        current_index = sorted_indices.pop(0)
        kept_indices.append(current_index)
        if sorted_indices:
            remaining_tensor = torch.tensor(sorted_indices, dtype=torch.long, device=device)
            overlaps = compute_iou_matrix(
                boxes[current_index : current_index + 1],
                boxes[remaining_tensor],
            )[0]
            sorted_indices = [
                candidate_index
                for candidate_index, iou_value in zip(sorted_indices, overlaps.tolist())
                if iou_value <= nms_threshold
            ]

    return boxes[kept_indices], confidences[kept_indices]


def compute_ap50(
    samples: list[tuple[float, bool]],
    total_gt_count: int,
    device: torch.device,
) -> float:
    if total_gt_count == 0 or not samples:
        return 0.0

    samples.sort(key=lambda item: item[0], reverse=True)
    true_positives = torch.tensor(
        [1.0 if item[1] else 0.0 for item in samples],
        device=device,
    ).cumsum(0)
    false_positives = torch.tensor(
        [0.0 if item[1] else 1.0 for item in samples],
        device=device,
    ).cumsum(0)

    recall = true_positives / total_gt_count
    precision = true_positives / (true_positives + false_positives)

    recall_curve = torch.cat(
        [torch.tensor([0.0], device=device), recall, torch.tensor([1.0], device=device)]
    )
    precision_curve = torch.cat(
        [torch.tensor([0.0], device=device), precision, torch.tensor([0.0], device=device)]
    )

    for index in range(len(precision_curve) - 2, -1, -1):
        precision_curve[index] = torch.maximum(
            precision_curve[index],
            precision_curve[index + 1],
        )

    changed_indices = torch.where(recall_curve[1:] != recall_curve[:-1])[0] + 1
    ap_value = torch.sum(
        (recall_curve[changed_indices] - recall_curve[changed_indices - 1])
        * precision_curve[changed_indices]
    )
    return float(ap_value.item())


def evaluate_distance_range(
    range_name: str,
    frames_data: list[dict],
    fps: float,
    iou_threshold: float,
    min_distance_m: float,
    max_distance_m: float,
    device: torch.device,
):
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    total_gt = 0
    first_tp_frame_index = 0
    found_first_tp = False
    ap_samples: list[tuple[float, bool]] = []

    for frame_index, frame in enumerate(frames_data):
        gt_boxes = frame["gt_boxes"]
        gt_distances = frame["gt_distances"]
        if len(gt_boxes) > 0:
            gt_mask = (gt_distances >= min_distance_m) & (gt_distances < max_distance_m)
            gt_boxes = gt_boxes[gt_mask]
        total_gt += len(gt_boxes)

        pred_boxes = frame["pred_boxes"]
        pred_scores = frame["pred_scores"]
        pred_distances = frame["pred_distances"]
        if len(pred_boxes) > 0:
            pred_mask = (pred_distances >= min_distance_m) & (pred_distances < max_distance_m)
            pred_boxes = pred_boxes[pred_mask]
            pred_scores = pred_scores[pred_mask]

        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            iou_matrix = compute_iou_matrix(pred_boxes, gt_boxes)
        else:
            iou_matrix = torch.zeros(
                (len(pred_boxes), len(gt_boxes)),
                dtype=torch.float32,
                device=device,
            )

        matched_gt_indices = set()
        frame_has_tp = False

        for pred_index in torch.argsort(pred_scores, descending=True).tolist():
            score = float(pred_scores[pred_index].item())
            if len(gt_boxes) > 0:
                best_iou, best_gt_index = torch.max(iou_matrix[pred_index], dim=0)
                gt_index = int(best_gt_index.item())
                if float(best_iou.item()) >= iou_threshold and gt_index not in matched_gt_indices:
                    true_positives += 1
                    matched_gt_indices.add(gt_index)
                    frame_has_tp = True
                    ap_samples.append((score, True))
                    continue

            false_positives += 1
            ap_samples.append((score, False))

        false_negatives += len(gt_boxes) - len(matched_gt_indices)
        if frame_has_tp and not found_first_tp:
            first_tp_frame_index = frame_index
            found_first_tp = True

    detection_rate = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives)
        else 0.0
    )
    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives)
        else 0.0
    )
    false_alarms_per_minute = false_positives * 60.0 / max(len(frames_data), 1)
    time_to_first_detection = f"{first_tp_frame_index / fps:.2f}s" if found_first_tp else "N/A"
    map50_value = compute_ap50(ap_samples, total_gt, device)

    return {
        "range_name": range_name,
        "detection_rate": detection_rate,
        "precision": precision,
        "false_alarms_per_minute": false_alarms_per_minute,
        "time_to_first_detection": time_to_first_detection,
        "map50": map50_value,
        "counts": f"TP={true_positives} FP={false_positives} FN={false_negatives} GT={total_gt}",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/train_results/best_train_loss.pt")
    parser.add_argument("--imgs-dir", default="data/frames/eval")
    parser.add_argument("--lbls-dir", default="data/labels/eval")
    parser.add_argument("--img-w", type=int, default=1920)
    parser.add_argument("--img-h", type=int, default=1080)
    parser.add_argument("--fov-deg", type=float, default=60.0)
    parser.add_argument("--car-len-m", type=float, default=3.5)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--conf", type=float, default=0.65)
    parser.add_argument("--nms", type=float, default=0.3)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    focal_length_px = args.img_w / (2.0 * math.tan(math.radians(args.fov_deg) / 2.0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.ckpt, map_location=device)
    model = VehicleDetector().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    image_paths = sorted(glob.glob(os.path.join(args.imgs_dir, "*.jpg")))
    frames_data = []

    with torch.no_grad():
        for image_path in image_paths:
            input_tensor = load_image(
                image_path,
                args.img_w,
                args.img_h,
                mean,
                std,
                device,
            )
            raw_prediction = model(input_tensor)[0]
            pred_boxes, pred_scores = decode_predictions(raw_prediction, args.conf, args.nms)

            file_stem = os.path.splitext(os.path.basename(image_path))[0]
            gt_boxes = load_ground_truth_boxes(
                os.path.join(args.lbls_dir, file_stem + ".txt"),
                device,
            )

            frames_data.append(
                {
                    "pred_boxes": pred_boxes,
                    "pred_scores": pred_scores,
                    "pred_distances": estimate_distance_meters(
                        pred_boxes,
                        args.img_w,
                        args.img_h,
                        focal_length_px,
                        args.car_len_m,
                    ),
                    "gt_boxes": gt_boxes,
                    "gt_distances": estimate_distance_meters(
                        gt_boxes,
                        args.img_w,
                        args.img_h,
                        focal_length_px,
                        args.car_len_m,
                    ),
                }
            )

    metrics_near = evaluate_distance_range(
        "0-200m",
        frames_data,
        args.fps,
        args.iou,
        0.0,
        200.0,
        device,
    )
    metrics_far = evaluate_distance_range(
        "200-400m",
        frames_data,
        args.fps,
        args.iou,
        200.0,
        400.0,
        device,
    )
    mean_map50 = (metrics_near["map50"] + metrics_far["map50"]) / 2.0

    print("\nAssumptions:")
    print(
        f"  FOV_h={args.fov_deg} deg | f_px={focal_length_px:.1f} px | "
        f"car_len={args.car_len_m} m | FPS={args.fps} | frames={len(frames_data)}"
    )
    print("-" * 56)
    print(f"{'METRIC':<24} {'0-200 m':>12} {'200-400 m':>14}")
    print("-" * 56)
    print(
        f"{'Detection rate':<24} "
        f"{metrics_near['detection_rate']:>12.3f} {metrics_far['detection_rate']:>14.3f}"
    )
    print(
        f"{'Precision':<24} "
        f"{metrics_near['precision']:>12.3f} {metrics_far['precision']:>14.3f}"
    )
    print(
        f"{'False alarms / min':<24} "
        f"{metrics_near['false_alarms_per_minute']:>12.2f} "
        f"{metrics_far['false_alarms_per_minute']:>14.2f}"
    )
    print(
        f"{'Time to first det.':<24} "
        f"{metrics_near['time_to_first_detection']:>12} "
        f"{metrics_far['time_to_first_detection']:>14}"
    )
    print(
        f"{'mAP@0.5':<24} "
        f"{metrics_near['map50']:>12.3f} {metrics_far['map50']:>14.3f}"
    )
    print("-" * 56)
    print(f"mAP@0.5 mean (0-200m & 200-400m): {mean_map50:.3f}")
    print(f"Counts  0-200m : {metrics_near['counts']}")
    print(f"Counts 200-400m: {metrics_far['counts']}")


if __name__ == "__main__":
    main()