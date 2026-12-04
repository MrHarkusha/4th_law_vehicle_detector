import argparse
import glob
import math
import os
import sys
import torch

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.dirname(EVAL_DIR)
for path in (EVAL_DIR, MODEL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from detector import VehicleDetector
from geometry import (
    decode_predictions,
    estimate_distance_meters,
    load_ground_truth_boxes,
    load_image,
)
from metrics import evaluate_distance_range


def _print_report(
    frames_count: int,
    fov_deg: float,
    focal_length_px: float,
    car_len_m: float,
    fps: float,
    metrics_near: dict,
    metrics_far: dict,
) -> None:
    mean_map50 = (metrics_near["map50"] + metrics_far["map50"]) / 2.0
    print("\nAssumptions:")
    print(
        f"  FOV_h={fov_deg} deg | f_px={focal_length_px:.1f} px | "
        f"car_len={car_len_m} m | FPS={fps} | frames={frames_count}"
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


def run_evaluation(args) -> None:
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
        "0-200m", frames_data, args.fps, args.iou, 0.0, 200.0, device
    )
    metrics_far = evaluate_distance_range(
        "200-400m", frames_data, args.fps, args.iou, 200.0, 400.0, device
    )
    _print_report(
        len(frames_data),
        args.fov_deg,
        focal_length_px,
        args.car_len_m,
        args.fps,
        metrics_near,
        metrics_far,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/model_v3/best_train_loss.pt")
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
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())