import os
import cv2
import torch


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
                        boxes_xyxy.append(
                            [
                                center_x - box_width / 2.0,
                                center_y - box_height / 2.0,
                                center_x + box_width / 2.0,
                                center_y + box_height / 2.0,
                            ]
                        )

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