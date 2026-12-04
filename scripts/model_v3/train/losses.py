import torch


def build_targets(predictions: torch.Tensor, batch_boxes: list[torch.Tensor]):
    batch_size, _, grid_height, grid_width = predictions.shape
    device = predictions.device
    objectness_target = torch.zeros(
        (batch_size, 1, grid_height, grid_width),
        dtype=torch.float32,
        device=device,
    )
    pos_pred, pos_gt = [], []

    for b_idx in range(batch_size):
        for cx, cy, w, h in batch_boxes[b_idx].to(device):
            gx = min(max(int(cx.item() * grid_width), 0), grid_width - 1)
            gy = min(max(int(cy.item() * grid_height), 0), grid_height - 1)
            objectness_target[b_idx, 0, gy, gx] = 1.0

            pos_gt.append(torch.stack([cx * grid_width - gx, cy * grid_height - gy, w, h]))
            cell = predictions[b_idx, 1:5, gy, gx]
            pos_pred.append(
                torch.stack(
                    [
                        torch.sigmoid(cell[0]),
                        torch.sigmoid(cell[1]),
                        torch.exp(cell[2].clamp(-6.0, 4.0)),
                        torch.exp(cell[3].clamp(-6.0, 4.0)),
                    ]
                )
            )

    if not pos_pred:
        empty = torch.zeros((0, 4), dtype=torch.float32, device=device)
        return objectness_target, empty, empty

    return objectness_target, torch.stack(pos_pred), torch.stack(pos_gt)


def _boxes_to_corners(boxes: torch.Tensor, grid_w: int, grid_h: int):
    w = (boxes[:, 2] * grid_w).clamp(min=1e-4)
    h = (boxes[:, 3] * grid_h).clamp(min=1e-4)
    return (
        boxes[:, 0] - 0.5 * w,
        boxes[:, 1] - 0.5 * h,
        boxes[:, 0] + 0.5 * w,
        boxes[:, 1] + 0.5 * h,
        w * h,
    )


def compute_iou_loss(
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    grid_width: int,
    grid_height: int,
) -> torch.Tensor:
    px1, py1, px2, py2, p_area = _boxes_to_corners(pred_boxes, grid_width, grid_height)
    gx1, gy1, gx2, gy2, g_area = _boxes_to_corners(gt_boxes, grid_width, grid_height)

    inter_w = (torch.minimum(px2, gx2) - torch.maximum(px1, gx1)).clamp(min=0.0)
    inter_h = (torch.minimum(py2, gy2) - torch.maximum(py1, gy1)).clamp(min=0.0)
    inter_area = inter_w * inter_h
    union_area = (p_area + g_area - inter_area).clamp(min=1e-6)
    return (1.0 - inter_area / union_area).mean()