import argparse
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.dirname(TRAIN_DIR)
for path in (TRAIN_DIR, MODEL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from dataset import VehicleFramesDataset, collate_samples
from detector import VehicleDetector
from losses import build_targets, compute_iou_loss


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VehicleFramesDataset(args.images_dir,args.labels_dir,args.img_w,args.img_h)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_samples)
    model = VehicleDetector().to(device)

    print(f"Device={device} | Samples={len(dataset)} | Batch={args.batch_size} | ")

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    obj_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    box_l1_fn = nn.SmoothL1Loss(beta=0.03)

    os.makedirs(args.out_dir, exist_ok=True)
    best_path = os.path.join(args.out_dir, "best_train_loss.pt")
    last_path = os.path.join(args.out_dir, "last.pt")
    best_loss = float("inf")

    # epoch loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "obj": 0.0, "box": 0.0}

        # batches loop
        for images, boxes in loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)

            preds = model(images)
            obj_target, pos_pred, pos_gt = build_targets(preds, boxes)
            _, _, grid_h, grid_w = preds.shape

            loss_obj = obj_loss_fn(preds[:, 0:1, :, :], obj_target)
            loss_box = (
                box_l1_fn(pos_pred, pos_gt) + compute_iou_loss(pos_pred, pos_gt, grid_w, grid_h)
                if len(pos_pred) > 0
                else torch.tensor(0.0, device=device)
            )
            loss = loss_obj + 10.0 * loss_box

            loss.backward()
            optimizer.step()

            sums["loss"] += loss.item()
            sums["obj"] += loss_obj.item()
            sums["box"] += loss_box.item()

        n = max(len(loader), 1)
        avg_loss = sums["loss"] / n
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"loss={avg_loss:.4f} | obj={sums['obj'] / n:.4f} | box={sums['box'] / n:.4f}"
        )

        best_loss = min(best_loss, avg_loss)
        ckpt = {
            "epoch": epoch,
            "best_train_loss": best_loss,
            "img_size": (args.img_w, args.img_h),
            "model_state": model.state_dict(),
        }
        torch.save(ckpt, last_path)
        if avg_loss == best_loss:
            torch.save(ckpt, best_path)

    print(f"\nDone. Best train loss={best_loss:.4f} saved to: {best_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", default="data/frames/train")
    parser.add_argument("--labels_dir", default="data/labels/train")
    parser.add_argument("--out-dir", default="runs/train_results")
    parser.add_argument("--img-w", type=int, default=1920)
    parser.add_argument("--img-h", type=int, default=1080)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-augment", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())