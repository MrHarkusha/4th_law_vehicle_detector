import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.ops import nms


def count_parameters(model: nn.Module) -> dict[str, int]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total": total_parameters,
        "trainable": trainable_parameters,
    }


class VehicleDetector(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        self.features = nn.Sequential(*list(backbone.features.children())[:9])
        feature_channels = 48

        self.head = nn.Sequential(
            nn.Conv2d(feature_channels, 160, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
            nn.Conv2d(160, 160, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
            nn.Conv2d(160, 5, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        features = self.features(input_tensor)
        return self.head(features)


if __name__ == "__main__":
    model = VehicleDetector()
    parameter_counts = count_parameters(model)
    print("Backbone            : mobilenet_v3_small (ImageNet)")
    print(f"Total parameters    : {parameter_counts['total']:,}")
    print(f"Trainable parameters: {parameter_counts['trainable']:,}")

    dummy_input = torch.randn(1, 3, 1080, 1920)
    output = model(dummy_input)
    print(f"Input shape : {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(output.shape)}")