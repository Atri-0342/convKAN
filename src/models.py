
import torch.nn as nn
from kan_layer import KAN
from kan_conv import KANConv2d


class ImageNet(nn.Module):
    """
    Four architectures for comparing CNN and KAN components.

    1. cnn          : CNN + Linear
    2. cnn_kan      : CNN + KAN
    3. kanconv      : KAN Conv + Linear
    4. kanconv_kan  : KAN Conv + KAN
    """

    def __init__(
        self,
        kind="cnn",
        grid_size=5,
        spline_order=3,
        grid_range=(-3.0, 3.0),
        n_classes=10
    ):
        super().__init__()

        self.kind = kind

        kw = dict(
            grid_size=grid_size,
            spline_order=spline_order,
            grid_range=grid_range
        )

        # CNN-based feature extractor
        if kind in ("cnn", "cnn_kan"):

            self.features = nn.Sequential(
                nn.Conv2d(1, 8, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(8, 16, kernel_size=3),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Flatten()
            )

        # KAN convolution-based feature extractor
        elif kind in ("kanconv", "kanconv_kan"):

            self.features = nn.Sequential(
                KANConv2d(1, 8, 3, **kw),
                nn.BatchNorm2d(8),
                nn.MaxPool2d(2),

                KANConv2d(8, 16, 3, **kw),
                nn.BatchNorm2d(16),
                nn.MaxPool2d(2),

                nn.Flatten()
            )

        else:
            raise ValueError(f"Unknown model kind: {kind}")

        # Feature dimension: 16 * 5 * 5 = 400
        n_features = 16 * 25

        # Normalization
        self.norm = nn.BatchNorm1d(n_features)

        # Classifier
        if kind in ("cnn", "kanconv"):

            self.head = nn.Linear(
                n_features,
                n_classes
            )

        elif kind in ("cnn_kan", "kanconv_kan"):

            self.head = KAN(
                [n_features, n_classes],
                **kw
            )

    def head_input(self, x):
        return self.norm(self.features(x))

    def forward(self, x):
        x = self.head_input(x)
        return self.head(x)


def freeze_features(model):
    for p in model.features.parameters():
        p.requires_grad_(False)
