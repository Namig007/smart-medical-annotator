import torch
from torch import nn


class DoubleConvolution(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class SmallUNet(nn.Module):
    """A small U-Net for binary lung segmentation."""

    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2)

        self.encoder_1 = DoubleConvolution(1, 16)
        self.encoder_2 = DoubleConvolution(16, 32)
        self.bottleneck = DoubleConvolution(32, 64)

        self.up_2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder_2 = DoubleConvolution(64, 32)
        self.up_1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.decoder_1 = DoubleConvolution(32, 16)

        self.output_layer = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        encoder_1 = self.encoder_1(image)
        encoder_2 = self.encoder_2(self.pool(encoder_1))
        bottleneck = self.bottleneck(self.pool(encoder_2))

        decoder_2 = self.up_2(bottleneck)
        decoder_2 = torch.cat((decoder_2, encoder_2), dim=1)
        decoder_2 = self.decoder_2(decoder_2)

        decoder_1 = self.up_1(decoder_2)
        decoder_1 = torch.cat((decoder_1, encoder_1), dim=1)
        decoder_1 = self.decoder_1(decoder_1)

        return self.output_layer(decoder_1)
