import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

from src.person3.unet import DoubleConv


class ConvNeXtUNet(nn.Module):
    """U-Net style segmentation model with a pretrained ConvNeXt-Tiny encoder."""

    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()

        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        backbone = convnext_tiny(weights=weights)
        feats = backbone.features

        # ConvNeXt-Tiny feature stages:
        # stage1: stride 4,  96 channels  (64x64 for 256x256 input)
        # stage2: stride 8,  192 channels (32x32)
        # stage3: stride 16, 384 channels (16x16)
        # stage4: stride 32, 768 channels (8x8)
        self.stage1 = nn.Sequential(feats[0], feats[1])
        self.stage2 = nn.Sequential(feats[2], feats[3])
        self.stage3 = nn.Sequential(feats[4], feats[5])
        self.stage4 = nn.Sequential(feats[6], feats[7])

        self.up3 = nn.ConvTranspose2d(768, 384, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(384 + 384, 384)

        self.up2 = nn.ConvTranspose2d(384, 192, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(192 + 192, 192)

        self.up1 = nn.ConvTranspose2d(192, 96, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(96 + 96, 96)

        self.final_head = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x):
        input_size = x.shape[2:]

        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        d3 = self.up3(c4)
        d3 = self.dec3(torch.cat([d3, c3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, c2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, c1], dim=1))

        out = self.final_head(d1)
        return F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)
