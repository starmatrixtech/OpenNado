import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """U-Net for dual-channel segmentation (binary mask + risk)."""
    def __init__(self, in_channels=6, out_channels=2):
        super().__init__()
        c = [64, 128, 256, 512]

        # Encoder
        self.enc1 = DoubleConv(in_channels, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[3] * 2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(c[3] * 2, c[3], kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c[3] * 2, c[2])

        self.up3 = nn.ConvTranspose2d(c[2], c[2], kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c[2] * 2, c[1])

        self.up2 = nn.ConvTranspose2d(c[1], c[1], kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c[1] * 2, c[0])

        self.up1 = nn.ConvTranspose2d(c[0], c[0], kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c[0] * 2, c[0])

        # Output: 2 channels (binary mask + risk)
        self.out = nn.Conv2d(c[0], out_channels, kernel_size=1)

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.out(d1)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    """Combined Dice + BCE for segmentation + MSE for risk regression."""
    def __init__(self, dice_w=0.7, bce_w=0.3, mse_w=1.0):
        super().__init__()
        self.dice_w = dice_w
        self.bce_w = bce_w
        self.mse_w = mse_w
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        seg_pred = pred[:, 0:1]
        seg_target = target[:, 0:1]
        risk_pred = pred[:, 1:2]
        risk_target = target[:, 1:2]

        seg_loss = self.dice_w * self.dice(seg_pred, seg_target) + self.bce_w * self.bce(seg_pred, seg_target)

        storm_mask = seg_target > 0.5
        if storm_mask.sum() > 0:
            risk_loss = self.mse(risk_pred[storm_mask], risk_target[storm_mask])
        else:
            risk_loss = torch.tensor(0.0, device=pred.device)

        return seg_loss + self.mse_w * risk_loss, seg_loss.item(), risk_loss.item()
