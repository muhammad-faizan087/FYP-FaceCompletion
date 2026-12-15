from torch import nn
import torch

class GatedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.feature_conv = nn.Conv2d(
            in_channels, out_channels, 3, padding=1
        )

        self.gate_conv = nn.Conv2d(
            in_channels, out_channels, 3, padding=1
        )

    def forward(self, x):
        features = torch.relu(self.feature_conv(x))
        gates = torch.sigmoid(self.gate_conv(x))

        return features * gates

class Double_Conv(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.conv = nn.Sequential(
        # nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        GatedConv2d(in_channels, out_channels),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),

        # nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        GatedConv2d(out_channels, out_channels),
        nn.BatchNorm2d(out_channels),
        nn.ReLU()
    )

  def forward(self, x):
    return self.conv(x)

class DownBlock(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.conv = Double_Conv(in_channels, out_channels)
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

  def forward(self, x):
    conv = self.conv(x)
    pool = self.pool(conv)
    return conv, pool

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )

        self.conv = Double_Conv(
            out_channels + skip_channels, out_channels
        )

    def forward(self, x, x_skip):
      x = self.up(x)
      x = torch.cat((x, x_skip), dim=1)
      x = self.conv(x)
      return x
