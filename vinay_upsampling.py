"""ResNet-34 U-Net whose decoder upsampling operator is chosen by name.

The three operators double the resolution of a feature map. Everything else in the network is shared, which is
what lets a comparison between them be read as the effect of the operator.
"""
import math
import zlib

import torch
import torch.nn as nn
import torchvision

OPERATORS = ("bilinear", "tconv2", "tconv4")
ENCODER_PARTS = ("stem", "enc1", "enc2", "enc3", "enc4")


class Upsample2x(nn.Module):
    """Doubles height and width and maps c_in to c_out channels. The only component that differs between arms."""

    def __init__(self, kind, c_in, c_out):
        super().__init__()
        if kind == "bilinear":
            self.op = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                    nn.Conv2d(c_in, c_out, 3, padding=1, bias=False))
        elif kind == "tconv2":
            self.op = nn.ConvTranspose2d(c_in, c_out, kernel_size=2, stride=2, bias=False)
        elif kind == "tconv4":
            self.op = nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False)
        else:
            raise ValueError(f"unknown operator {kind!r}, expected one of {OPERATORS}")
        self.post = nn.Sequential(nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.post(self.op(x))


def conv_bn_relu(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class DecoderStage(nn.Module):
    """Upsample, join the encoder skip of the same resolution if there is one, then two fusion convolutions."""

    def __init__(self, kind, c_in, c_skip, c_out):
        super().__init__()
        self.up = Upsample2x(kind, c_in, c_out)
        self.fuse = nn.Sequential(conv_bn_relu(c_out + c_skip, c_out), conv_bn_relu(c_out, c_out))

    def forward(self, x, skip=None):
        x = self.up(x)
        return self.fuse(x if skip is None else torch.cat([x, skip], 1))


class EdgeUNet(nn.Module):
    """ResNet-34 encoder (strides 2 to 32) and five decoder stages back to the input resolution."""

    def __init__(self, kind, n_classes, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.kind = kind
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)                  # 64 channels at stride 2
        self.pool, self.enc1, self.enc2, self.enc3, self.enc4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        self.dec4 = DecoderStage(kind, 512, 256, 256)                       # stride 32 to 16
        self.dec3 = DecoderStage(kind, 256, 128, 128)                       # to 8
        self.dec2 = DecoderStage(kind, 128, 64, 64)                         # to 4
        self.dec1 = DecoderStage(kind, 64, 64, 64)                          # to 2, joined with the stem
        self.dec0 = DecoderStage(kind, 64, 0, 32)                           # to 1, no skip at full resolution
        self.head = nn.Conv2d(32, n_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        d = self.dec1(self.dec2(self.dec3(self.dec4(s4, s3), s2), s1), s0)
        return self.head(self.dec0(d))

    def seed_decoder(self, seed):
        """Draw each decoder and head weight from a generator keyed by (seed, layer name).

        A layer that exists in every variant then starts from the same values in every variant, however many
        random numbers the operators before it would have used under the default initialisation.
        """
        for name, m in self.named_modules():
            if name.split(".")[0] in ENCODER_PARTS:
                continue
            if isinstance(m, nn.ConvTranspose2d):
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1] / (m.stride[0] * m.stride[1])
            elif isinstance(m, nn.Conv2d):
                fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
            else:
                continue
            g = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * math.sqrt(2.0 / fan_in))
                if m.bias is not None:
                    m.bias.zero_()
        return self

    def parameter_groups(self, lr_encoder, lr_decoder):
        """Two optimiser groups, so the pretrained encoder can use a smaller learning rate than the new decoder."""
        encoder, decoder = [], []
        for name, p in self.named_parameters():
            (encoder if name.split(".")[0] in ENCODER_PARTS else decoder).append(p)
        return [{"params": encoder, "lr": lr_encoder}, {"params": decoder, "lr": lr_decoder}]

    def operator_parameters(self):
        """Number of weights inside the upsampling operators alone."""
        return sum(p.numel() for name, p in self.named_parameters() if ".up.op" in name)
