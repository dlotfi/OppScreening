import torch
import torch.nn as nn


def get_norm_layer(norm_type):
    """Return a normalization layer based on the given type."""
    if norm_type == "batch":
        return nn.BatchNorm3d
    elif norm_type == "instance":
        return nn.InstanceNorm3d
    else:
        raise ValueError(f"Unsupported norm_type {norm_type}")


class UNetGenerator(nn.Module):
    """
    Simple U-Net based generator for Pix2Pix.
    Takes multi-label masks as input and generates images.

    Args:
        in_channels: Number of input channels (number of segmentation classes)
        out_channels: Number of output channels (4 for multi-phase CT)
        ngf: Number of generator filters in the first conv layer
        norm_layer: Normalization layer
        use_dropout: Whether to use dropout in decoder
        n_downsampling: Number of downsampling layers
    """
    def __init__(self, in_channels, out_channels, ngf=64, norm_layer="batch",
                 use_dropout=False, n_downsampling=3):
        super().__init__()

        norm_layer = get_norm_layer(norm_layer)

        if n_downsampling > 3:
            n_downsampling = 3  # Limit to avoid too small feature maps

        # Simple fixed architecture for 3 downsampling layers
        if n_downsampling == 3:
            # Encoder
            self.down1 = nn.Sequential(
                nn.Conv3d(in_channels, ngf, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True)
            )
            self.down2 = nn.Sequential(
                nn.Conv3d(ngf, ngf * 2, 4, 2, 1, bias=False),
                norm_layer(ngf * 2),
                nn.LeakyReLU(0.2, inplace=True)
            )
            self.down3 = nn.Sequential(
                nn.Conv3d(ngf * 2, ngf * 4, 4, 2, 1, bias=False),
                norm_layer(ngf * 4),
                nn.LeakyReLU(0.2, inplace=True)
            )

            # Bottleneck
            self.bottleneck = nn.Sequential(
                nn.Conv3d(ngf * 4, ngf * 8, 4, 2, 1, bias=False),
                nn.LeakyReLU(0.2, inplace=True)
            )

            # Decoder
            up1_layers = [
                nn.ConvTranspose3d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
                norm_layer(ngf * 4),
                nn.ReLU(inplace=True)
            ]
            if use_dropout:
                up1_layers.append(nn.Dropout3d(0.5))
            self.up1 = nn.Sequential(*up1_layers)

            up2_layers = [
                nn.ConvTranspose3d(ngf * 4 + ngf * 4, ngf * 2, 4, 2, 1, bias=False),  # Skip connection from down3
                norm_layer(ngf * 2),
                nn.ReLU(inplace=True)
            ]
            if use_dropout:
                up2_layers.append(nn.Dropout3d(0.5))
            self.up2 = nn.Sequential(*up2_layers)

            up3_layers = [
                nn.ConvTranspose3d(ngf * 2 + ngf * 2, ngf, 4, 2, 1, bias=False),  # Skip connection from down2
                norm_layer(ngf),
                nn.ReLU(inplace=True)
            ]
            if use_dropout:
                up3_layers.append(nn.Dropout3d(0.5))
            self.up3 = nn.Sequential(*up3_layers)

            self.final = nn.Sequential(
                nn.ConvTranspose3d(ngf + ngf, out_channels, 4, 2, 1, bias=False),  # Skip connection from down1
                nn.Tanh()
            )
        else:
            raise NotImplementedError(f"n_downsampling={n_downsampling} not implemented, use 3")

    def forward(self, x):
        # Encoder
        d1 = self.down1(x)  # ngf
        d2 = self.down2(d1)  # ngf * 2
        d3 = self.down3(d2)  # ngf * 4

        # Bottleneck
        bottleneck = self.bottleneck(d3)  # ngf * 8

        # Decoder with skip connections
        u1 = self.up1(bottleneck)  # ngf * 4
        u1_cat = torch.cat([u1, d3], dim=1)  # ngf * 4 + ngf * 4 = ngf * 8

        u2 = self.up2(u1_cat)  # ngf * 2
        u2_cat = torch.cat([u2, d2], dim=1)  # ngf * 2 + ngf * 2 = ngf * 4

        u3 = self.up3(u2_cat)  # ngf
        u3_cat = torch.cat([u3, d1], dim=1)  # ngf + ngf = ngf * 2

        output = self.final(u3_cat)  # out_channels

        return output


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN discriminator for Pix2Pix with configurable receptive field.
    Classifies NxN image patches as real or fake.
    RF examples (k=4 everywhere):
      n_layers=3, extra_stride1_blocks=1 -> ~70
      n_layers=3, extra_stride1_blocks=0 -> ~46
      n_layers=2, extra_stride1_blocks=1 -> ~46
      n_layers=2, extra_stride1_blocks=0 -> ~34

    Args:
        in_channels: Input channels (condition + generated/real)
        ndf: Base feature count
        n_layers: Number of stride-2 downsampling convs (>=1)
        extra_stride1_blocks: Number of stride-1 conv blocks before final output (0 or more)
        norm_layer: Normalization layer
        use_spectral_norm: Apply spectral normalization to conv layers
    """
    def __init__(self, in_channels, ndf=64, n_layers=3, extra_stride1_blocks=1,
                 norm_layer="batch", use_spectral_norm=False):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if extra_stride1_blocks < 0:
            raise ValueError("extra_stride1_blocks must be >= 0")

        norm_layer = get_norm_layer(norm_layer)

        def sn(module):
            return nn.utils.spectral_norm(module) if use_spectral_norm else module

        layers = []

        # First stride-2 block (no norm)
        layers += [
            sn(nn.Conv3d(in_channels, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        # Additional stride-2 downsamples
        nf_mult = 1
        for i in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** i, 8)
            layers += [
                sn(nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, 4, 2, 1, bias=False)),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]

        # Optional stride-1 blocks to enlarge receptive field
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        for _ in range(extra_stride1_blocks):
            layers += [
                sn(nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, 4, 1, 1, bias=False)),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            nf_mult_prev = nf_mult  # channel count stable after cap

        # Output layer (patch authenticity map)
        layers.append(sn(nn.Conv3d(ndf * nf_mult_prev, 1, 4, 1, 1)))

        self.model = nn.Sequential(*layers)
        self.receptive_field = self._compute_receptive_field()

    def _compute_receptive_field(self):
        r = 1
        j = 1
        for m in self.model:
            if isinstance(m, nn.Conv3d):
                k = m.kernel_size[0]
                s = m.stride[0]
                r = r + (k - 1) * j
                j = j * s
        return r  # cubic (r x r x r)

    def forward(self, x):
        return self.model(x)
