import functools

import torch
import torch.nn as nn


###########################################################
#                    Helper Functions                     #
###########################################################

def get_norm_layer(norm_type="batch"):
    """
    Return a normalization layer.
    For BatchNorm, we use learnable affine parameters and track running statistics.
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.
    """
    if norm_type is None or norm_type == "none":
        norm_layer = lambda x: nn.Identity()
    elif norm_type == "batch":
        norm_layer = functools.partial(nn.BatchNorm3d, affine=True, track_running_stats=True)
    elif norm_type == "instance":
        norm_layer = functools.partial(nn.InstanceNorm3d, affine=False, track_running_stats=False)
    else:
        raise ValueError(f"'{norm_type}' normalization layer is not supported.")
    return norm_layer

def init_weights(net, init_type='normal', init_gain=0.02):
    """
    Initialize network weights.
    Parameters:
        net (network)       -- network to be initialized
        init_type (str)     -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)   -- scaling factor for normal, xavier and orthogonal.
    """
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f'initialization method [{init_type}] is not implemented')
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm3d') != -1:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)

###########################################################
#                    UNet Generator 3D                    #
###########################################################

class LinearAdditiveUpsample(nn.Module):
    """
    Trilinear Additive Upsample to avoid checkerboard patterns.
    From: https://doi.org/10.1007/s11263-019-01170-8

    Args:
        scale_factor (int): the factor for the upsampling operation
        n_splits (float): the channel reduction factor
    """

    def __init__(self, scale_factor=2, n_splits=4):
        super().__init__()
        self.scale_factor = scale_factor
        self.n_splits = n_splits

    def forward(self, x):
        n_channels = x.shape[1]
        if self.n_splits <= 0 or n_channels % self.n_splits != 0:
            raise ValueError("Number of channels must be divisible by n_splits.")

        resized = nn.functional.interpolate(x, scale_factor=self.scale_factor, mode='trilinear', align_corners=False)

        # Channels to split into. Each split will have n_channels // n_splits channels.
        split_size = n_channels // self.n_splits
        splits = torch.split(resized, split_size, dim=1)

        # Stack along a new dimension and sum to combine them
        stacked = torch.stack(splits, dim=1)
        return torch.sum(stacked, dim=1)


class UNetSkipConnectionBlock(nn.Module):
    """
    Defines the U-Net submodule with skip connection.
    This is a recursive module.
    """
    def __init__(self, outer_nc, inner_nc, in_channels=None, submodule=None,
                 outermost=False, innermost=False, norm_layer='batch', use_dropout=False,
                 upsample_type='deconvolution', n_splits=4, last_activation='tanh'):
        super().__init__()
        self.outermost = outermost
        use_bias = norm_layer == 'instance'
        norm_layer_cls = get_norm_layer(norm_layer)
        if in_channels is None:
            in_channels = outer_nc

        downconv = nn.Conv3d(in_channels, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer_cls(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer_cls(outer_nc)

        if outermost:
            up = self._build_upsample_layer(inner_nc * 2, outer_nc, upsample_type, use_bias, n_splits)
            act = self._build_activation(last_activation)
            down = [downconv]
            model = down + [submodule] + [uprelu] + up + [act]
        elif innermost:
            up = self._build_upsample_layer(inner_nc, outer_nc, upsample_type, use_bias, n_splits)
            down = [downrelu, downconv]
            model = down + [uprelu] + up + [upnorm]
        else:
            up = self._build_upsample_layer(inner_nc * 2, outer_nc, upsample_type, use_bias, n_splits)
            down = [downrelu, downconv, downnorm]
            model_parts = down + [submodule] + [uprelu] + up + [upnorm]
            if use_dropout:
                model_parts.append(nn.Dropout(0.5))
            model = model_parts

        self.model = nn.Sequential(*model)

    @staticmethod
    def _build_activation(activation_name):
        if activation_name is None or activation_name == 'none' or activation_name == 'identity':
            return nn.Identity()
        if activation_name == 'tanh':
            return nn.Tanh()
        if activation_name == 'sigmoid':
            return nn.Sigmoid()
        raise ValueError(f"Unsupported activation: {activation_name}")

    def _build_upsample_layer(self, in_c, out_c, upsample_type, use_bias, n_splits):
        if upsample_type == 'deconvolution':
            return [nn.ConvTranspose3d(in_c, out_c, kernel_size=4, stride=2, padding=1, bias=use_bias)]
        elif upsample_type == 'linear_additive':
            return [
                LinearAdditiveUpsample(scale_factor=2, n_splits=n_splits),
                nn.Conv3d(in_c // n_splits, out_c, kernel_size=3, stride=1, padding=1, bias=use_bias)
            ]
        else:
            raise NotImplementedError(f"Upsample type '{upsample_type}' not implemented.")

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            # Add skip connection
            return torch.cat([x, self.model(x)], 1)


class UNetGenerator(nn.Module):
    """
    A U-Net based generator for Pix2Pix built with recursive skip connection blocks.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        n_downsampling: Number of downsampling layers in the U-Net.
        ngf: Number of generator filters in the first conv layer.
        norm_layer: Normalization layer type.
        use_dropout: Whether to use dropout in the decoder.
        upsample_type: Type of upsampling operation ('deconvolution' or 'trilinear').
        n_splits: Number of splits for additive upsampling (if used).
        init_type: Weight initialization method.
        init_gain: Scaling factor for weight initialization.
    """

    def __init__(self, in_channels, out_channels, n_downsampling=6, ngf=64,
                 norm_layer="batch", use_dropout=False, upsample_type='deconvolution', n_splits=4,
                 init_type='normal', init_gain=0.02, last_activation='tanh'):
        super().__init__()

        # Build U-Net recursively
        unet_block = UNetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=None, norm_layer=norm_layer,
                                             innermost=True, upsample_type=upsample_type, n_splits=n_splits)
        for _ in range(n_downsampling - 5):
            unet_block = UNetSkipConnectionBlock(ngf * 8, ngf * 8, submodule=unet_block, norm_layer=norm_layer,
                                                 use_dropout=use_dropout, upsample_type=upsample_type,
                                                 n_splits=n_splits)

        unet_block = UNetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=unet_block, norm_layer=norm_layer,
                                             upsample_type=upsample_type, n_splits=n_splits)
        unet_block = UNetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=unet_block, norm_layer=norm_layer,
                                             upsample_type=upsample_type, n_splits=n_splits)
        unet_block = UNetSkipConnectionBlock(ngf, ngf * 2, submodule=unet_block, norm_layer=norm_layer,
                                             upsample_type=upsample_type, n_splits=n_splits)
        self.model = UNetSkipConnectionBlock(out_channels, ngf, in_channels=in_channels, submodule=unet_block,
                                             outermost=True, norm_layer=norm_layer, upsample_type=upsample_type,
                                             n_splits=n_splits, last_activation=last_activation)

        init_weights(self, init_type, init_gain)

    def forward(self, input):
        return self.model(input)

###########################################################
#                PatchGAN Discriminator 3D                #
###########################################################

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
        norm_layer: Normalization layer. Consider InstanceNorm instead of BatchNorm if batch size is small (≤2).
        use_spectral_norm: Apply spectral normalization to conv layers for more stable training.
        init_type: Weight initialization method.
        init_gain: Scaling factor for weight initialization.
    """

    def __init__(self, in_channels, ndf=64, n_layers=3, extra_stride1_blocks=0,
                 norm_layer="batch", use_spectral_norm=False,
                 init_type='normal', init_gain=0.02):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if extra_stride1_blocks < 0:
            raise ValueError("extra_stride1_blocks must be >= 0")

        use_bias = norm_layer == 'instance'
        norm_layer_cls = get_norm_layer(norm_layer)

        def sn(module):
            return nn.utils.spectral_norm(module) if use_spectral_norm else module

        kw = 4
        padw = 1
        layers = [
            sn(nn.Conv3d(in_channels, ndf, kernel_size=kw, stride=2, padding=padw)),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                sn(nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias)),
                norm_layer_cls(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        for _ in range(extra_stride1_blocks):
            layers += [
                sn(nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias)),
                norm_layer_cls(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]
            nf_mult_prev = nf_mult

        layers += [sn(nn.Conv3d(ndf * nf_mult_prev, 1, kernel_size=kw, stride=1, padding=padw))]

        self.model = nn.Sequential(*layers)
        self.receptive_field = self._compute_receptive_field()
        print(f"PatchGAN Discriminator Receptive Field: "
              f"{self.receptive_field}x{self.receptive_field}x{self.receptive_field}")

        init_weights(self, init_type, init_gain)

    def _compute_receptive_field(self):
        """Computes the receptive field size of the discriminator."""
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
