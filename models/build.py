from monai.networks.layers import Norm
from monai.networks.nets import DenseNet121, resnet50, UNet
from monai.networks.nets.densenet import _Transition

from utils import Config
from .Unet import UNet3D
from .Universal_model import Universal_model
from .pix2pix import UNetGenerator, PatchGANDiscriminator
from .pool3d import DeterministicPool3d
from .swin_unetr import SwinUNETR


def build_model(model_cfg, deterministic_algorithms):
    model_cfg = Config(model_cfg)
    in_channels = model_cfg.in_channels or 1
    model_name = model_cfg.name.lower()
    num_classes = model_cfg.num_classes
    if model_name == 'densenet121':
        densenet = DenseNet121(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes
        )
        if deterministic_algorithms:
            densenet.features.pool0 = DeterministicPool3d(kernel_size=3, stride=2, padding=1, pool_type='max')
            for name, module in densenet.features.named_children():
                if isinstance(module, _Transition):
                    module.pool = DeterministicPool3d(kernel_size=2, stride=2, padding=0, pool_type='avg')
        return densenet
    elif model_name == 'resnet50':
        resnet = resnet50(
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=num_classes
        )
        if deterministic_algorithms:
            resnet.maxpool = DeterministicPool3d(
                kernel_size=resnet.maxpool.kernel_size,
                stride=resnet.maxpool.stride,
                padding=resnet.maxpool.padding,
                pool_type='max'
            )
        return resnet
    elif model_name == 'unet':
        unet = UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes,
            channels=model_cfg.channels,
            strides=model_cfg.strides,
            num_res_units=model_cfg.num_res_units,
            norm=Norm.BATCH
        )
        # todo: check deterministic algorithms support for UNet
        return unet
    elif model_name == 'unet3d':
        unet = UNet3D(
            in_channels=in_channels,
            out_channels=num_classes
        )
        # todo: check deterministic algorithms support for UNet3D
        return unet
    elif model_name == 'suprem_universal_unet':
        unet = Universal_model(
            in_channels=in_channels,
            out_channels=num_classes,
            encoding=model_cfg.encoding or 'word_embedding',
            embedding_mapping=model_cfg.embedding_mapping,
            backbone='unet'
        )
        if deterministic_algorithms:
            for name, module in unet.backbone.named_children():
                if 'down_tr' in name and hasattr(module, 'maxpool'):
                    module.maxpool = DeterministicPool3d(kernel_size=2, stride=2, padding=0, pool_type='max')
        return unet
    elif model_name == 'suprem_universal_swinunetr':
        swin_unetr = Universal_model(
            in_channels=in_channels,
            out_channels=num_classes,
            encoding=model_cfg.encoding or 'word_embedding',
            embedding_mapping=model_cfg.embedding_mapping,
            backbone='swinunetr',
            img_size=model_cfg.input_size
        )
        # todo: check deterministic algorithms support for SuPreM-SwinUNETR
        return swin_unetr
    elif model_name == 'swinunetr':
        swin_unetr = SwinUNETR(
            img_size=model_cfg.input_size,
            in_channels=in_channels,
            out_channels=num_classes,
            feature_size=model_cfg.feature_size,
            use_checkpoint=bool(model_cfg.use_checkpoint),
            use_v2=bool(model_cfg.use_v2),
            out_mapping=model_cfg.out_mapping
        )
        # todo: check deterministic algorithms support for SwinUNETR
        return swin_unetr
    elif model_name == 'pix2pix_unet':
        generator = UNetGenerator(
            in_channels=in_channels,
            out_channels=model_cfg.out_channels,
            ngf=model_cfg.ngf or 64,
            norm_layer=model_cfg.norm_layer,
            use_dropout=model_cfg.use_dropout or False,
            n_downsampling=model_cfg.n_downsampling or 6,
            upsample_type=model_cfg.upsample_type or 'deconvolution',
            last_activation=model_cfg.last_activation or 'tanh'
        )
        # todo: check deterministic algorithms support for UNetGenerator
        return generator
    elif model_name == 'patchgan_discriminator':
        discriminator = PatchGANDiscriminator(
            in_channels=in_channels,
            ndf=model_cfg.ndf or 64,
            n_layers=model_cfg.n_layers or 3,
            extra_stride1_blocks=model_cfg.extra_stride1_blocks or 0,
            norm_layer=model_cfg.norm_layer,
            use_spectral_norm=model_cfg.use_spectral_norm or False,
        )
        # todo: check deterministic algorithms support for PatchGANDiscriminator
        return discriminator
    else:
        raise ValueError(f"Model {model_name} not supported")
