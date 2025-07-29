from monai.networks.layers import Norm
from monai.networks.nets import DenseNet121, resnet50, UNet, SwinUNETR
from monai.networks.nets.densenet import _Transition

from .Universal_model import Universal_model
from .pool3d import DeterministicPool3d


def build_model(model_cfg, deterministic_algorithms):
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
        # todo: add deterministic algorithms support for UNet
        return unet
    elif model_name == 'suprem_universal_unet':
        unet = Universal_model(
            in_channels=in_channels,
            out_channels=num_classes,
            encoding=model_cfg.encoding or 'word_embedding',
            embedding_mapping=model_cfg.embedding_mapping
        )
        if deterministic_algorithms:
            for name, module in unet.backbone.named_children():
                if 'down_tr' in name and hasattr(module, 'maxpool'):
                    module.maxpool = DeterministicPool3d(kernel_size=2, stride=2, padding=0, pool_type='max')
        return unet
    elif model_name == 'swinunetr':
        swin_unetr = SwinUNETR(
            spatial_dims=3,
            img_size=model_cfg.input_size,
            in_channels=in_channels,
            out_channels=num_classes,
            feature_size=model_cfg.feature_size,
            use_checkpoint=model_cfg.use_checkpoint
        )
        # todo: add deterministic algorithms support for SwinUNETR
        return swin_unetr
    else:
        raise ValueError(f"Model {model_name} not supported")
