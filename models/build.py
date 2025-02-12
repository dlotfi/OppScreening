from monai.networks.nets import DenseNet121, resnet50


def build_model(model_cfg):
    in_channels = 1
    model_name = model_cfg.name.lower()
    num_classes = model_cfg.num_classes
    if model_name == 'densenet121':
        DenseNet121(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=num_classes
        )
    elif model_name == 'resnet50':
        return resnet50(
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=num_classes
        )
    else:
        raise ValueError(f"Model {model_cfg.name} not supported")
