from easydict import EasyDict

config = EasyDict({
    "seed": 42,
    "deterministic_algorithms": True,
    "run_dir": None,
    "dataset": {
        "name": "Shenzhen_Hospital",
        "data_dir": "datasets/Shenzhen_Hospital",
        "metadata_path": "datasets/Shenzhen_Hospital/metadata.csv",
        "num_classes": 7,
    },
    "model": {
        "name": "ResNet50",
        "deep_supervision": False,
        "weights_path": "weights/resnet_50_23dataset.pth",
        "input_size": (48, 48, 48),
    },
    "preprocess": {
        "spacing": (0.8, 0.8, 0.8),
        "orientation": "LPS",
    },
    "train": {
        "loss": {
            "name": "CrossEntropy",
        },
        "optimizer": {
            "name": "Adam",
            "lr": 1e-4,
            "weight_decay": 1e-5,
        },
        "scheduler": {
            "name": "PolyLR",
        },
        "max_epochs": 100,
        "log_freq": None,  # log every epoch
        "batch_size": 32,
        "num_workers": 8,
        "cache_rate": 1.0,
        "patch_size": (48, 48, 48),
        "patch_fg_threshold": 0.01,
        "patch_per_sample": 32,
        "pos_ratio": 0.75,
        "resume_path": None,
    },
    "eval": {
        "batch_size": 1,  # As the size of CTs are different, this batch size must be 1
        "num_workers": 8,
        "cache_rate": 1.0,
        "sw_patch_size": (48, 48, 48),
        "sw_patch_fg_threshold": 0.01,
        "sw_batch_size": 1024,
        "sw_overlap": 0.25,
    }
})
