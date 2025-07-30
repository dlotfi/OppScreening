import warnings
warnings.filterwarnings(
    "ignore",
    message="Num foregrounds 0,.*",
    category=UserWarning,
    module="monai.transforms.utils"
)