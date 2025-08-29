def get_dataset_categories(cfg, binary_category: bool):
    return {
        "CLS": ["Normal", "Pancreas Cancer"] if binary_category else cfg.dataset.categories,
        "SEG": ["Background", "Pancreas Lesion"] if binary_category else cfg.dataset.categories
    }