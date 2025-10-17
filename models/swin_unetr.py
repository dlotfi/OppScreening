from monai.networks.nets import SwinUNETR as MONAI_SwinUNETR


class SwinUNETR(MONAI_SwinUNETR):
    def __init__(self, *args, **kwargs):
        self.out_mapping = kwargs.pop('out_mapping', None)
        super().__init__(*args, **kwargs)

    def load_weights(self, weights, logger=None):
        if logger is None:
            import builtins
            logger = type('PrintLogger', (), {'info': builtins.print, 'warn': builtins.print})()
        model_dict_to_load = weights["state_dict"] if "state_dict" in weights else weights["net"]

        current_model_dict = self.state_dict()
        store_dict = {}
        for key, value_to_load in model_dict_to_load.items():
            processed_key = key.replace("module.", "")

            # Special handling for output layer weights with out_mapping
            if processed_key == "out.conv.conv.weight" and self.out_mapping is not None:
                loaded_weight = value_to_load
                target_weight = current_model_dict[processed_key].clone()
                unpopulated_indices = set(range(target_weight.shape[0]))
                mapped_indices = set()

                for i, src_idx in enumerate(self.out_mapping):
                    if src_idx == -1:
                        continue  # Skip if the mapping is -1
                    unpopulated_indices.discard(i)
                    target_weight[i] = loaded_weight[src_idx]
                    mapped_indices.add(f"{src_idx} -> {i}")

                if len(mapped_indices) > 0:
                    logger.info(f"Mapped indices in out.conv.conv.weight: {mapped_indices}")
                if len(unpopulated_indices) > 0:
                    logger.info(f"Unmapped indices in out.conv.conv.weight: {unpopulated_indices}")
                store_dict[processed_key] = target_weight

            # Special handling for output layer bias with out_mapping
            elif processed_key == "out.conv.conv.bias" and self.out_mapping is not None:
                loaded_bias = value_to_load
                target_bias = current_model_dict[processed_key].clone()
                unpopulated_indices = set(range(target_bias.shape[0]))
                mapped_indices = set()

                for i, src_idx in enumerate(self.out_mapping):
                    if src_idx == -1:
                        continue  # Skip if the mapping is -1
                    unpopulated_indices.discard(i)
                    target_bias[i] = loaded_bias[src_idx]
                    mapped_indices.add(f"{src_idx} -> {i}")

                if len(mapped_indices) > 0:
                    logger.info(f"Mapped indices in out.conv.conv.bias: {mapped_indices}")
                if len(unpopulated_indices) > 0:
                    logger.info(f"Unmapped indices in out.conv.conv.bias: {unpopulated_indices}")
                store_dict[processed_key] = target_bias

            elif processed_key in current_model_dict:
                value_in_model = current_model_dict[processed_key]
                if value_to_load.shape == value_in_model.shape:
                    store_dict[processed_key] = value_to_load
                else:
                    logger.warn(f"'{processed_key}' was skipped as its size {value_to_load.shape} "
                                f"did not match model size {value_in_model.shape}.")
            else:
                logger.warn(f"'{processed_key}' was skipped as it's not found in the current model.")

        self.load_state_dict(store_dict, strict=False)
