import torch
import torch.nn as nn
import torch.nn.functional as F

from .Unet import UNet3D
from .swin_unetr import SwinUNETR


class Universal_model(nn.Module):
    def __init__(
        self, out_channels, in_channels=1,
            encoding = 'rand_embedding', embedding_mapping=None,
            backbone='unet', img_size=None):
        # encoding: rand_embedding or word_embedding
        super().__init__()

        if backbone == 'swinunetr':
            self.backbone = SwinUNETR(
                img_size=img_size,
                in_channels=in_channels,
                out_channels=out_channels,
                feature_size=48,
                drop_rate=0.0,
                attn_drop_rate=0.0,
                dropout_path_rate=0.0,
                use_checkpoint=False,
                feats_output = True
            )
            self.precls_conv = nn.Sequential(
                nn.GroupNorm(16, 48),
                nn.ReLU(inplace=False),
                nn.Conv3d(48, 8, kernel_size=1)
            )
            self.GAP = nn.Sequential(
                nn.GroupNorm(16, 768),
                nn.ReLU(inplace=False),
                torch.nn.AdaptiveAvgPool3d((1,1,1)),
                nn.Conv3d(768, 256, kernel_size=1, stride=1, padding=0)
            )
        elif backbone == 'unet':
            self.backbone = UNet3D(in_channels=in_channels, feats_output=True)
            self.precls_conv = nn.Sequential(
                nn.GroupNorm(16, 64),
                nn.ReLU(inplace=False),
                nn.Conv3d(64, 8, kernel_size=1)
            )
            self.GAP = nn.Sequential(
                nn.GroupNorm(16, 512),
                nn.ReLU(inplace=False),
                torch.nn.AdaptiveAvgPool3d((1, 1, 1)),
                nn.Conv3d(512, 256, kernel_size=1, stride=1, padding=0)
            )
        else:
            raise Exception('{} backbone is not implemented in current version'.format(backbone))

        self.encoding = encoding

        weight_nums, bias_nums = [], []
        weight_nums.append(8*8)
        weight_nums.append(8*8)
        weight_nums.append(8*1)
        bias_nums.append(8)
        bias_nums.append(8)
        bias_nums.append(1)
        self.weight_nums = weight_nums
        self.bias_nums = bias_nums
        self.controller = nn.Conv3d(256+256, sum(weight_nums+bias_nums), kernel_size=1, stride=1, padding=0)
        self.embedding_mapping = embedding_mapping
        if self.encoding == 'rand_embedding':
            self.organ_embedding = nn.Embedding(out_channels, 256)
        elif self.encoding == 'word_embedding':
            self.register_buffer('organ_embedding', torch.randn(out_channels, 512))
            self.text_to_vision = nn.Linear(512, 256)
        self.class_num = out_channels

    def load_weights(self, weights, logger=None):
        if logger is None:
            import builtins
            logger = type('PrintLogger', (), {'info': builtins.print, 'warn': builtins.print})()
        model_dict_to_load = weights["state_dict"] if "state_dict" in weights else weights["net"]
        current_model_dict = self.state_dict()
        store_dict = {}
        for key, value_to_load in model_dict_to_load.items():
            processed_key = key.replace("module.", "")
            # Special handling for organ_embedding with embedding_mapping
            if processed_key == "organ_embedding" and self.embedding_mapping is not None:
                loaded_embedding = value_to_load
                target_embedding = current_model_dict[processed_key].clone()
                unpopulated_indices = set(range(target_embedding.shape[0]))
                mapped_indices = set()
                for i, src_idx in enumerate(self.embedding_mapping):
                    if src_idx == -1:
                        continue  # Skip if the mapping is -1
                    unpopulated_indices.discard(i)
                    target_embedding[i] = loaded_embedding[src_idx]
                    mapped_indices.add(f"{src_idx} -> {i}")
                if len(mapped_indices) > 0:
                    logger.info(f"Mapped indices in organ_embedding: {mapped_indices}")
                if len(unpopulated_indices) > 0:
                    logger.info(f"Unmapped indices in organ_embedding: {unpopulated_indices}")
                store_dict[processed_key] = target_embedding
            elif processed_key in current_model_dict:
                value_in_model = current_model_dict[processed_key]
                if value_to_load.shape == value_in_model.shape:
                    store_dict[processed_key] = value_to_load
                elif processed_key == "backbone.down_tr64.ops.0.conv1.weight" and \
                     value_to_load.shape[1] == 1 and value_in_model.shape[1] > 1:
                    logger.info(f"Repeating weights for {processed_key} from {value_to_load.shape} to {value_in_model.shape}")
                    store_dict[processed_key] = value_to_load.repeat(1, value_in_model.shape[1], 1, 1, 1)
                else:
                    logger.warn(f"'{processed_key}' was skipped as its size {value_to_load.shape} "
                                f"did not match model size {value_in_model.shape}.")
            else:
                logger.warn(f"'{processed_key}' was skipped as it's not found in the current model.")
        self.load_state_dict(store_dict, strict=False)

    def encoding_task(self, task_id):
        N = task_id.shape[0]
        task_encoding = torch.zeros(size=(N, 7))
        for i in range(N):
            task_encoding[i, task_id[i]]=1
        return task_encoding.cuda()

    def parse_dynamic_params(self, params, channels, weight_nums, bias_nums):
        assert params.dim() == 2
        assert len(weight_nums) == len(bias_nums)
        assert params.size(1) == sum(weight_nums) + sum(bias_nums)

        num_insts = params.size(0)
        num_layers = len(weight_nums)

        params_splits = list(torch.split_with_sizes(
            params, weight_nums + bias_nums, dim=1
        ))

        weight_splits = params_splits[:num_layers]
        bias_splits = params_splits[num_layers:]

        for l in range(num_layers):
            if l < num_layers - 1:
                weight_splits[l] = weight_splits[l].reshape(num_insts * channels, -1, 1, 1, 1)
                bias_splits[l] = bias_splits[l].reshape(num_insts * channels)
            else:
                weight_splits[l] = weight_splits[l].reshape(num_insts * 1, -1, 1, 1, 1)
                bias_splits[l] = bias_splits[l].reshape(num_insts * 1)
            # print(weight_splits[l].shape, bias_splits[l].shape)

        return weight_splits, bias_splits

    def heads_forward(self, features, weights, biases, num_insts):
        assert features.dim() == 5
        n_layers = len(weights)
        x = features
        for i, (w, b) in enumerate(zip(weights, biases)):
            # print(i, x.shape, w.shape)
            x = F.conv3d(
                x, w, bias=b,
                stride=1, padding=0,
                groups=num_insts
            )
            if i < n_layers - 1:
                x = F.relu(x)
        return x

    def forward(self, x_in, return_features=False):
        dec4, feat_out = self.backbone(x_in)

        if self.encoding == 'rand_embedding':
            task_encoding = self.organ_embedding.weight.unsqueeze(2).unsqueeze(2).unsqueeze(2)
        elif self.encoding == 'word_embedding':
            task_encoding = F.relu(self.text_to_vision(self.organ_embedding))
            task_encoding = task_encoding.unsqueeze(2).unsqueeze(2).unsqueeze(2)
        # task_encoding torch.Size([31, 256, 1, 1, 1])
        x_feat = self.GAP(dec4)
        b = x_feat.shape[0]
        logits_array = []
        for i in range(b):
            x_cond = torch.cat([x_feat[i].unsqueeze(0).repeat(self.class_num,1,1,1,1), task_encoding], 1)
            params = self.controller(x_cond)
            params.squeeze_(-1).squeeze_(-1).squeeze_(-1)
            
            head_inputs = self.precls_conv(feat_out[i].unsqueeze(0))
            head_inputs = head_inputs.repeat(self.class_num,1,1,1,1)
            N, _, D, H, W = head_inputs.size()
            head_inputs = head_inputs.reshape(1, -1, D, H, W)
            # print(head_inputs.shape, params.shape)
            weights, biases = self.parse_dynamic_params(params, 8, self.weight_nums, self.bias_nums)

            logits = self.heads_forward(head_inputs, weights, biases, N)
            logits_array.append(logits.reshape(1, -1, D, H, W))
        
        out = torch.cat(logits_array,dim=0)
        # print(out.shape)
        if return_features:
            return out, feat_out
        return out