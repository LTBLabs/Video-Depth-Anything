# Copyright (2025) Bytedance Ltd. and/or its affiliates 

# Licensed under the Apache License, Version 2.0 (the "License"); 
# you may not use this file except in compliance with the License. 
# You may obtain a copy of the License at 

#     http://www.apache.org/licenses/LICENSE-2.0 

# Unless required by applicable law or agreed to in writing, software 
# distributed under the License is distributed on an "AS IS" BASIS, 
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. 
# See the License for the specific language governing permissions and 
# limitations under the License. 
import torch
import torch.nn.functional as F
import torch.nn as nn
from .dpt import DPTHead
from .motion_module.motion_module import TemporalModule


def _show_vram(device, name=""):
    max_vram_mb = int(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    vram_mb = int(torch.cuda.memory_allocated(device) / (1024 * 1024))
    print(f"[{name}] VRAM Max: {max_vram_mb}MB, Usage: {vram_mb}MB")


class DPTHeadTemporal(DPTHead):
    def __init__(self, 
        in_channels, 
        features=256, 
        use_bn=False, 
        out_channels=[256, 512, 1024, 1024], 
        use_clstoken=False,
        num_frames=32,
        pe='ape'
    ):
        super().__init__(in_channels, features, use_bn, out_channels, use_clstoken)

        assert num_frames > 0
        motion_module_kwargs = dict(num_attention_heads                = 8,
                                    num_transformer_block              = 1,
                                    num_attention_blocks               = 2,
                                    temporal_max_len                   = num_frames,
                                    zero_initialize                    = True,
                                    pos_embedding_type                 = pe)

        self.motion_modules = nn.ModuleList([
            TemporalModule(in_channels=out_channels[2], 
                           **motion_module_kwargs),
            TemporalModule(in_channels=out_channels[3],
                           **motion_module_kwargs),
            TemporalModule(in_channels=features,
                           **motion_module_kwargs),
            TemporalModule(in_channels=features,
                           **motion_module_kwargs)
        ])

    # Pixel budget per micro-batch for the full-resolution part of the head (refinenet2/1 + output convs).
    # 4.2M px ~= 2 frames at 1078x1918 or 8 frames at 518x924.
    micro_batch_pixels = 1078 * 1918 * 2

    def _project(self, out_features, i, patch_h, patch_w, start=None, end=None):
        x = out_features[i]
        if self.use_clstoken:
            x, cls_token = x[0][start:end], x[1][start:end]
            readout = cls_token.unsqueeze(1).expand_as(x)
            x = self.readout_projects[i](torch.cat((x, readout), -1))
        else:
            x = x[0][start:end]
        x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w)).contiguous()
        x = self.projects[i](x)
        return self.resize_layers[i](x)

    def _temporal(self, idx, x, B, T, cache, return_hidden_state_list):
        x, h = self.motion_modules[idx](x.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4), None, None, cache,
                                        return_hidden_state_list=return_hidden_state_list)
        return x.permute(0, 2, 1, 3, 4).flatten(0, 1), h

    def forward(self, out_features, patch_h, patch_w, frame_length, micro_batch_size=None,
                cached_hidden_state_list=None, return_hidden_state_list=True):
        batch_size = out_features[0][0].shape[0]
        B, T = batch_size // frame_length, frame_length
        if cached_hidden_state_list is not None:
            N = len(cached_hidden_state_list) // len(self.motion_modules)
        else:
            N = 0
        caches = [cached_hidden_state_list[k * N:(k + 1) * N] if N else None for k in range(len(self.motion_modules))]

        # Low-resolution, temporally-mixed branch (needs all T frames at once).
        layer_3 = self._project(out_features, 2, patch_h, patch_w)
        layer_3, h0 = self._temporal(0, layer_3, B, T, caches[0], return_hidden_state_list)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        del layer_3

        layer_4 = self._project(out_features, 3, patch_h, patch_w)
        layer_4, h1 = self._temporal(1, layer_4, B, T, caches[1], return_hidden_state_list)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        del layer_4

        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn
        path_4, h2 = self._temporal(2, path_4, B, T, caches[2], return_hidden_state_list)
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=(patch_h * 2, patch_w * 2))
        del path_4, layer_3_rn
        path_3, h3 = self._temporal(3, path_3, B, T, caches[3], return_hidden_state_list)

        # High-resolution, per-frame branch: layers 1/2 are projected lazily per micro-batch so the
        # 4x / 8x upsampled feature maps never exist for the whole window at once.
        out_h, out_w = int(patch_h * 14), int(patch_w * 14)
        if micro_batch_size is None:
            micro_batch_size = max(1, self.micro_batch_pixels // (out_h * out_w))
        output = None
        for i in range(0, batch_size, micro_batch_size):
            j = min(i + micro_batch_size, batch_size)
            layer_2_rn = self.scratch.layer2_rn(self._project(out_features, 1, patch_h, patch_w, i, j))
            path_2 = self.scratch.refinenet2(path_3[i:j], layer_2_rn, size=(patch_h * 4, patch_w * 4))
            del layer_2_rn
            layer_1_rn = self.scratch.layer1_rn(self._project(out_features, 0, patch_h, patch_w, i, j))
            path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
            del path_2, layer_1_rn
            out = self.scratch.output_conv1(path_1)
            del path_1
            out = F.interpolate(out, (out_h, out_w), mode="bilinear", align_corners=True)
            ori_type = out.dtype
            if torch.is_autocast_enabled(out.device.type):
                with torch.autocast(device_type=out.device.type, enabled=False):
                    out = self.scratch.output_conv2(out.float())
            else:
                out = self.scratch.output_conv2(out)
            if output is None:
                output = torch.empty((batch_size, *out.shape[1:]), dtype=ori_type, device=out.device)
            output[i:j] = out
            del out

        return output, h0 + h1 + h2 + h3
