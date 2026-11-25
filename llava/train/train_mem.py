# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# This file is modified from https://github.com/haotian-liu/LLaVA/


from unittest import mock

from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead

from llava.train.train import train
from llava.train.transformer_normalize_monkey_patch import patched_normalize


def __len__(self):
    return len(self.batch_sampler)


def __iter__(self):
    return self.batch_sampler.__iter__()


def skip_unused_siglip_pooling_head(self, hidden_state):
    """Bypass SigLIP's unused pooler during NaVILA ZeRO-3 training.

    NaVILA consumes a selected hidden-state layer rather than pooler_output.
    DeepSpeed 0.9.5 fails to broadcast the pooler's standalone `probe`
    parameter correctly and then raises SIGFPE in the pooler MLP forward.
    Keeping the module intact but bypassing only its forward preserves the
    checkpoint state dict and inference compatibility.
    """
    return hidden_state[:, 0]


if __name__ == "__main__":
    with (
        mock.patch.object(
            SiglipMultiheadAttentionPoolingHead,
            "forward",
            new=skip_unused_siglip_pooling_head,
        ),
        mock.patch("transformers.image_processing_utils.normalize", new=patched_normalize),
        mock.patch("accelerate.data_loader.BatchSamplerShard.__len__", new=__len__),
        mock.patch("accelerate.data_loader.BatchSamplerShard.__iter__", new=__iter__),
    ):
        train()
