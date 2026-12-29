# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

ROW = "C01"
PR = "14-magi2"
SITES = (
    "vllm_omni/diffusion/models/magi2/pipeline.py::_validate_base_topology",
    "vllm_omni/diffusion/models/magi2/pipeline.py::Magi2VideoPipeline.__init__",
    "vllm_omni/diffusion/models/magi2/weight_loading.py::validate_base_weights",
    "vllm_omni/diffusion/models/magi2/ear_vae.py::Magi2EarVAE.__init__",
    "vllm_omni/diffusion/models/magi2/text_encoder.py::Magi2TextEncoder.__init__",
    "vllm_omni/diffusion/models/magi2/sampler_magi2.py::sampling_grad_mode",
    "vllm_omni/diffusion/models/magi2/pipeline_magi2.py::_validate_native_topology",
    "vllm_omni/diffusion/models/magi2/pipeline_magi2.py::Magi2Pipeline.__init__",
    "vllm_omni/diffusion/models/magi2/audio_decoder.py::Magi2AudioDecoder.__init__",
    "vllm_omni/diffusion/models/magi2/turbo_vae.py::Magi2TurboVAEDecoder.__init__",
)
