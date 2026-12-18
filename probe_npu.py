import torch
import torch_npu
from torch import nn
from unittest.mock import patch
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from vllm_omni.diffusion.offloader.sequential_backend import SequentialOffloadHook

@torch.inference_mode()
def check():
    device = torch.device('npu:0')
    torch.npu.set_device(device)
    p = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(p)
    p.device = device
    e = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    e.device_target = device
    e.vision = nn.Module()
    e.vision.patch_embed = nn.Linear(2048, 2048, dtype=torch.bfloat16)
    e.vision.blocks = nn.ModuleList([])
    e.text_model = nn.Module()
    e.text_model.embed_tokens = nn.Embedding(8, 2048, dtype=torch.bfloat16)
    e.text_model.layers = nn.ModuleList([])
    e.text_model.block_offloader = None
    p.text_encoder = e
    p.transformer, p.video_vae, p.audio_vae = [nn.Linear(2, 2) for _ in range(3)]
    p._encoder_weight_transfer = True
    p.enable_omni_model_cpu_offload(device=device, pin_memory=True, use_hsdp=False)
    stager = SequentialOffloadHook._module_stager(e)
    cache = stager.cache_retention
    ptr = e.vision.patch_embed.weight.data_ptr()
    error = RuntimeError("injected encoder failure")
    def encode(ids, **kwargs):
        assert e.vision.patch_embed.weight.device == device
        out = e.vision.patch_embed(e.text_model.embed_tokens(ids))
        if fail:
            raise error
        return out
    ids = torch.arange(4, device=device)
    with patch.object(e, 'encode_ids', side_effect=encode), patch.object(cache, 'release_if_needed', wraps=cache.release_if_needed) as spy:
        for fail in (True, False):
            try:
                out = p._encode_text_hidden(ids, {})
            except RuntimeError as exc:
                assert fail and exc is error
            else:
                assert not fail and torch.isfinite(out).all().item()
            assert not stager.loaded and e.vision.patch_embed.weight.device.type == "cpu"
            assert e.vision.patch_embed.weight.data_ptr() == ptr
            print("injected_failure", fail, "cache", spy.call_args, "cpu_master_restored", True, flush=True)
            spy.assert_called_once_with(force=fail)
            spy.reset_mock()
    p.disable_omni_model_cpu_offload()
    print('PASS')
check()
