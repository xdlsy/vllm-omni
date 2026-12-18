import pytest
@pytest.fixture(autouse=True)
def cpu_backend(request,monkeypatch):
    if request.node.name.startswith("test_transformer_ctor_persistent_decode"):
        from vllm_omni.platforms import current_omni_platform
        monkeypatch.setattr(current_omni_platform,"resolve_diffusion_attn_backend",lambda **kw: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend")
