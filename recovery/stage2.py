import torch,torch_npu,time
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
torch.npu.set_device(0)
s=torch.npu.current_stream()
torch.npu._subscribe_report(s)
def delay(*args): time.sleep(5)
for method in ['offload','load']:
    layer=torch.nn.Linear(16,16,bias=False)
    orig=layer.weight.detach().clone()
    stage=PinnedModuleStager(layer,torch.device('npu:0'))
    stage.load()
    ptr=layer.weight.data_ptr()
    torch.npu.synchronize()
    torch.npu._launch_host_func(s,delay,None)
    t=time.monotonic()
    try:
        stage.offload()
    except RuntimeError as exc:
        print('fault',method,time.monotonic()-t,str(exc)[:240],flush=True)
        assert 'timeout' in str(exc).lower() or '507046' in str(exc)
        assert stage.loaded and stage._offload_pending and stage._device_storages
        assert layer.weight.data_ptr()==ptr and layer.weight.device.type=='npu'
    else: raise AssertionError('No synchronization error')
    time.sleep(5.1)
    getattr(stage,method)()
    if method=='load':
        assert stage.loaded and not stage._offload_pending and torch.equal(layer.weight.cpu(),orig)
        stage.offload()
    assert not stage.loaded and not stage._offload_pending and not stage._device_storages
    assert layer.weight.device.type=='cpu' and torch.equal(layer.weight,orig)
    print('recovered',method,flush=True)
torch.npu._unsubscribe_report(s)
