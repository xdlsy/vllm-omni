import torch,time,os,json,hashlib
from pathlib import Path
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager,BoundedAllocatorCache
orders=['ABDC','BCAD','CDBA','DACB']
seq=''.join(orders*2)
def run(p,ids,kw,rank):
    d=Path(os.environ['H3_PEAK_DIR'])
    f=d/f'micro{rank}.jsonl'
    e=p.text_encoder
    def now():
        torch.npu.synchronize()
        return time.perf_counter()*1000
    def select(c):
        s=e._lab_stagers[c in 'BD']
        assert not s.loaded and not s._device_storages
        e.pack_non_block_weights=c in 'BD'
        e._omni_non_block_stager=s
        e.set_omni_component_cache(e._lab_cache if c in 'CD' else None)
        s._restore_masters()
        assert len(s._groups)==(5 if c in 'BD' else 28)
        assert (s.cache_retention is not None)==(c in 'CD')
        return s
    def measure(c,kind,i):
        s=e._omni_non_block_stager
        t=now()
        y=p._encode_text_hidden(ids,kw)
        ms=now()-t
        sha=hashlib.sha256(y.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        with f.open('a') as h:print(json.dumps(dict(arm=c,kind=kind,i=i,ms=ms,sha=sha,groups=len(s._groups),cache=s.cache_retention is not None,allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved())),file=h)
        return y
    if not hasattr(e,'_lab_stagers'):
        e._lab_cache=BoundedAllocatorCache(e.device_target)
        e._lab_stagers=[PinnedModuleStager(e._omni_non_block_modules(),e.device_target,pin_memory=True,pack_by_dtype=b) for b in (False,True)]
        e._lab_index=0
        for block,c in enumerate(''.join(orders)):
            select(c)
            torch.npu.empty_cache()
            for i in range(16):
                torch.distributed.barrier()
                measure(c,'loop',block*16+i)
        torch.npu.empty_cache()
    i=e._lab_index
    e._lab_index+=1
    c=seq[i]
    select(c)
    return measure(c,'http',i)
