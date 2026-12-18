import torch,time,os,json,hashlib
from pathlib import Path
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager,BoundedAllocatorCache
from vllm_omni.diffusion.offloader.sequential_backend import _get_sequential_offload_hook,SequentialOffloadHook
orders=['ABECD','BCADE','CDBEA','DECAB','EADBC']
seq='ABCDEEDCBA'+''.join(orders)
def run(p,ids,kw,rank):
    d=Path(os.environ['H3_PEAK_DIR'])
    f=d/f'micro{rank}.jsonl'
    e=p.text_encoder
    h=_get_sequential_offload_hook(e)
    def log(**v):
        with f.open('a') as g:print(json.dumps(v),file=g)
    def now():
        torch.npu.synchronize()
        return time.perf_counter()*1000
    def select(c):
        s=e._lab_stagers[c in 'CE']
        assert not s.loaded and not s._device_storages
        s.set_cache_retention(e._lab_cache if c in 'DE' else None)
        s._restore_masters()
        h._stager=None if c=='A' else s
        p._encoder_weight_transfer=c!='A'
    def measure(c,kind,i):
        s=h._stager
        e._lab_rec=[kind,i,c]
        e._lab_load=e._lab_unload=0
        t=now()
        y=p._encode_text_hidden(ids,kw)
        enc=now()-t
        if c=='A' and kind=='loop':h._to_cpu(e)
        ms=now()-t
        sha=hashlib.sha256(y.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        log(arm=c,kind=kind,i=i,ms=ms,enc=enc,load=e._lab_load,unload=e._lab_unload,sha=sha,groups=len(s._groups) if s else 0,cache=s is not None and s.cache_retention is not None,reserved=torch.npu.memory_reserved())
        return y
    if not hasattr(e,'_lab_stagers'):
        assert h._stager is None and h.offload_after_context
        e._lab_cache=BoundedAllocatorCache(e.device_target)
        mods=e._omni_non_block_modules()
        mods.extend(e.vision.blocks)
        mods.extend(e.text_model.layers)
        e._lab_stagers=[]
        for b in (False,True):
            t=now()
            s=PinnedModuleStager(mods,e.device_target,pin_memory=h.pin_memory,pack_by_dtype=b)
            e._lab_stagers.append(s)
            log(kind='setup',pack=b,ms=now()-t,groups=len(s._groups),pinned=sum(g.master.is_pinned() for g in s._groups),size=sum(g.master.nbytes for g in s._groups))
        assert len(e._lab_stagers[0]._groups)>len(e._lab_stagers[1]._groups)
        orig=SequentialOffloadHook._to_cpu
        pre=h.pre_forward
        def load(*args,**kwargs):
            t=time.perf_counter()
            v=pre(*args,**kwargs)
            e._lab_load=1000*(time.perf_counter()-t)
            return v
        h.pre_forward=load
        def release(hook,module):
            if module is not e:return orig(hook,module)
            t=time.perf_counter()
            v=orig(hook,module)
            dt=1000*(time.perf_counter()-t)
            e._lab_unload+=dt
            if e._lab_rec[0]=='http' and e._lab_rec[2]=='A':
                log(kind='later',i=e._lab_rec[1],dt=dt)
            return v
        SequentialOffloadHook._to_cpu=release
        e._lab_index=0
        for block,c in enumerate(''.join(orders)):
            select(c)
            torch.npu.empty_cache()
            for i in range(10):
                torch.distributed.barrier()
                measure(c,'loop',block*10+i)
        torch.npu.empty_cache()
    i=e._lab_index
    e._lab_index+=1
    c=seq[i]
    select(c)
    return measure(c,'http',i)
