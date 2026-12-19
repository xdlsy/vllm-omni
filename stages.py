import json, os, time, torch
from pathlib import Path
from vllm_omni.diffusion.offloader.sequential_backend import SequentialOffloadHook

def install(Pipeline, Encoder):
    trace = {}
    def now():
        torch.npu.synchronize()
        return time.perf_counter_ns()

    def wrap(cls, method, kind, module_index=0):
        original = getattr(cls, method)
        def measured(*args, **kwargs):
            if kind == 'start':
                if trace:
                    raise RuntimeError('Incomplete encoder trace')
                trace['start'] = now()
            elif not trace or not isinstance(args[module_index], Encoder):
                return original(*args, **kwargs)
            elif kind == 'encode':
                trace['forward'] = now()
            else:
                trace['release'] = now()
            value = original(*args, **kwargs)
            if kind == 'encode':
                trace['encoded'] = now()
            elif kind == 'release':
                trace['end'] = now()
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                with (Path(os.environ['H3_PEAK_DIR']) / f'times{rank}.jsonl').open('a') as stream:
                    print(json.dumps(trace), file=stream)
                trace.clear()
            return value
        setattr(cls, method, measured)
    wrap(Pipeline, '_encode_text_hidden', 'start')
    wrap(Encoder, 'encode_ids', 'encode')
    wrap(Encoder, 'offload_to_cpu', 'release')
    wrap(SequentialOffloadHook, '_to_cpu', 'release', 1)

def audit(Encoder):
    from unittest.mock import patch
    from contextlib import nullcontext
    prepare = Encoder.prepare_weight_offload
    def measured(self, *, pin_memory):
        inject = os.environ.get("H3_INJECT")=="1"
        attempts = 0
        original = torch.Tensor.pin_memory
        def pin(tensor,*args,**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise RuntimeError("MallocHost failed (test injection)")
            return original(tensor,*args,**kwargs)
        with patch.object(torch.Tensor,"pin_memory",pin) if inject else nullcontext():
            stager = prepare(self,pin_memory=pin_memory)
        assert stager is not None
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        pinned = sum(g.master.is_pinned() for g in stager._groups)
        record = dict(rank=rank,inject=inject,requested=pin_memory,attempts=attempts,groups=len(stager._groups),pinned=pinned)
        (Path(os.environ["H3_PEAK_DIR"])/f'pin{rank}.json').write_text(json.dumps(record))
        if inject:
            assert attempts==2 and pinned==0,record
        return stager
    Encoder.prepare_weight_offload = measured
