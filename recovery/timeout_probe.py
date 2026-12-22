"""Isolated test of MiniMaxH3Pipeline.encode_prompt in two fresh workers."""
from types import SimpleNamespace as NS
from datetime import timedelta
import os,sys,time,traceback,json
import torch,torch_npu
import torch.distributed as dist
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as mod
rank=int(os.environ['LOCAL_RANK'])
tp=int(sys.argv[1])
device=torch.device('npu',rank)
torch.npu.set_device(device)
dist.init_process_group('gloo',timeout=timedelta(seconds=60))
group=dist.new_group([0,1],backend='hccl',timeout=timedelta(seconds=60))
mod.get_world_group=lambda:NS(cpu_group=dist.group.WORLD,device_group=group)
model=object.__new__(mod.MiniMaxH3Pipeline)
torch.nn.Module.__init__(model)
model.device=device
model.text_encoder_tp_size=tp
model.processor=NS(image_processor=NS(merge_size=2))
model.tokenizer=lambda text,**kwargs:{'input_ids':[1,2,3]}
model._distribute_encode_inputs=lambda ids,kw:ids
prepared=NS(prompt='test',media=NS(task='t2va'),condition_labels=(),images=None,qwen_videos=None,video_timestamps=None)
original=mod._broadcast_tensor
def output(*args,**kwargs):
    record['broadcasts']+=1
    if phase=='fault':
        raise AssertionError('unexpected output broadcast')
    return original(*args,**kwargs)
mod._broadcast_tensor=output
s=torch.npu.current_stream()
if rank==tp-1: torch.npu._subscribe_report(s)
def delay(*args):
    time.sleep(8)
def encode(ids,kwargs):
    hidden=torch.ones(3,5120,device=device,dtype=torch.bfloat16)
    if rank==tp-1:
        torch_npu.npu_rms_norm(hidden,torch.ones(5120,dtype=hidden.dtype,device=device),epsilon=1e-6)
        if phase=='fault':
            torch.npu._launch_host_func(s,delay,None)
    record['returned']=True
    return hidden
model._encode_text_hidden=encode
for phase in ('control','fault','retry'):
    record=dict(phase=phase,rank=rank,tp=tp,broadcasts=0,returned=False)
    start=time.monotonic()
    try:
        h,tags=model.encode_prompt(prepared)
        record['valid']=bool(torch.all(h==1).item()) and tags.numel()>0
    except Exception as exc:
        record.update(error=str(exc)[:500],frames=[x.line for x in traceback.extract_tb(exc.__traceback__)][-8:])
    record['elapsed']=round(time.monotonic()-start,3)
    with open(f'{sys.argv[2]}.{rank}.jsonl','a') as f: print(json.dumps(record),file=f)
    both=[None,None]
    dist.all_gather_object(both,record)
    if phase=='fault':
        assert all('error' in x and not x['broadcasts'] and x['elapsed']<30 for x in both),both
        owner=both[tp-1]
        assert all('507046' in rec['error'] for rec in both),both
        assert owner['returned'] and any('current_stream().synchronize()' in (x or '') for x in owner['frames']),owner
    else:
        assert all(x.get('valid') and x['broadcasts']==2 for x in both),both
if rank==tp-1: torch.npu._unsubscribe_report(s)
dist.destroy_process_group()
