import time,os,hashlib,json
def install(cls,rankworld,torch):
 original=cls.encode_prompt
 def wrapped(self,prepared):
  group,rank,_=rankworld()
  self._prompt_embed_cache=None
  for i in range(5):
   torch.npu.synchronize()
   torch.distributed.barrier(group=group)
   t=time.perf_counter()
   h,tags=original(self,prepared)
   torch.npu.synchronize()
   dt=time.perf_counter()-t
   sha=lambda x:hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
   with open(os.environ['TRACE']+str(rank),'a') as f:print(json.dumps([i,dt,list(h.shape),sha(h),sha(tags)]),file=f)
  raise RuntimeError("LAB_PROBE_FINISHED")
 cls.encode_prompt=wrapped
