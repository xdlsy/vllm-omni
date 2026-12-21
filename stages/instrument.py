from pathlib import Path
for rev in ['base','new']:
 p=Path(rev)/'vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py'
 with p.open('a') as f:f.write("""
import functools as _ft
def _timed(fn):
    @_ft.wraps(fn)
    def run(*args, **kwargs):
        import time, json, os
        post = fn.__name__ == '_minimax_h3_post_process'
        if not post: torch.npu.synchronize()
        start = time.perf_counter()
        value = fn(*args, **kwargs)
        if not post: torch.npu.synchronize()
        ms = (time.perf_counter()-start)*1000
        if not torch.distributed.is_initialized() or torch.distributed.get_rank()==0:
            with open(os.environ['H3_PEAK_DIR']+'/phases.jsonl','a') as stream:
                print(json.dumps([fn.__name__,ms]),file=stream)
        return value
    return run
for _name in ('encode_prompt','diffuse','decode_to_mp4','forward'):
    setattr(MiniMaxH3Pipeline,_name,_timed(getattr(MiniMaxH3Pipeline,_name)))
_minimax_h3_post_process=_timed(_minimax_h3_post_process)
""")
