from pathlib import Path
import json, hashlib, os
def record(result, rank):
    values=[]
    for tensor in result:
        data=tensor.contiguous().view(__import__('torch').uint8).cpu().numpy().tobytes()
        values.append([list(tensor.shape),str(tensor.dtype),hashlib.sha256(data).hexdigest()])
    with (Path(os.environ['H3_PEAK_DIR'])/f'encoded{rank}.jsonl').open('a') as fh:
        print(json.dumps(values),file=fh)
    raise RuntimeError('H3_PROBE_STOP_AFTER_BROADCAST')
