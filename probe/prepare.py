from pathlib import Path
for path in ('t10probe','t10baseprobe'):
    p=Path(path)/'vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py'
    s=p.read_text()
    i=s.index('        return result\n',s.index('    def encode_prompt('))
    p.write_text(s[:i]+'        from encoder_probe import record\n        record(result, rank)\n'+s[i:])
