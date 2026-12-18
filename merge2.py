import torch,shutil,struct,json,os,hashlib
from safetensors.torch import load_file
from pathlib import Path
root=Path("/dev/shm/h3dual18")
f=next(root.glob("*.safetensors"))
assert hashlib.file_digest(open(f,"rb"),"sha256").hexdigest()=="1bdabc2e9fce20b1db563b96bcf6e46adcad4c1964f423676436bf266cc7416c"
a=load_file(str(f))
l={k.split(".lora_A.")[0]+".weight":(a[k],a[k.replace(".lora_A.",".lora_B.")]) for k in a if ".lora_A." in k}
assert len(l)==312
l={k.replace("transformer_blocks.","blocks.").replace("refiner_blocks.","blocks.").replace("ff.net.0.proj.","mlp.fc1.").replace("ff.net.2.","mlp.fc2.").replace("attn.to_out.0.","attn.out_proj."):v for k,v in l.items()}
src=Path("/models/MiniMax-H3")
d=root/"MiniMax-H3"
t=d/"FL2VA"/"transformer"
t.mkdir(parents=True,exist_ok=True)
for x in [src,src/"FL2VA",src/"FL2VA"/"transformer"]:
 for p in x.iterdir():
  q=d/p.relative_to(src)
  if not q.exists() and p.suffix!=".safetensors": q.symlink_to(p)
for p in sorted((src/"FL2VA"/"transformer").glob("*.safetensors")):
 q=t/p.name
 assert not q.exists() and not q.is_symlink()
 shutil.copyfile(p,q)
 with q.open("rb") as fh:
  n=struct.unpack("<Q",fh.read(8))[0];h=json.loads(fh.read(n))
 raw=torch.from_file(str(q),shared=True,size=q.stat().st_size,dtype=torch.uint8)
 for k in sorted(h):
  keys=[k.replace("qkv_proj","to_"+x) for x in "qkv"] if "qkv_proj.weight" in k else [k]
  if keys[0] not in l:continue
  assert h[k]["dtype"]=="BF16"
  b,e=h[k]["data_offsets"]
  w=raw[8+n+b:8+n+e].view(torch.bfloat16).reshape(h[k]["shape"])
  for part,key in zip(w.chunk(len(keys)),keys):
   u,v=l.pop(key)
   assert u.shape[0]==128 and part.shape==(v.shape[0],u.shape[1])
   part.copy_(torch.addmm(part.float(),v.float(),u.float()))
 print(p.name,len(l),flush=True)
assert not l,list(l)[:4]
print("MERGED",flush=True)
