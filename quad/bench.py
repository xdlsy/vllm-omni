import os,sys,time,signal,subprocess as sp,requests,json,hashlib,pathlib
root=pathlib.Path('/tmp/encoder-run')
devices=os.environ['ASCEND_RT_VISIBLE_DEVICES']
n=len(devices.split(','))
out=root/os.environ['RUN'];os.chdir(out)
print('devices',os.getenv('ASCEND_RT_VISIBLE_DEVICES'),flush=True)
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_OMNI_VIDEO_SYNC_TIMEOUT='4000',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_NPU_ALLOC_CONF='expandable_segments:True',HCCL_DETERMINISTIC='true',TASK_QUEUE_ENABLE='1',PYTHONUNBUFFERED='1',ASCEND_SLOG_PRINT_TO_STDOUT='0')
for k in 'HOME TMPDIR XDG_CACHE_HOME TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR VLLM_CACHE_ROOT HF_HOME ASCEND_CACHE_PATH ASCEND_WORK_PATH'.split():
 d=root/k;d.mkdir(exist_ok=True);os.environ[k]=str(d)
os.environ.pop('HCCL_NPU_SOCKET_PORT_RANGE',None)
os.environ['TRITON_CACHE_DIR']='/tmp/encoder-run/triton'
req={'prompt': 'At night, three cats march into a bedroom playing tiny brass instruments, then abruptly file out, with synchronized room ambience.', 'width': '1344', 'height': '768', 'aspect_ratio': '16:9', 'fps': '24', 'num_inference_steps': '50', 'flow_shift': '12', 'seed': '1101', 'extra_params': '{"task":"t2va","duration":5.0,"audio_flow_shift":3.0}'}
req.update(num_inference_steps="4",flow_shift="12")
(out/'request.json').write_text(json.dumps(req))
def arm(name):
 mode,rev,flag=name.split('-')
 path=root/rev
 assert (path/'vllm_omni/__init__.py').exists()
 env=os.environ.copy();env['PYTHONPATH']=str(path)+':'+str(root)+':'+env.get('PYTHONPATH','')
 env["H3_PEAK_DIR"]=str(out/name)
 (out/name).mkdir(exist_ok=False)
 port=int(os.getenv('PORT','38679'))
 url=f'http://127.0.0.1:{port}'
 cmd=f'vllm serve /models/MiniMax-H3 --omni --init-timeout 3600 --stage-init-timeout 3500 --host 127.0.0.1 --port {port} --trust-remote-code --task-type fl2va --num-gpus {n} --usp {n} --ring 1 --text-encoder-tp-size {os.environ.get("TP","1")} --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 1 --diffusion-attention-backend FLASH_ATTN'.split()
 cmd+=['--enable-layerwise-offload' if mode=='lo' else '--enable-cpu-offload']
 if rev!='base':cmd+=['--additional-config',json.dumps(dict(encoder_weight_transfer=flag=='on'))]
 print(time.ctime(),name,cmd,flush=True)
 with open(name+'.log','w') as log:
  p=sp.Popen(cmd,env=env,stdout=log,stderr=sp.STDOUT,cwd=path,start_new_session=True)
  try:
   for _ in range(1900):
    if p.poll()!=None:raise RuntimeError(p.returncode)
    try:
     if requests.get(url+'/v1/models',timeout=3).ok:break
    except requests.RequestException:pass
    time.sleep(2)
   else:raise TimeoutError()
   for j in range(4):
    t=time.perf_counter()
    r=requests.post(url+'/v1/videos/sync',data=req,headers={'Accept':'video/mp4'},timeout=1800)
    dt=time.perf_counter()-t
    if not r.ok or 'video/mp4' not in r.headers.get('Content-Type',''):raise RuntimeError(r.content[:500])
    (out/f'{name}-{j}.mp4').write_bytes(r.content)
    print(json.dumps([name,j,dt,hashlib.sha256(r.content).hexdigest()]),flush=True)
    for _ in range(600):
     if all((out/name/f"rank{i}.jsonl").exists() and len((out/name/f"rank{i}.jsonl").read_text().splitlines())==j+1 for i in range(n)):break
     time.sleep(.1)
    else:raise RuntimeError("missing rank measurement")
  finally:
   try:os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:p.wait(timeout=40)
   except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
   time.sleep(8)
for name in sys.argv[1:]:arm(name)
