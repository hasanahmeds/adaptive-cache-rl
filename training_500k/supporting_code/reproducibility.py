"""Record enough detail to investigate reruns without changing the DQN algorithm."""
from pathlib import Path
from dataclasses import replace
import json,hashlib,platform,subprocess,sys
import numpy as np
import torch
from stable_baselines3 import DQN
from cache_study.config import CONDITIONS
from cache_study.environment import CacheEnv
from cache_study.experiment import new_model,weights_hash,replay,write_json
from cache_study.workloads import generate

def runtime_details():
    cpu={}
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if ':' in line:
                key,value=line.split(':',1)
                if key.strip() in ('model name','vendor_id','flags'):
                    cpu.setdefault(key.strip(),value.strip())
    except OSError: pass
    return {'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
        'numpy':np.__version__,'torch_threads':torch.get_num_threads(),
        'interop_threads':torch.get_num_interop_threads(),
        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
        'mkldnn_enabled':torch.backends.mkldnn.enabled,
        'float32_matmul_precision':torch.get_float32_matmul_precision(),
        'cpu':cpu,'torch_build':torch.__config__.show(),
        'cuda_available':torch.cuda.is_available()}

def duplicate_training_check(c,out,steps=4000):
    """Diagnostic seed 77 stays outside the final factorial comparison."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(c.torch_threads)
    small=replace(c,train_steps=steps,learning_starts=min(c.learning_starts,steps//4))
    rows=[]
    for condition,(enhanced,order) in CONDITIONS.items():
        weights=[];hit_hashes=[];initial=[]
        for repeat in range(2):
            model=new_model(small,CacheEnv(small,enhanced,order,77),77)
            initial.append(weights_hash(model));model.learn(steps)
            trace=generate(small,'combined','validation',0)
            hits=replay(small,trace,condition,model,enhanced)
            weights.append(weights_hash(model));hit_hashes.append(hashlib.sha256(hits.tobytes()).hexdigest())
            del model
        rows.append({'condition':condition,'steps':steps,'seed':77,
            'same_initial_weights':initial[0]==initial[1],'same_final_weights':weights[0]==weights[1],
            'same_validation_hits':hit_hashes[0]==hit_hashes[1]})
    result={'runtime':runtime_details(),'checks':rows,
        'note':'Same-process, same-environment short diagnostic. This does not establish exact reproduction of full historical training on another runtime.'}
    write_json(out/'duplicate_training.json',result)
    return result

def train_with_logging(c,root):
    """Add initial signatures and runtime records around the unchanged training factory."""
    import cache_study.experiment as experiment
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    write_json(root/'detailed_runtime.json',runtime_details())
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True)
    (root/'pip_freeze.txt').write_text(freeze.stdout)
    original=experiment.new_model
    def logged_factory(cfg,env,seed):
        model=original(cfg,env,seed)
        condition=next(k for k,v in CONDITIONS.items() if v==(env.enhanced,env.order))
        folder=root/'models'/f'{condition}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
        write_json(folder/'initial_signature.json',{'condition':condition,'seed':int(seed),
            'weights_sha256':weights_hash(model),'torch_rng_sha256':hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            'runtime':runtime_details()})
        return model
    experiment.new_model=logged_factory
    try:return experiment.train_all(c,root)
    finally:experiment.new_model=original
