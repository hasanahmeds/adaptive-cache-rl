"""Run the complete extended study, including all fourteen existing analyses."""
from pathlib import Path
import sys,time,hashlib,json,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from run_project import train_fresh,copy_support,export
from audit_results import load_config,audit
from cache_study.experiment import write_json
from cache_study.report import build_report
from capacity_probe import run_probe
from extra_analysis import make_extra_analysis
from budget_comparison import compare_budget


def run_all(out,profile='extended',include_probe=True,resume=False):
    out=Path(out).resolve();project=Path(__file__).resolve().parent
    if (out/'models').exists() and any((out/'models').glob('*/completed.json')) and not resume:
        raise ValueError('Completed models exist. Choose a new RUN_NAME or deliberately set RESUME=True.')
    if not include_probe:
        raise ValueError('Keep the capacity probe enabled to retain all fourteen analyses.')
    started=time.perf_counter()
    # Models that finish are kept on Drive when Drive storage is enabled.
    # A partial model is diagnostic only. An unfinished seed restarts cleanly.
    train_fresh(out,profile)
    c=load_config(out)
    run_probe(out)
    make_extra_analysis(out,out/'additional_results')
    comparison=compare_budget(out,project)
    write_json(out/'execution_summary.json',{
        'status':'completed','profile':profile,'main_models':4*len(c.seeds),
        'training_requests_per_model':c.train_steps,'total_training_requests':c.train_steps*4*len(c.seeds),
        'gamma':c.gamma,'exploration_fraction':c.exploration_fraction,
        'exploration_decay_requests':round(c.train_steps*c.exploration_fraction),
        'elapsed_seconds_excluding_install_export':time.perf_counter()-started,
        'capacity_probe_included':True,'extra_training_requests_for_probe':0,
        'historical_comparison':comparison,
        'note':'The previously examined test protocol is retained for comparability, not claimed as untouched confirmation.'})
    build_report(c,out)
    copy_support(out,include_primary=False)
    write_json(out/'artifact_manifest.json',{
        str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob('*'))
        if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts})
    # Keep the independent audit outside the evidence tree while it runs.
    audit_dir=out.parent/(out.name+'_audit')
    audit(out,audit_dir,replay_models=False)
    # Also place the completed audit inside the downloadable results.
    shutil.copytree(audit_dir,out/'independent_audit',dirs_exist_ok=True)
    write_json(out/'artifact_manifest.json',{
        str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob('*'))
        if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts})
    print('All training, evaluation, figures and audit checks completed.',flush=True)
    return export(out)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',default='extended',choices=['smoke','extended'])
    parser.add_argument('--out',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    print(run_all(args.out,args.profile,True,args.resume))
