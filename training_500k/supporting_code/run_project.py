"""Run the final code from a terminal or from the embedded Colab notebook."""
from pathlib import Path
import argparse,sys,json,hashlib,zipfile,time,shutil,subprocess
PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(PROJECT/'src'))
from cache_study.config import configuration
from cache_study.experiment import prepare,train_all,evaluate,benchmark,write_json
from cache_study.analysis import make_analysis
from cache_study.report import build_report
from audit_results import extract_archive,audit,load_config
from reproducibility import train_with_logging,duplicate_training_check,runtime_details

def verify(out):
    import unittest
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(PROJECT/'tests'))
    with (out/'test_log.txt').open('w') as f:
        result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
    write_json(out/'verification.json',{'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors)})
    print((out/'test_log.txt').read_text())
    if not result.wasSuccessful():raise RuntimeError('Tests failed. Training/export stopped.')

def export(folder):
    folder=Path(folder).resolve()
    result=folder.parent/(folder.name+'_results.zip')
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':z.write(p,Path(folder.name)/p.relative_to(folder))
    return result

def review_saved(out,replay_models=True,duplicate=False,archive=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if archive is None:
        archive=PROJECT/'primary_results.zip'
        expected=(PROJECT/'primary_results.sha256').read_text().split()[0]
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected:raise AssertionError('Primary archive checksum differs')
    else:archive=Path(archive).resolve()
    root=extract_archive(archive,PROJECT/'saved_evidence')
    verify(out/'code_checks')
    result=audit(root,out/'evidence_checks',replay_models=replay_models)
    if duplicate:duplicate_training_check(load_config(root),out/'duplicate_training',steps=4000)
    # Recompute derived analysis in an isolated copy. Original traces/models/scores stay read-only.
    derived=out/'derived_analysis'
    derived.mkdir(exist_ok=True)
    for name in ['evaluation','traces','models']:
        shutil.copytree(root/name,derived/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(root/'overhead.csv',derived/'overhead.csv')
    c=load_config(root);make_analysis(c,derived)
    report=PROJECT/'Reviewed_Report.pdf' if (PROJECT/'Reviewed_Report.pdf').exists() and archive==PROJECT/'primary_results.zip' else root/'Progress_Report.pdf'
    shutil.copy2(report,out/'Reviewed_Report.pdf')
    for name in ['README.md','REVIEW_NOTES.md','REFERENCES.md','SUBMISSION_CHECKLIST.md','DEFENSE_NOTES.md']:
        if (PROJECT/name).exists():shutil.copy2(PROJECT/name,out/name)
    copy_support(out,include_primary=True)
    # Retain only tables/figures in the derived output, not duplicate models or raw traces.
    for name in ['evaluation','traces','models']:shutil.rmtree(derived/name)
    write_json(out/'review_status.json',{'status':'completed','primary_results_unchanged':True,
      'mode':'review_saved','current_runtime':runtime_details(),
      'historical_training_difference':'unresolved; short repeatability and fixed-weight replay answer narrower questions',
      'peer_review':'No independent human peer review is claimed.'})
    return export(out)

def copy_support(out,include_primary=False):
    support=Path(out)/'supporting_code';support.mkdir(exist_ok=True)
    for folder in ['src','tests','docs','completion_evidence']:
        if (PROJECT/folder).exists():
            shutil.copytree(PROJECT/folder,support/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for path in PROJECT.iterdir():
        if path.is_file() and path.suffix in ('.py','.md','.txt','.sha256','.csv','.json'):
            shutil.copy2(path,support/path.name)
    if include_primary:
        for name in ['primary_results.zip','Reviewed_Report.pdf']:
            if (PROJECT/name).exists():shutil.copy2(PROJECT/name,support/name)

def train_fresh(out,profile='progress'):
    out=Path(out).resolve()
    if (PROJECT/'saved_evidence').resolve()==out or 'saved_evidence' in out.parts:raise ValueError('Use a separate training folder')
    if (out/'review_status.json').exists():raise ValueError('Choose a new folder for fresh training.')
    c=configuration(profile,'cpu');prepare(c,out);verify(out)
    train_with_logging(c,out)
    from cache_study.shared_policy import permutation_check
    from stable_baselines3 import DQN
    checks=[]
    for seed in c.seeds:
        for cond,(enhanced,order) in __import__('cache_study.config',fromlist=['CONDITIONS']).CONDITIONS.items():
            model=DQN.load(out/'models'/f'{cond}_seed{seed}'/'model.zip',device='cpu')
            checks.append(dict(condition=cond,seed=seed,**permutation_check(model,c,enhanced)))
    write_json(out/'permutation_checks.json',checks)
    evaluate(c,out,'validation');evaluate(c,out,'test');benchmark(c,out);make_analysis(c,out)
    from report_fonts import register_report_fonts
    register_report_fonts();build_report(c,out)
    copy_support(out,include_primary=False)
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts}
    write_json(out/'artifact_manifest.json',manifest)
    audit(out,out.parent/(out.name+'_audit'),replay_models=False)
    return export(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['review','train','test'],default='review')
    parser.add_argument('--profile',choices=['smoke','progress','extended','full'],default='progress')
    parser.add_argument('--out',default=str(PROJECT/'outputs/final_review'))
    parser.add_argument('--skip-replay',action='store_true')
    parser.add_argument('--input',default=None,help='Optional trusted results ZIP to review instead of the included primary archive')
    parser.add_argument('--duplicate-training',action='store_true')
    args=parser.parse_args()
    if args.mode=='test':verify(Path(args.out));sys.exit(0)
    if args.mode=='review':archive=review_saved(args.out,not args.skip_replay,args.duplicate_training,args.input)
    else:archive=train_fresh(args.out,args.profile)
    print('COMPLETE:',archive)
