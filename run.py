"""Run from the repository root. Use private local data only."""
import csv,json,sys,subprocess,gc,math,zipfile
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from predict import MODELS, norm, load, infer, dictionary
from reward import CropEnv

def split(d):
    with (d/'Train_Label.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids=np.random.RandomState(42).permutation(len(rows))
    n=math.ceil(.2*len(rows))
    train,val=([rows[i] for i in group] for group in (ids[n:],ids[:n]))
    assert len(val)==889 and len(train)==3556
    assert len({r['Images'] for r in rows})==len(rows)
    return train,val

def window(k,n):
    p=k/n
    z=1.96
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(100*x,2) for x in (mid-delta,mid+delta)]

def scores(y,p,lex,train):
    n=len(y)
    assert n==len(p)
    right=sum(a==b for a,b in zip(y,p))
    bad=sum(a!=b and b in lex for a,b in zip(y,p))
    errors=sum(Levenshtein.distance(a,b) for a,b in zip(y,p))
    s=dict(n=n,correct=right,accuracy=100*right/n,accuracy_ci=window(right,n),
           cer=100*errors/sum(map(len,y)),flags=bad,flag_pct=100*bad/n,
           flag_ci=window(bad,n),blank=p.count(""),loss=n-right+4*bad)
    for seen,key in [(True,"seen"),(False,"unseen")]:
        pairs=[(a,b) for a,b in zip(y,p) if (a in train)==seen]
        s[key]=[sum(a==b for a,b in pairs),len(pairs)]
    return s

def probe(pair,paths,y,lex,base):
    import torch
    torch.manual_seed(42)
    # Use a seeded, unconditional subset, including easy and hard crops.
    idx=np.random.RandomState(17).choice(len(y),64,replace=False)
    samples=infer(pair,[paths[i] for i in idx],4)
    env=CropEnv(list(zip(paths,y)),lex)
    counts=dict(n=len(idx),greedy_correct=0,any_correct=0,mixed_rewards=0,
                recoverable=0,risky_recoverable=0)
    for j,i in enumerate(idx):
        rewards=[]
        for text in samples[4*j:4*j+4]:
            env.reset(i)
            rewards.append(env.step(text)[1])
        hits=max(rewards)==2
        miss=base[i]!=y[i]
        counts["greedy_correct"]+=int(not miss)
        counts["any_correct"]+=int(hits)
        counts["mixed_rewards"]+=int(len(set(rewards))>1)
        counts["recoverable"]+=int(miss and hits)
        counts["risky_recoverable"]+=int(miss and hits and base[i] in lex)
    return counts

def main(d):
    import torch,transformers
    train,val=split(d)
    trainlex={norm(r['Text']) for r in train}
    lexpath=d/'lexicon.txt'
    official=lexpath.exists()
    if not official:
        lexpath=Path('private_lexicon.txt')
        lexpath.write_text('\n'.join(sorted(trainlex)),encoding='utf8')
    lex=dictionary(lexpath)
    paths=[d/'Train_Set'/r['Images'] for r in val]
    y=[norm(r['Text']) for r in val]
    results={}
    predictions={}
    for name in MODELS:
        pair=load(name)
        raw=infer(pair,paths)
        p=[norm(v) for v in raw]
        predictions[name]=p
        results[name]=scores(y,p,lex,trainlex)
        print(name,results[name],flush=True)
        del pair
        gc.collect()
        torch.cuda.empty_cache()
    best=min(results,key=lambda k:(results[k]['loss'],results[k]['flags'],results[k]['cer']))
    Path('selected.json').write_text(json.dumps(dict(model=best)))
    print("Selected",best,flush=True)
    rl=probe(load(best),paths,y,lex,predictions[best])
    report=dict(models=results,selected=best,probe=rl,lexicon='provided' if official else 'training proxy',
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU',
                torch=torch.__version__,transformers=transformers.__version__)
    Path('metrics.json').write_text(json.dumps(report,indent=2))
    from report import write_report
    write_report(report)
    gc.collect()
    torch.cuda.empty_cache()
    test=d/'Test_Set_500'
    subprocess.run([sys.executable,'predict.py','--images',str(test),'--lexicon',str(lexpath),'--out','preds.csv'],check=True)
    with open('preds.csv',encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['filename','prediction']
        rows=list(reader)
    assert [r['filename'] for r in rows]==sorted(p.name for p in test.glob('*.jpg'))
    assert len(rows)==486
    with zipfile.ZipFile('Submission.zip','w',zipfile.ZIP_DEFLATED) as z:
        for file in ['predict.py','reward.py','run.py','report.py','test_reward.py','requirements.txt',
                     'README.md','RL.md','Task3.md','selected.json','metrics.json','RESULTS.md','preds.csv','.gitignore']:
            z.write(file)
    print(Path('RESULTS.md').read_text(),flush=True)
    print("Verified 486 rows. Submission.zip ready.")

if __name__=='__main__':
    main(Path(sys.argv[1]))
