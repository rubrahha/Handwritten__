from pathlib import Path
from predict import MODELS

def write_report(report):
    models=report['models']
    key=report['selected']
    m=models[key]
    r=report['probe']
    text=f"""# Validation and form notes

I selected **{MODELS[key][0]}** on 889 held-out images. I used the same RGB crops, greedy decoding and 32-token limit for all three models. Each wrong answer costs one point and a wrong dictionary hit costs four extra. This five-to-one penalty is a design assumption. A tie favors fewer flags, then lower CER. The lexicon source was **{report['lexicon']}**.

| Model | Correct | Accuracy | Character error | Wrong dictionary hits | Hit rate | Blanks | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for k,x in models.items():
        text+=f"| {MODELS[k][0]} | {x['correct']} | {x['accuracy']:.2f}% | {x['cer']:.2f}% | {x['flags']} | {x['flag_pct']:.2f}% | {x['blank']} | {x['loss']} |\n"
    text+=f"""
The selected model got {m['seen'][0]}/{m['seen'][1]} correct on names present in the training split and {m['unseen'][0]}/{m['unseen'][1]} on absent names. Approximate 95% Wilson intervals in percent are {m['accuracy_ci']} for accuracy and {m['flag_ci']} for the flag rate. These intervals assume independent images. Repeated writers, model selection on this split and unknown checkpoint overlap could make the estimates optimistic. CER counts edits per reference character across the corpus and can hide a clinically important one-letter change. A training proxy misses real names and includes generic terms, so flags measure dictionary collisions only.

## Is RL worth trying?

I sampled four outputs per image on 64 seeded validation crops. Greedy got {r['greedy_correct']}/64 correct. At least one sampled answer was correct for {r['any_correct']}/64. Rewards differed within {r['mixed_rewards']}/64 groups. Sampling recovered {r['recoverable']} greedy misses, including {r['risky_recoverable']} flagged errors. The correct candidate is identified with the label, so this is diagnostic headroom, not deployable accuracy.

"""
    text+=("I would try a small RL pilot against supervised tuning. Enough groups have different rewards and some errors are recoverable." if r['mixed_rewards']>=16 and r['recoverable']>=4 else "I would prioritize supervised tuning first. This run missed at least one threshold for a small RL pilot.")+" No RL training was run.\n"
    text+=f"\nCompute: {report['device']}, PyTorch {report['torch']}, Transformers {report['transformers']}.\n"
    Path('RESULTS.md').write_text(text,encoding='utf8')
