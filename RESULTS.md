# Validation results

I selected **shubham879/trocr-prescription** on 889 held-out images. I used the same RGB crops, greedy decoding and 32-token limit for all three models. Each wrong answer costs one point and a wrong dictionary hit costs four extra. This five-to-one penalty is a design assumption. A tie favors fewer flags, then lower CER. The proxy lexicon contained only normalized training labels.

| Model | Correct | Accuracy | Character error | Wrong dictionary hits | Hit rate | Blanks | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| aci-mis-team/trocr-large-handwritten-prescription-num-type | 384 | 43.19% | 25.42% | 101 | 11.36% | 0 | 909 |
| shubham879/trocr-prescription | 251 | 28.23% | 29.77% | 35 | 3.94% | 0 | 778 |
| microsoft/trocr-base-handwritten | 82 | 9.22% | 59.89% | 13 | 1.46% | 0 | 859 |

The selected model got 221/733 correct on names present in the training split and 30/156 on absent names. Approximate 95% Wilson intervals in percent are [25.37, 31.28] for accuracy and [2.84, 5.43] for the flag rate. These intervals assume independent images. Repeated writers, model selection on this split and unknown checkpoint overlap could make the estimates optimistic. CER counts edits per reference character across the corpus and can hide a clinically important one-letter change. A training proxy misses real names and includes generic terms, so flags measure dictionary collisions only.

## Is RL worth trying?

I sampled four outputs per image on 64 seeded validation crops. Greedy got 15/64 correct. At least one sampled answer was correct for 21/64. Rewards differed within 21/64 groups. Sampling recovered 6 greedy misses, including 0 flagged errors. The correct candidate is identified with the label, so this is diagnostic headroom, not deployable accuracy.

I would try a small RL pilot against supervised tuning. Enough groups have different rewards and some errors are recoverable. No RL training was run.

Compute: Tesla T4, PyTorch 2.14.1+cu130, Transformers 4.57.3.

## Sensitivity to the error penalty

With a five-point cost per flagged mistake and one per remaining mistake, the selected model scores 603 + 5 × 35 = 778. With a two-point penalty, ACI would win with 606 against 673 for the selected model and 820 for general TrOCR. The ranking depends on this judgment. A separate official lexicon and an independently evaluated cost ratio would improve confidence.

The original Colab run evaluated all three models and sampled the selected model. These aggregate numbers were recovered from its console log. Test accuracy was not estimated.
