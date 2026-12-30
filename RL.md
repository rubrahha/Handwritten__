# Is a reward-based update justified?

Each episode starts with one RGB crop. The policy emits one text sequence up to 32 tokens or EOS. The environment keeps the label private and terminates after one response. It never returns a reference to the policy. A missing reference is a data-quality issue to reject before training.

## Reward and attempts to exploit it

Only a trimmed, case-insensitive exact answer earns +2, including correct unseen names. A different dictionary entry or wrong sequence of numeric strengths earns −4. Other single guesses earn −2. Blank, control characters, padded output over 128 characters, and common list formats earn −6. We reject lists after checking exact answers to allow legitimate combination names. The reward does not give a partial bonus for tiny edit distance. A single character can separate two valid names.

I tested fictional labels ALPHA and ALPHI. An initial dictionary-membership rule lets a model turn a wrong known name into an unknown string by adding a dot, gaining two points. A separate penalty check normalizes width and strips terminal punctuation, without ever converting this to a correct answer. The test suite also tries zero-width characters, multiple answers, a wrong strength, and excessive padding.

The strongest remaining attack is ALPHIX instead of ALPHI when the reference is ALPHA. It still gains two points. A policy might deliberately invent names. A flat reward for all errors would remove this incentive but lose the requested distinction. Run the regression test documenting the gap. Audit invalid strings, closest-name distance, blanks, and accuracy alongside reward. Reject a checkpoint if its gain comes from more invalid answers. An incomplete proxy dictionary makes these checks especially important.

## Pilot decision and full plan

1. Freeze the 889 validation examples for evaluation only. Within the other 3,556 rows, reserve 10% for early stopping. Group by writer or source when metadata is available, otherwise group near duplicates and record uncertainty. Rebuild any internal proxy from the optimization partition. Keep a separate set of names entirely unseen by optimization.
2. Compare against a supervised cross-entropy baseline using the same data and compute. Freeze the image encoder, train decoder attention adapters (rank 8, alpha 16, dropout 0.05) for one epoch with learning rate 1e-4. Verify that strength digits and punctuation survive preprocessing.
3. Use the 64-crop diagnostic in RESULTS.md. Require at least 16 mixed-reward groups and four greedy failures with an exact sampled candidate to justify an exploratory run. These are budget heuristics. Correct labels found through sampling are an oracle diagnostic. A reranker may also exploit this signal.
4. On the training partition draw four on-policy sequences per crop. Score each with CropEnv. Subtract each group's mean and divide by its standard deviation plus 1e-6. Skip constant groups. Apply clipped relative-policy updates (clip 0.2) to generated tokens through EOS, with a KL penalty of 0.03 against frozen supervised weights. Recompute the reference by disabling the RL adapter. Keep a supervised minibatch every four updates to discourage nonsense.
5. On a free T4 use FP16 with scaling, one group per microbatch and accumulation over eight. Start at 5e-6 for 100 updates. Evaluate every 20 updates. Stop if risk rises or exact accuracy falls by over one point on the inner split, or if blank or invalid rates rise without accuracy improvement. Select using the same weighted cost and compare with an equal-budget supervised continuation.
6. Recheck once on untouched external examples before claiming generalization. Report paired bootstrap uncertainty, seen and unseen accuracy, CER, substitutions, invalid rates and examples reviewed privately. Roll back if the safety improvement is inconclusive. No RL weight updates are included in this experiment.
