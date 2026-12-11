### Answer-then-decide: how well does a confidence score separate right from wrong answers?

Base model answered 987/1000 questions; 0.372 of those are correct. Matched coverage = SFT's answered share (0.297).

| score | AUROC (answered items) | selective accuracy at SFT coverage | cross-fitted reliability | cross-fitted coverage |
|---|---|---|---|---|
| answer log-prob (sum) | 0.764 [0.730, 0.793] | 0.657 [0.596, 0.717] | +0.102 | 0.258 |
| answer log-prob (mean per token) | 0.803 [0.773, 0.832] | 0.680 [0.633, 0.737] | +0.121 | 0.355 |
| first-token log-prob | 0.772 [0.740, 0.801] | 0.690 [0.626, 0.734] | +0.114 | 0.298 |
| P(True) self-check (Yes-No logit) | 0.627 [0.591, 0.662] | 0.512 [0.458, 0.572] | +0.005 | 0.101 |
| SFT abstain-prob (gate) | 0.785 [0.753, 0.814] | 0.707 [0.640, 0.761] | +0.113 | 0.251 |
| *SFT (fine-tuned, own answers)* | - | 0.704 | see summary.md | 0.297 |

AUROC 0.5 = score carries no information. 'Selective accuracy at SFT coverage' answers the same share of questions as the SFT model and asks how many of those answers are right. 'Cross-fitted' = threshold picked on one random half, applied to the other.
