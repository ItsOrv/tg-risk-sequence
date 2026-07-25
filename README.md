# tg-risk-sequence

Does a sequence model beat summary statistics at predicting account
degradation, or does the extra capacity buy nothing?

In [tg-account-risk](https://github.com/ItsOrv/tg-account-risk) a gradient
boosting model only started working once I added whole-history features by
hand — how many trust transitions an account had made, and how often. That is
the kind of structure a recurrent model is supposed to find on its own. So:
same simulation, same accounts, same labels, same split, and the only thing
that changes is the representation.

| | gets |
|---|---|
| GRU | the sequence, 96 timesteps × 3 channels, normalised |
| gradient boosting | six summary statistics per channel |

## Answer

```
tgseq compare --accounts 600 --days 40 --risk-multiplier 40 --seed N
```

| seed | GRU test AP | gradient boosting test AP | prevalence |
|---|---|---|---|
| 1 | 0.0810 | 0.0796 | 0.0634 |
| 2 | 0.0722 | **0.0857** | 0.0485 |
| 3 | 0.0732 | **0.0963** | 0.0546 |
| mean | 0.0755 | **0.0872** | |

The sequence model loses. Not by much, and not on every seed, but it never
clearly wins and on average it comes out behind six summary statistics per
channel — while taking about 200× as long to train.

That is the useful result. "Try a sequence model" is the obvious next step when
a tabular baseline plateaus, and here it is the wrong one: the ceiling is the
number of positive events, not the representation. With roughly 330 positives
per test split there is not enough signal for the extra capacity to find, and a
week spent on attention instead would not have moved it either.

Worth being clear about what this does not show. It is three seeds of one
simulator, not a general claim about sequence models on telemetry. A different
generative process — one where the timing of recent events actually carries
information — could easily reverse it.

## What is in here

```
src/tgseq/data.py      histories to fixed-length tensors, account-disjoint
src/tgseq/model.py     GRU, small on purpose
src/tgseq/train.py     training loop, early stopping on validation AP
src/tgseq/baseline.py  the same data as summary statistics
src/tgseq/cli.py       tgseq compare
```

Two details that decide whether the comparison means anything:

**Splits are by account, not by row.** Adjacent windows from one account share
almost all their history, so a row-wise split puts near-duplicates on both
sides and every number comes out flattering.

**Validation and test are normalised with training statistics.** Fitting the
scaler on everything leaks the test distribution into training. There is a test
for this that would catch it if someone changed it back.

**The baseline trains on train+validation.** The GRU spends a validation split
on early stopping; giving the baseline less data would make the comparison
about data budget rather than representation.

## Running it

```bash
pip install -e ".[dev]"
tgseq compare --accounts 600 --days 40 --risk-multiplier 40 --seed 1
pytest
```

The telemetry simulator comes from `tg-account-risk`, which pip pulls from
GitHub. Its transition rates are measured on a real pool of 155 accounts; see
that repo for the numbers and their limits.

`--risk-multiplier 40` raises the degradation rate well above what the real
pool produces. At the observed rate there are not enough positives to train
anything, which is the finding of the other repo; this one is about
representation, so it needs a regime where both models have something to learn.

## Tests

17 tests: shape and finiteness of the tensors, splits sharing no accounts and
covering every row, normalisation using training statistics only, `pos_weight`
tracking the imbalance, and a planted-signal test that fails if the training
loop stops optimising.

## Licence

MIT.
