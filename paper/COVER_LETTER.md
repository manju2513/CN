# Cover letter (draft)

> Draft for the authors. Fill in the bracketed fields, check the journal's current submission rules, and
> adapt the tone. Every number below matches `paper/numbers.tex` (generated from the result files).

[Date]

To the Editor-in-Chief,
IEEE Transactions on Vehicular Technology

Dear Editor,

We submit the manuscript **"Decision-Focused Failure-Type Prediction for Conditional and L1/L2-Triggered
Handover: Gains, Limits, and a Corrected Benchmark"** for consideration as a regular paper in IEEE Transactions on
Vehicular Technology.

**What the paper does.** Learned handover controllers often rely on a predictor of the handover outcome (success,
ping-pong, too late, too early, wrong cell). The predictor is usually trained for accuracy and then frozen. We ask
whether training it instead for the decisions of the controller that uses it lowers the handover cost of
conditional handover (CHO) and L1/L2-triggered mobility (LTM), the two procedures that 3GPP added in Releases 16
and 18. Our method, decision-weighted joint training, uses the controller's own Q-values to weight each
prediction error by its decision cost. It needs no differentiable downstream problem and adds only a short
fine-tuning step.

**Main findings.** These come from a frozen, pre-registered test on 770 held-out environments (19,980 episodes):

- On CHO, decision-weighted training lowers the handover cost by 4.4 % and avoidable radio link failures by 4.3 %
  compared with the two-stage pipeline. The gain holds in all 8 simulator perturbations we tested. It is
  significant over test environments; with 5 training seeds it is not significant over seeds, which we state.
- On LTM the gain is 1.7 %; it depends on the training seed and comes from fewer ping-pongs. On legacy handover
  there is no gain.
- All variants of our controller beat the 3GPP defaults and rule-based tuning. Static parameters tuned per scenario by
  Bayesian optimization remain 2.9–11.1 % cheaper. We report this, and the weaker generalization of joint
  training on development data, as negative results.
- Predictors trained in simulation do not transfer to a public 5G drive-test dataset as classifiers, although
  they rank ping-pongs above chance.

**Why it fits the journal.** The paper addresses mobility management for 5G-Advanced procedures with a
system-level simulator calibrated against TR 36.839. It discusses deployment in an O-RAN near-real-time RIC and
in the distributed unit for LTM.

**Relation to prior work.** The closest prior work is Sun et al., IEEE TWC 2025. We re-implemented its published
prediction recipe on its released data and obtained 64.1 % accuracy, compared with the reported 94.83 %. The
authors state that only part of their data is public, so this does not establish what the full data would give.
The appendix reports the reproduction neutrally. [Placeholder: outcome of contacting the authors.]

**Reproducibility.** All code, configurations, per-episode results and the scripts that produce every number,
table and figure will be released at [archive DOI]. No number in the manuscript is typed by hand; all are
generated from the result files.

**Declarations.** This manuscript has not been published and is not under consideration elsewhere. All authors
approved the submission. [Conflicts of interest: none / list.] [AI-assistance disclosure, matching the
acknowledgment.]

**Suggested reviewers.** [Optional; to be chosen by the authors. Do not list co-authors or recent collaborators.]

Sincerely,
[Corresponding author name, affiliation, contact]
