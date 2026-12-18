# Appendix F | Multistage simulations

The simulations compare three fitted estimators at a true average treatment effect of 0.15. Appendix F gives the generating distributions and recording mechanisms. The files here reproduce Table D, Figure 3 and the comparison with two recording blocks.

## Verify the archived results

Use Python 3.12.16 with the versions in requirements.txt. Run from the folder containing this file.

~~~sh
python -m pip install -r requirements.txt
python verify_multistage.py
python figure.py
~~~

The verification script recomputes all simulation summaries and paired comparisons and checks the numeric rows of Table D against the manuscript source. The figure program writes build/CJS_Stage_Figure.pdf and build/empirical_ranges.csv. The [archived figure](../../figures/CJS_Stage_Figure.pdf) is available for comparison. The symbols and horizontal segments in its lower panels are means and empirical 5th and 95th percentiles across 1,000 samples, respectively.

## Rerun from the seed

~~~sh
python growing.py --jobs 6 --out reproduced
python fixed/simulate.py --jobs 6 --out reproduced_fixed
python analyze.py reproduced reproduced_fixed
python verify_multistage.py reproduced reproduced_fixed
~~~

The two output directories preserve the archived files. The second simulation evaluates all four groupings of the same five confounders. Appendix F compares the two extreme groupings. The analysis verifies equality at five stages for each replicate and checks the equality of the sequential and coarsened estimators with one stage. Small last-digit differences can follow from platform-specific floating-point calculations.

## What changes with the number of stages

* In growing.py each successive experiment adds a confounder and its recording step. Treatment and outcome use the first K coefficients in Appendix F. With the same underlying uniforms, both variables can change across K. K = 1 and 2 share their results between panels since the recording rule for L3 has yet to enter.
* In fixed/simulate.py all five confounders determine treatment and outcome in each experiment. The observable blocks end at (2,5), (1,2,5), (1,2,3,5) or (1,2,3,4,5). Any unfinished block is masked in full. The number of complete records, their identities and their fitted product weights are fixed within each setting. A boundary after L2 keeps it available whenever the next recording probability depends on it.
* In both experiments, the column named gamma denotes the third-stage coefficient δ from Appendix F. It equals 0 in A and 0.25 in B. The second-stage coefficient γ from Section 6.6 stays zero throughout Appendix F. Replicates numbered 0 to 999 use NumPy default_rng with seed vectors [2026121805, 5000, replicate]. The two experiments share covariate draws, uniforms and validation folds. At K = 5 all three estimates coincide across the two experiments for each replicate and setting.

## Fitting the methods

For each of five validation folds use the other four folds for training. The first recording probabilities, for blocks ending through L2, are empirical proportions conditional on W,A,Y among those who reached the preceding block. Later recording probabilities are estimated within strata of the sign of (2A−1)L2 in the current risk set. In the fixed experiment, conditional proportions telescope within each set of strata. The code checks the product weights for each grouping.

Complete cases with inverse recording weights supply a logistic treatment fit and two arm-specific linear outcome fits. Each design includes an intercept, W and all current confounders. Treatment probabilities are clipped at 0.01 and 0.99. The causal score G is the fitted outcome regression contrast plus A(Y−mu1)/e minus (1−A)(Y−mu0)/(1−e).

* Coarsening discards partial histories, fits the causal regressions using inverse completion proportions within W,A,Y and augments the weighted score with the cell mean of G among complete observations. In setting B with L3 present, these weights omit the dependence on L2.
* Complete-case IPW uses the inverse product of the estimated recording probabilities for fitting and averaging the causal score. Only complete cases give nonzero final contributions. This is IPW for recording applied to the manuscript's causal score.
* Sequential estimation uses the same causal score and product weights as complete-case IPW. It augments the score by backward regression within cells of W,A,Y. Each intermediate regression uses an intercept, L1, its square, other confounders recorded to that point and their individual products with L1. The ridge penalty on slopes is 1 with unnormalized residual sum of squares. The final regression on W,A,Y uses cell means. The code compares the recursion to the direct sum of increments.

## Files and uncertainty

* data/growing.csv and data/fixed.csv contain replicate-level estimates.
* data/summary.csv gives mean, bias, sample SD, RMSE, percentage complete as a fraction, and Monte Carlo standard errors. Coverage uses nominal 95% Wald intervals based on the held-out score SD divided by the square root of sample size. IPW is included for point estimation only.
* data/contrasts.csv gives paired differences and percentage reductions. Let a and b denote sequential and comparator RMSE. Positive reductions favor sequential estimation. The difference is b − a, and the percentage reduction is 100 × (1 − a/b). For paired squared errors u and v, the delta-method Monte Carlo standard error of the reduction is the sample SD of 100 × [a v/(2 b³) − u/(2 a b)] divided by the square root of 1,000. The pointwise 95% intervals describe simulation uncertainty in these comparisons.
