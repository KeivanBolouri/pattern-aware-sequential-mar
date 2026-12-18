# Continuous first confounder simulation

These programs reproduce the additional experiment reported in Section 6.6 and Appendix E. The verification program reads Tables A–C directly from the LaTeX file `../appendix_e.tex`. Keep the supplement in its original location relative to that file.

## Reproducing the results

The reference run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this directory run the following commands. The new output folder keeps the archived results intact.

~~~sh
python -m pip install -r requirements.txt
python experiment.py --reps 1000 --jobs 4 --out reproduced
python verify.py reproduced
~~~

To check the archived results without rerunning the simulation, use `python verify.py`. This check uses only the Python standard library.

## Study design

See Section 6.6 for the probability models. The base seed is 20261218. NumPy default_rng uses a seed sequence of the base seed, sample size, replicate number and stream. Stream 0 generates the common full data, response uniforms and fold labels. Streams 1 and 2 generate the donor draws for the two recording mechanisms. The design has two independent sets of 1,000 full-data samples at n = 2,500 and 5,000. Applying both mechanisms to each sample gives 4,000 rows. Pair comparisons within sample size and replicate. A row is one dataset under one mechanism.

The first recording probability is evaluated for everyone. The second is conditional on the first record being available. Missing values are explicitly masked before estimation. The fitted methods use five random folds, training on the other four. Apart from the separately identified oracle diagnostics, no true nuisance functions enter the fitted methods. The second-stage logistic regression includes the treatment-by-L1 contrast in both scenarios, with true coefficient zero under common validity. The estimated treatment probabilities are clipped to [0.01, 0.99] and response probabilities to [0.01, 1]. Outcome and projection fits are unpenalized least squares. The regressions differ from the original spline implementation because the new baseline, outcome and second confounder are discrete and L1 is continuous.

The imputation estimator draws missing L1 within each W,A,Y stratum, then imputes missing L2 from a uniform choice among five nearest complete donors by L1 in that stratum. Each of 20 completed datasets gives a standardized difference from separate linear outcome regressions by treatment arm. The point estimates are averaged. The comparison makes no inference claim for these donor draws.

## Files and column definitions

- `results/replicates.csv` holds all estimates and pattern shares. The columns ending in _se are standard errors for the two fitted augmented estimators.
- `results/summary.csv` holds the mean, bias, sample SD, RMSE and bias MCSE for each configuration. Where reported, coverage uses the empirical score standard error from Equation (13) and the multiplier 1.96. Empty fields indicate that a metric was not evaluated.
- `results/paired.csv` reports left minus right differences. For RMSE, the paired delta-method MCSE is computed by first dividing each method’s squared errors by twice its RMSE. The sample SD of the paired differences of these scaled values is divided by the square root of the replicate count.
- `results/population.csv` reports sums over discrete variables and 96-point Gauss–Legendre quadrature over L1. The program checks agreement at 192 nodes within 1e-10 and verifies Equation (19) under common validity. The coarsened variance bound and gap are left blank when the assumptions for the comparison fail.
- `verify.py` checks the replicate count, key identities, computed summaries and every displayed entry in Tables A–C. It also verifies the two-law example with exact fractions.

### Estimator names

| Column or prefix | Interpretation |
| --- | --- |
| IPW_history, IPW_marginal | Averages of true SG/c and SG/rho, holding the full-data causal score fixed. |
| estimated_IPW_G | Average of the fitted causal score weighted by the inverse product of the fitted response probabilities on complete records. |
| sequential, coarsened | Fitted augmented estimators for Table A. |
| imputation | Sequential donor imputation followed by outcome standardization. |
| oracle_seq, aug_marginal | True sequential score and marginally weighted score augmented with the true Q0. |
| omit_e, omit_mu, omit_both | Fitted members of the causal pair that omit L1 in Table B. Both response models retain the specified predictors. |
| flat_projections | Fitted sensitivity check with both projections set to the same training complete-case score mean. |
| fixed_* | Each suffix names the correct component of each pair. These are controlled scores for Table C at gamma = 1.5. Blank values at gamma = 0 indicate that the diagnostic was not run there. |
| fail_causal, fail_stage1, fail_stage2 | Both members of the named pair are replaced by the stated working alternatives. At gamma = 0, m equals pi2, so the stage-two alternative only breaks both components at gamma = 1.5. |

Fixed scores use population information to isolate the algebra of Corollary 1. Their projection functions are for the working causal pseudo-outcome, which can differ from the true score. In the failure check for stage two, setting the first projection given L1 equal to Q0 and replacing pi2 by m reproduces the marginally weighted augmented estimator. This is checked for every replicate.
