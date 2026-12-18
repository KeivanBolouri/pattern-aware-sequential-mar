# Continuous and multistage simulations

*Efficient estimation and the cost of complete-case coarsening under monotone sequential MAR*  
Keivan Bolouri

## What this archive contains

| Manuscript location | Materials | Where to start |
| --- | --- | --- |
| Section 6.6 and Appendix E, Tables A–C | Continuous first confounder, fitted estimators, imputation and robustness checks | [Continuous simulation instructions](supplement/README.md) |
| Appendix F, Table D and Figure 3 | One to five recording stages and a comparison with the five confounders held fixed | [Multistage instructions](supplement/multistage/README.md) |

Both experiments use synthetic data. The CSV files contain replicate estimates and summary measures. For the earlier simulations, see the [original study](../README.md#original-study). [Figure 3](figures/CJS_Stage_Figure.pdf) shows the three fitted methods by recording stage.

## Check the archived results

From the repository root, run `cd revision`. Keep the directory structure intact. Use Python 3.12.16 with the versions listed in the requirements files. The multistage requirements also include the dependencies for the continuous simulation. Run the following commands from the directory containing this README, preferably in a fresh virtual environment.

```sh
python -m pip install -r supplement/multistage/requirements.txt
python supplement/verify.py
python supplement/multistage/verify_multistage.py
python supplement/multistage/figure.py
```

The first check reads 4,000 continuous simulation rows and compares the results with Tables A–C. The second uses 8,000 rows for the growing design and 2,000 for the fixed design to check Table D, 54 summaries and 36 paired contrasts. The files `appendix_e.tex` and `appendix_f.tex` contain the manuscript table rows read by these checks. They are data for the verification programs and do not need to be compiled.

The last command builds Figure 3 from the archived data and writes `CJS_Stage_Figure.pdf` and `empirical_ranges.csv` to `supplement/multistage/build/`. The plotting fonts and their license are in `supplement/multistage/fonts/`.

## Reproduce the simulations from their seeds

Run the following commands from the directory containing this README. They save new results in separate folders so the archived CSV files remain intact. The number of workers can be reduced via `--jobs` without changing the seeds.

```sh
cd supplement
python experiment.py --reps 1000 --jobs 4 --out reproduced
python verify.py reproduced
cd multistage
python growing.py --jobs 6 --out reproduced
python fixed/simulate.py --jobs 6 --out reproduced_fixed
python analyze.py reproduced reproduced_fixed
python verify_multistage.py reproduced reproduced_fixed
```

The two linked instruction files describe the models, seed sequences, column names and uncertainty calculations. Minor differences in the last digits can occur across computing platforms.
