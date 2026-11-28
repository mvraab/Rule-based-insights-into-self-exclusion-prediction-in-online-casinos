# Lost in the forest? Rule-based insights into self-exclusion prediction in online casinos

Analysis code for the paper of the same name (https://dx.doi.org/10.2139/ssrn.5911085, under review).

The study predicts voluntary self-exclusion (VSE) from 14-day windows of behavioral tracking data
of 7,648 online slot gamblers (SAFE server, Schleswig-Holstein, 2020–2022). XGBoost models are
trained with three hybrid resampling strategies and two baselines without resampling, approximated
by surrogate decision trees of depth 3 and compared with a directly trained decision tree and an
elastic net logistic regression.

## Data

The data were provided by the Ministry of the Interior of Schleswig-Holstein, which collected them
from licensed providers within the SAFE server framework. The raw data nor data derived from them can be shared. The code expects the following files in `data`:

|File|Content|
|-|-|
|`casino14.csv`|one row per gambler: pseudonym, outcome `selbst_sperre` (1 = VSE), 47 features|
|`casino14_common.csv`|as above, plus `sample` (1 = training, 0 = test) for the temporal split with a common cutoff|
|`casino14_classwise.csv`|as above, with the class-wise temporal split|

Variable names are the German names used in our data. `rename_map` in `functions.py` gives the English label of each feature as in Appendix A of the paper.

## Code

Run the notebooks in this order. All settings (seeds, search spaces, file locations) are in
`functions.py`.

|Notebook|Content|Paper|
|-|-|-|
|`01_xgboost_training.ipynb`|nested cross-validation and final XGBoost model, one run per strategy and split||
|`02_xgboost_evaluation.ipynb`|test-set metrics with bootstrap CIs, hyperparameters, precision-recall curves|Table 2, Table D.1, Table B.1, Figure C.1|
|`03_surrogate_trees.ipynb`|surrogate trees, fidelity, decision paths|Table 4, Figures 2–4, Table 5|
|`04_surrogate_stability.ipynb`|bootstrap stability of the surrogate trees|Appendix F|
|`05_comparison_models.ipynb`|direct decision tree, elastic net, paired bootstrap comparison with XGBoost|Table 3, Appendix E|

Models are saved to `models`, tables and figures to `results`.

## Environment

Python 3.13.9 with scikit-learn 1.6.1, imbalanced-learn 0.14.0, xgboost 3.0.1,
scikit-optimize 0.10.2 and collinearity 0.6.1. The full environment is in `environment.yml`.

All random steps use fixed seeds (see `functions.py`).

## Contact

Questions about the data, code, or results are welcome: marvin.raab@uni-hohenheim.de

## License

MIT. See `LICENSE`.

