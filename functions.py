# Functions and settings used by the notebooks.

import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from collinearity import SelectNonCollinear
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, fbeta_score, make_scorer,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedGroupKFold, cross_val_predict,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from xgboost import XGBClassifier


DATA_DIR = Path("data")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

# split_col: 1 = training, 0 = test (temporal splits only)
DATA = {
    "random":             {"file": "casino14.csv",       "split_col": None},
    "temporal_common":    {"file": "casino14_common.csv",  "split_col": "sample"},
    "temporal_classwise": {"file": "casino14_classwise.csv", "split_col": "sample"},
}

STRATEGIES = ["baseline", "baseline_threshold", "russmote", "smoteenn", "rusrose"]
RESAMPLING = ["russmote", "smoteenn", "rusrose"]
NAMES = {"baseline": "Baseline (t = 0.5)", "baseline_threshold": "Baseline (t optimized)",
         "russmote": "RusSMOTE", "smoteenn": "SMOTEENN", "rusrose": "RusRose"}

SEED = 42
N_ITER = 200
N_BOOT = 2000

param_grid = {
    "xgbclassifier__n_estimators": Integer(100, 3000),
    "xgbclassifier__learning_rate": Real(0.01, 0.2, prior="log-uniform"),
    "xgbclassifier__max_depth": Integer(3, 15),
    "xgbclassifier__min_child_weight": Integer(1, 10),
    "xgbclassifier__subsample": Real(0.5, 1.0),
    "xgbclassifier__gamma": Real(0.5, 1.0),
    "xgbclassifier__colsample_bytree": Real(0.5, 1.0),
    "xgbclassifier__scale_pos_weight": Real(0.5, 1.5),
}

scorers = {
    "precision": make_scorer(precision_score, zero_division=1),
    "recall": make_scorer(recall_score, zero_division=1),
    "f2": make_scorer(fbeta_score, beta=2, zero_division=1),
    "f1": make_scorer(f1_score, zero_division=1),
}
f2_scorer = make_scorer(fbeta_score, beta=2, zero_division=1)

metrics = {
    "F2": lambda yt, yp, pr: fbeta_score(yt, yp, beta=2, zero_division=1),
    "F1": lambda yt, yp, pr: f1_score(yt, yp, zero_division=1),
    "Recall": lambda yt, yp, pr: recall_score(yt, yp, zero_division=1),
    "Accuracy": lambda yt, yp, pr: accuracy_score(yt, yp),
    "Precision": lambda yt, yp, pr: precision_score(yt, yp, zero_division=1),
    "AUROC": lambda yt, yp, pr: roc_auc_score(yt, pr),
    "AUPRC": lambda yt, yp, pr: average_precision_score(yt, pr),
}

# Feature names as in Appendix A
rename_map = {
    "anzahl_sitzungen_range": "Number of sessions",
    "anzahl_einzahlungen_range": "Number of deposits",
    "smean_anzahl_einzahlungen_range": "Session-average number of deposits",
    "anteil_we_einzahlungen_range": "Share of deposits at weekends",
    "anteil_nachteinzahlungen_range": "Share of night-time deposits",
    "anzahl_auszahlungen_range": "Number of withdrawals",
    "smean_anzahl_ausz_suc_range": "Session-average number of withdrawals",
    "summe_einzahlungen_ses_range": "Deposited amount [€]",
    "smean_summe_einzahlungen_range": "Session-average amount of deposits [€]",
    "summe_auszahlungen_ses_range": "Withdrawn amount [€]",
    "smean_summe_auszahlungen_range": "Session-average amount of withdrawals [€]",
    "realgewinnverlust_range": "Monetary profit-loss without bonuses in real money [€]",
    "anzahl_acc_depletion_range": "Number of account depletions (account balance < €1)",
    "smean_anzahl_acc_depletion_range": "Session-average number of account depletions",
    "summe_delta_gewinn_einsatz_range": "Amount of delta between \n winnings and stake [€]",
    "smean_delta_gewinn_einsatz_range": "Session-average amount of delta \n between winnings and stake [€]",
    "mean_delta_gewinn_einsatz_range": "Game-average amount of delta between winnings and stake [€]",
    "summe_bonus_range": "Amount of bonus [€]",
    "smean_summe_bonus_range": "Session-average amount of bonus [€]",
    "anzahl_spiele_range": "Number of games played",
    "smean_anzahl_spiele_range": "Session-average number of games played",
    "anzahl_nachtspiele_range": "Number of night games",
    "anteil_nachtspiele_range": "Share of night games in all games",
    "anzahl_we_spiele_range": "Number of weekend games",
    "anteil_we_spiele_range": "Share of weekend games in all games",
    "anzahl_spielrunden_range": "Number of spins",
    "smean_anzahl_spielrunden_range": "Session-average number of spins",
    "anzahl_pl_spiel_range": "Number of parallel games",
    "spielzeit_range": "Gambling time [min]",
    "anteil_nachtspielzeit_range": "Share of night gambling time",
    "anteil_we_spielzeit_range": "Share of gambling time at weekends",
    "smean_spielzeit_range": "Session-average gambling time [min]",
    "mean_spielzeit_range": "Game-average gambling time [min]",
    "dauer_pause_min_range": "Intra-session  \n between games [min]",
    "smean_dauer_pause_min_range": "Session-average intra-session break \n time between games [min]",
    "anzahl_game_change_range": "Number of game changes",
    "smean_anzahl_game_change_range": "Session-average number of game changes",
    "anzahl_spielname_range": "Number of unique games",
    "summe_einsatz_range": "Stake amount [€]",
    "smean_summe_einsatz_range": "Session-average stake amount [€]",
    "mean_einsatz_range": "Game-average stake amount [€]",
    "last_kontostand_range": "Last observed account balance [€]",
    "anzahl_panic_button_range": "Number of times the panic button is pressed",
    "anzahl_anbieter_range": "Number of providers with gambling activity",
    "anzahl_spieltage_range": "Number of days with gambling activity",
    "bin_limit_range": "Deposit limit set (yes = 1, no = 0)",
    "anteil_einzses_range": "Share of sessions with more than one deposit in all sessions",
}


# Data --------------------------------------------------------------------

def load_data(split="random"):
    file, split_col = DATA[split]["file"], DATA[split]["split_col"]
    data = pd.read_csv(DATA_DIR / file, sep=",", encoding="unicode_escape")
    y = data["selbst_sperre"]

    if split_col is None:
        X = data.drop(columns="selbst_sperre")
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2,
                                                            random_state=0)
    else:
        X = data.drop(columns=["selbst_sperre", "sample", "anfang"])
        train = data[split_col] == 1
        X_train, X_test = X[train].reset_index(drop=True), X[~train].reset_index(drop=True)
        y_train, y_test = y[train].reset_index(drop=True), y[~train].reset_index(drop=True)

    print(f"Features: {X.shape[1]}")
    print(f"Train: n = {len(y_train)}, VSE = {y_train.sum()} ({y_train.mean():.2%})")
    print(f"Test:  n = {len(y_test)}, VSE = {y_test.sum()} ({y_test.mean():.2%})")
    return X_train, X_test, y_train, y_test


# Pipelines ---------------------------------------------------------------

def get_resample_target(y_train):
    # Half the majority class of an outer training fold (4/5 of the training set). The same
    # number is used in the inner folds and for the final model.
    n_major = int((np.asarray(y_train) == 0).sum())
    return math.floor(math.floor(n_major - n_major / 5) * 0.5)


def resampling_steps(strategy, resample_target):
    if strategy == "russmote":
        return [("under", RandomUnderSampler(sampling_strategy={0: resample_target}, random_state=SEED)),
                ("over", SMOTE(sampling_strategy={1: resample_target}, random_state=SEED))]
    if strategy == "rusrose":
        return [("under", RandomUnderSampler(sampling_strategy={0: resample_target}, random_state=SEED)),
                ("over", RandomOverSampler(sampling_strategy={1: resample_target}, random_state=SEED))]
    if strategy == "smoteenn":
        return [("over", SMOTEENN(random_state=SEED))]
    return []  # baselines


def selector():
    return SelectNonCollinear(correlation_threshold=0.71, scoring=f_classif)


def xgb_pipeline(strategy, resample_target, **params):
    model = XGBClassifier(eval_metric="logloss", random_state=SEED, **params)
    return Pipeline([("selectnoncollinear", selector()),
                     *resampling_steps(strategy, resample_target),
                     ("xgbclassifier", model)])


def cv5():
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=SEED)


def get_selected_cols(pipeline, columns):
    mask = pipeline.named_steps["selectnoncollinear"].mask_
    return [col for col, keep in zip(columns, mask) if keep]


def f2_threshold(estimator, X, y, cv):
    # threshold that maximises F2 on out-of-fold predictions
    prob = cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y, prob)
    f = 5 * p[:-1] * r[:-1] / np.clip(4 * p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f)])


def predict_xgb(pipeline, selected_cols, X, threshold=None):
    # Samplers only act during fitting. Without a threshold, XGBoost's predict (p > 0.5) is used.
    model = pipeline.named_steps["xgbclassifier"]
    X_sel = X[selected_cols].values
    y_prob = model.predict_proba(X_sel)[:, 1]
    y_pred = model.predict(X_sel) if threshold is None else (y_prob >= threshold).astype(int)
    return y_pred, y_prob


# XGBoost -----------------------------------------------------------------

def nested_cv(X_train, y_train, strategy, n_iter=N_ITER):
    resample_target = get_resample_target(y_train)
    pipeline = xgb_pipeline(strategy, resample_target)
    with_threshold = strategy == "baseline_threshold"
    outer_cv, inner_cv = cv5(), cv5()

    outer_scores = []
    start_time = datetime.now()
    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_train, y_train), start=1):
        X_tr, X_te = X_train.iloc[train_idx], X_train.iloc[test_idx]
        y_tr, y_te = y_train.iloc[train_idx], y_train.iloc[test_idx]

        # threshold baseline: hyperparameters by AUPRC, threshold by F2 afterwards
        search = BayesSearchCV(
            estimator=pipeline,
            search_spaces=param_grid,
            scoring={"auprc": "average_precision", **scorers} if with_threshold else scorers,
            refit="auprc" if with_threshold else "f2",
            n_iter=n_iter,
            n_points=1,
            cv=inner_cv,
            n_jobs=-1,
            random_state=1,
            verbose=0,
        )
        search.fit(X_tr.values, y_tr.values)
        best_model = search.best_estimator_

        thr = f2_threshold(best_model, X_tr.values, y_tr.values, inner_cv) if with_threshold else None
        y_pred, y_prob = predict_xgb(best_model, get_selected_cols(best_model, X_train.columns), X_te, thr)

        scores = {m: f(y_te, y_pred, y_prob) for m, f in metrics.items()}
        outer_scores.append({"fold": fold, **scores, "threshold": thr, "params": dict(search.best_params_)})
        print(f"Fold {fold}: F2 = {scores['F2']:.4f}, AUPRC = {scores['AUPRC']:.4f}")

    print(f"Duration: {datetime.now() - start_time}")
    outer_scores = pd.DataFrame(outer_scores)
    best = outer_scores.loc[outer_scores["F2"].idxmax()]
    print(f"Best model from fold {best['fold']} (F2 = {best['F2']:.4f})")
    return outer_scores, best["params"]


def fit_final(X_train, y_train, strategy, best_params):
    final_params = {k.replace("xgbclassifier__", ""): v for k, v in best_params.items()}
    final_pipeline = xgb_pipeline(strategy, get_resample_target(y_train), **final_params)
    final_pipeline.fit(X_train.values, y_train.values)

    threshold = None
    if strategy == "baseline_threshold":
        threshold = f2_threshold(final_pipeline, X_train.values, y_train.values, cv5())
        print(f"Final threshold: {threshold:.3f}")

    return {"final_pipeline": final_pipeline, "final_params": final_params, "threshold": threshold,
            "selected_cols_final": get_selected_cols(final_pipeline, X_train.columns)}


def model_file(strategy, split="random"):
    return MODEL_DIR / f"xgb_{strategy}_{split}.pkl"


def load_model(strategy, split="random"):
    res = joblib.load(model_file(strategy, split))
    return res, res["final_pipeline"].named_steps["xgbclassifier"], res["selected_cols_final"]


# Bootstrap ---------------------------------------------------------------

def bootstrap_ci(y_true, preds, n_boot=N_BOOT, alpha=0.05, seed=SEED):
    # preds: {model: (y_pred, y_prob)}. All models use the same stratified bootstrap samples,
    # so the returned samples can be used for paired differences.
    y_true = np.asarray(y_true)
    preds = {k: (np.asarray(yp), np.asarray(pr)) for k, (yp, pr) in preds.items()}
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]

    boot = {k: {m: np.empty(n_boot) for m in metrics} for k in preds}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                              rng.choice(idx_neg, len(idx_neg), replace=True)])
        for k, (yp, pr) in preds.items():
            for m, f in metrics.items():
                boot[k][m][b] = f(y_true[idx], yp[idx], pr[idx])

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    rows = []
    for m, f in metrics.items():
        row = {"Metric": m}
        for k, (yp, pr) in preds.items():
            lo, hi = np.percentile(boot[k][m], q)
            row[k] = f"{f(y_true, yp, pr):.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Metric"), boot


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_differences(y_true, preds, boot, ref="XGBoost", alpha=0.05):
    # difference = model - XGBoost; p-values two-sided, Holm-adjusted within each metric
    y_true = np.asarray(y_true)
    others = [k for k in preds if k != ref]
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    rows = []
    for m, f in metrics.items():
        block = []
        for k in others:
            diff = boot[k][m] - boot[ref][m]
            lo, hi = np.percentile(diff, q)
            block.append({"Metric": m, "Model": k,
                          "Difference": f(y_true, *preds[k]) - f(y_true, *preds[ref]),
                          "CI lower": lo, "CI upper": hi,
                          "p": min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))})
        for row, p_holm in zip(block, holm([r["p"] for r in block])):
            row["p (Holm)"] = p_holm
        rows += block
    return pd.DataFrame(rows)


# Comparison models -------------------------------------------------------

class_weights = [{0: 1, 1: w} for w in np.round(np.linspace(0.5, 1.5, 20), 2)]


def fit_direct_tree(X_train, y_train, strategy, cv_folds=10):
    pipe = Pipeline([("selectnoncollinear", selector()),
                     *resampling_steps(strategy, get_resample_target(y_train)),
                     ("tree", DecisionTreeClassifier(max_depth=3, random_state=17))])
    grid = {"tree__class_weight": class_weights,
            "tree__min_samples_leaf": [1, 5, 10, 20, 40],
            "tree__min_impurity_decrease": [0, 0.0001, 0.0002, 0.0005, 0.001]}
    search = GridSearchCV(pipe, grid, scoring=f2_scorer, cv=cv_folds, n_jobs=-1)
    search.fit(X_train.values, np.asarray(y_train))
    best = search.best_estimator_
    return {"model": best.named_steps["tree"],
            "selected_cols": get_selected_cols(best, X_train.columns),
            "params": search.best_params_}


def fit_elastic_net(X_train, y_train, strategy, cv_folds=10):
    pipe = Pipeline([("selectnoncollinear", selector()),
                     ("scaler", StandardScaler()),
                     *resampling_steps(strategy, get_resample_target(y_train)),
                     ("logreg", LogisticRegression(penalty="elasticnet", solver="saga",
                                                   max_iter=10000, random_state=SEED))])
    grid = {"logreg__C": np.logspace(-3, 2, 10),
            "logreg__l1_ratio": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "logreg__class_weight": class_weights}
    search = GridSearchCV(pipe, grid, scoring=f2_scorer, cv=cv_folds, n_jobs=-1)
    search.fit(X_train.values, np.asarray(y_train))
    best = search.best_estimator_
    # scaler and model only; the samplers are not needed for prediction
    model = Pipeline([("scaler", best.named_steps["scaler"]), ("logreg", best.named_steps["logreg"])])
    return {"model": model,
            "selected_cols": get_selected_cols(best, X_train.columns),
            "params": search.best_params_}


# Surrogate trees ---------------------------------------------------------

def fit_surrogate(X, y_pseudo, groups=None, max_depth=3, cv_folds=10):
    # grid search over class weight and ccp_alpha (from the pruning path), scored by fidelity-F1.
    # groups keeps duplicates of a bootstrap sample in the same fold.
    X, y_pseudo = np.asarray(X), np.asarray(y_pseudo)
    base_tree = DecisionTreeClassifier(max_depth=max_depth, random_state=SEED).fit(X, y_pseudo)
    ccp_alphas = base_tree.cost_complexity_pruning_path(X, y_pseudo).ccp_alphas[:-1]
    if len(ccp_alphas) == 0:
        ccp_alphas = np.array([0.0])

    grid = {"class_weight": [{0: 1, 1: w} for w in range(1, 11)], "ccp_alpha": ccp_alphas}
    cv = StratifiedGroupKFold(n_splits=cv_folds) if groups is not None else cv_folds
    search = GridSearchCV(DecisionTreeClassifier(max_depth=max_depth, random_state=SEED), grid,
                          scoring=make_scorer(fbeta_score, beta=1, zero_division=1),
                          cv=cv, n_jobs=-1)
    search.fit(X, y_pseudo, groups=groups)
    return search.best_estimator_


surrogate_metrics = {
    "Fidelity-F1": lambda yt, ys, yx: f1_score(yx, ys, zero_division=1),
    "Fidelity": lambda yt, ys, yx: np.mean(ys == yx),
    "F2": lambda yt, ys, yx: fbeta_score(yt, ys, beta=2, zero_division=1),
    "F1": lambda yt, ys, yx: f1_score(yt, ys, zero_division=1),
    "Recall": lambda yt, ys, yx: recall_score(yt, ys, zero_division=1),
    "Accuracy": lambda yt, ys, yx: accuracy_score(yt, ys),
}


def bootstrap_surrogate_ci(y_true, y_sur, y_xgb, n_boot=N_BOOT, alpha=0.05, seed=SEED):
    y_true, y_sur, y_xgb = map(np.asarray, (y_true, y_sur, y_xgb))
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    boot = {m: np.empty(n_boot) for m in surrogate_metrics}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                              rng.choice(idx_neg, len(idx_neg), replace=True)])
        for m, f in surrogate_metrics.items():
            boot[m][b] = f(y_true[idx], y_sur[idx], y_xgb[idx])

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    tab = {m: f"{f(y_true, y_sur, y_xgb):.3f} [{np.percentile(boot[m], q[0]):.3f}, "
              f"{np.percentile(boot[m], q[1]):.3f}]" for m, f in surrogate_metrics.items()}
    tab["Confusion matrix"] = str(confusion_matrix(y_true, y_sur).tolist())
    return pd.Series(tab)


def path_table(tree, X_test_sel, y_test, feature_names):
    # One row per decision path, evaluated with the true test labels. Two sibling leaves with
    # the same predicted class are merged, since that split does not change the prediction.
    t = tree.tree_
    y_true = np.asarray(y_test)
    y_sur = tree.predict(np.asarray(X_test_sel))
    leaf = tree.apply(np.asarray(X_test_sel))
    is_leaf = lambda n: t.children_left[n] == t.children_right[n]
    pred = lambda n: int(tree.classes_[np.argmax(t.value[n][0])])

    paths = []

    def recurse(node, conds):
        left, right = t.children_left[node], t.children_right[node]
        if is_leaf(node):
            paths.append((conds, [node], pred(node)))
        elif is_leaf(left) and is_leaf(right) and pred(left) == pred(right):
            paths.append((conds, [left, right], pred(left)))
        else:
            name = rename_map.get(feature_names[t.feature[node]], feature_names[t.feature[node]])
            thr = round(float(t.threshold[node]), 2)
            recurse(left, conds + [f"{name} ≤ {thr}"])
            recurse(right, conds + [f"{name} > {thr}"])

    recurse(0, [])

    rows = []
    for conds, leaves, p in paths:
        m = np.isin(leaf, leaves)
        n, n_vse = int(m.sum()), int(y_true[m].sum())
        share = n_vse / n if n else np.nan
        correct = int((y_sur[m] == y_true[m]).sum())
        rows.append({"Prediction": "VSE" if p == 1 else "No VSE", "Rule": " AND ".join(conds),
                     "n": n, "% of test set": 100 * n / len(y_true),
                     "Correct": correct, "Incorrect": n - correct,
                     "Gini": 1 - share ** 2 - (1 - share) ** 2,
                     "% of all VSE": 100 * n_vse / y_true.sum()})
    tab = pd.DataFrame(rows)
    tab["order"] = tab["Prediction"].map({"VSE": 0, "No VSE": 1})
    return tab.sort_values(["order", "n"], ascending=[True, False]).drop(columns="order").reset_index(drop=True)


# Surrogate stability -----------------------------------------------------

def tree_splits(tree, feature_names):
    # position '' = root, 'L' = left child (<= threshold), 'R' = right child, 'LR' etc.
    t = tree.tree_
    splits = {}

    def recurse(node, pos):
        if t.children_left[node] == t.children_right[node]:
            return
        splits[pos] = (feature_names[t.feature[node]], float(t.threshold[node]))
        recurse(t.children_left[node], pos + "L")
        recurse(t.children_right[node], pos + "R")

    recurse(0, "")
    return splits


def bootstrap_surrogate_stability(surrogate_tree, xgb_model, X_train_sel, X_test_sel, y_test,
                                  feature_names, n_boot=1000, alpha=0.05, seed=SEED):
    # XGBoost, its pseudo-labels, the features and the test set stay fixed. The surrogate is
    # rebuilt on bootstrap samples of the training set, drawn within each pseudo-label class.
    X_tr, X_te, y_true = np.asarray(X_train_sel), np.asarray(X_test_sel), np.asarray(y_test)
    y_pseudo = xgb_model.predict(X_tr)
    y_xgb = xgb_model.predict(X_te)
    y_orig = surrogate_tree.predict(X_te)
    orig_splits = tree_splits(surrogate_tree, feature_names)
    name = lambda f: rename_map.get(f, f)

    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y_pseudo == 1)[0], np.where(y_pseudo == 0)[0]
    results = []
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                              rng.choice(idx_neg, len(idx_neg), replace=True)])
        tree_b = fit_surrogate(X_tr[idx], y_pseudo[idx], groups=idx)
        y_b = tree_b.predict(X_te)
        results.append({"splits": tree_splits(tree_b, feature_names),
                        "Agreement with original tree": np.mean(y_b == y_orig),
                        **{m: f(y_true, y_b, y_xgb) for m, f in surrogate_metrics.items()}})
        if (b + 1) % 50 == 0:
            print(f"{b + 1}/{n_boot}")

    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    # splits of the original tree
    rows = []
    for pos, (feat, thr) in orig_splits.items():
        same = [r["splits"][pos][1] for r in results
                if pos in r["splits"] and r["splits"][pos][0] == feat]
        rows.append({"Position": pos or "root", "Feature": name(feat), "Threshold": thr,
                     "Same feature at same position (%)": 100 * len(same) / n_boot,
                     "Feature anywhere (%)": 100 * np.mean([feat in {f for f, _ in r["splits"].values()}
                                                            for r in results]),
                     "Median threshold": np.median(same) if same else np.nan,
                     "Lower": np.percentile(same, q[0]) if same else np.nan,
                     "Upper": np.percentile(same, q[1]) if same else np.nan})
    split_tab = pd.DataFrame(rows)

    # selection frequency of all features
    anywhere, root, top = Counter(), Counter(), Counter()
    for r in results:
        anywhere.update({f for f, _ in r["splits"].values()})
        if "" in r["splits"]:
            root[r["splits"][""][0]] += 1
        top.update({f for p, (f, _) in r["splits"].items() if len(p) <= 1})
    feature_tab = pd.DataFrame([{"Feature": name(f), "In tree (%)": 100 * anywhere[f] / n_boot,
                                 "Root (%)": 100 * root[f] / n_boot,
                                 "Levels 1-2 (%)": 100 * top[f] / n_boot}
                                for f in anywhere]).sort_values("In tree (%)", ascending=False)

    # predictions and performance on the test set
    rows = []
    for m in [*surrogate_metrics, "Agreement with original tree"]:
        vals = [r[m] for r in results]
        rows.append({"Metric": m, "Median": np.median(vals),
                     "Lower": np.percentile(vals, q[0]), "Upper": np.percentile(vals, q[1])})
    perf_tab = pd.DataFrame(rows).set_index("Metric")

    raw = pd.DataFrame([{k: v for k, v in r.items() if k != "splits"}
                        | {f"split_{p or 'root'}": f"{name(s[0])} <= {s[1]:.3f}"
                           for p, s in r["splits"].items()} for r in results])
    return split_tab, feature_tab, perf_tab, raw
