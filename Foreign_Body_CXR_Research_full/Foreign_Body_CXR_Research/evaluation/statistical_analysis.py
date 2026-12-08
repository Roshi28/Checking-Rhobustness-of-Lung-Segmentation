"""Statistics that respect clustering: many synthetic variants come from ONE original image, so variants are
NOT independent. We therefore (a) aggregate to one value per original image for paired tests, (b) use
random-intercept mixed models (random effect = original image), and (c) use cluster bootstrap CIs
(resampling original images, not variants)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import config

METRICS = ["Dice", "IoU", "HD95", "NSD"]
FACTORS = ["shape", "size", "opacity", "orientation", "quadrant", "distance_category"]


def cluster_bootstrap_ci(values, clusters, n_boot=None, level=None, seed=0, stat="mean"):
    """Percentile CI of the mean of `values`, resampling whole clusters (original images)."""
    n_boot = n_boot or config.N_BOOTSTRAP
    level = level or config.CI_LEVEL
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return float("nan"), float("nan")
    ids, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    if len(ids) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    from statsmodels.stats.multitest import multipletests
    out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def fdr_bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    from statsmodels.stats.multitest import multipletests
    out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def _mixed(df, formula, groups="original_id", reml=True):
    """Random-intercept model. The response is standardised (SD = 1) for numerical stability; callers rescale."""
    import statsmodels.formula.api as smf
    df = df.copy()
    ycol = formula.split("~")[0].strip()
    sd = float(df[ycol].std(ddof=1))
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("response has zero variance")
    df[ycol] = (df[ycol] - df[ycol].mean()) / sd if "~ 1" not in formula else df[ycol] / sd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(formula, df, groups=df[groups]).fit(reml=reml, method=["lbfgs", "powell"])
    fit._y_sd = sd
    return fit


def _ok_ci(lo, hi):
    return np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) < 50


def paired_tests(paired: pd.DataFrame, metric: str) -> dict:
    """Original vs modified for one metric. Primary test: one mean per ORIGINAL image."""
    o, m, d = f"{metric}_original", f"{metric}_modified", f"{metric}_diff"
    sub = paired.dropna(subset=[o, m])
    res = {"metric": metric, "n_variants": len(sub), "n_originals": sub["original_id"].nunique()}
    if len(sub) == 0:
        return {**res, "status": "no valid data"}
    per = sub.groupby("original_id")[[o, m]].mean()
    diff = per[m] - per[o]
    n = len(diff)
    res.update(mean_original=float(per[o].mean()), mean_modified=float(per[m].mean()), mean_diff=float(diff.mean()),
               sd_diff_between_originals=float(diff.std(ddof=1)) if n > 1 else float("nan"))
    lo, hi = cluster_bootstrap_ci(sub[d], sub["original_id"], seed=1)
    res.update(ci_low_cluster_bootstrap=lo, ci_high_cluster_bootstrap=hi)
    if n >= 2:
        t = stats.ttest_rel(per[m], per[o])
        res.update(paired_t_stat=float(t.statistic), paired_t_p=float(t.pvalue),
                   cohens_dz=float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else float("nan"))
        if (diff != 0).any():
            w = stats.wilcoxon(per[m], per[o], zero_method="wilcox")
            res.update(wilcoxon_stat=float(w.statistic), wilcoxon_p=float(w.pvalue))
            nz = diff[diff != 0]
            ranks = stats.rankdata(nz.abs())
            rpos, rneg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
            res["rank_biserial_r"] = float((rpos - rneg) / (rpos + rneg))
        else:
            res.update(wilcoxon_p=1.0, rank_biserial_r=0.0)
    if res["n_originals"] >= 3 and len(sub) > res["n_originals"]:
        try:
            fit = _mixed(sub, f"{d} ~ 1")
            ci = fit.conf_int().loc["Intercept"]
            if _ok_ci(ci[0], ci[1]) and np.isfinite(fit.pvalues["Intercept"]):
                k = fit._y_sd
                res.update(mixed_intercept=float(fit.params["Intercept"]) * k, mixed_ci_low=float(ci[0]) * k,
                           mixed_ci_high=float(ci[1]) * k, mixed_p=float(fit.pvalues["Intercept"]))
            else:
                res["mixed_status"] = "not estimable (random-effect variance on boundary / too few clusters)"
        except Exception as e:
            res["mixed_status"] = f"failed: {type(e).__name__}"
    res["status"] = "ok"
    res["interpretation"] = interpret_paired(res)
    return res


def interpret_paired(r: dict) -> str:
    metric, md = r["metric"], r.get("mean_diff", float("nan"))
    worse = (md > 0) if metric == "HD95" else (md < 0)
    direction = "worse" if worse else "better (or unchanged)"
    txt = (f"After inserting foreign bodies, mean {metric} changed by {md:+.4f} on average per original image "
           f"(modified minus original), i.e. segmentation was {direction}. ")
    p = r.get("wilcoxon_p", r.get("paired_t_p", float("nan")))
    if r["n_originals"] < 6:
        txt += (f"Only {r['n_originals']} original images are available, so the smallest possible Wilcoxon p-value is above 0.05; "
                "significance cannot be demonstrated with this sample size. ")
    elif np.isfinite(p):
        txt += (f"The difference is {'statistically significant' if p < config.ALPHA else 'not statistically significant'} "
                f"(Wilcoxon p = {p:.4g}, alpha = {config.ALPHA}). ")
    txt += "Variants from the same image were averaged first so they are not counted as independent."
    return txt


def factor_tests(paired: pd.DataFrame, metric: str, factor: str, n_perm: int = 2000) -> dict:
    """Does the change in `metric` differ between levels of `factor`?
    Cluster-aware WITHIN-IMAGE PERMUTATION test: differences are centred within each original image, then the
    factor labels are shuffled only among variants of the SAME original image. Statistic = between-level sum of
    squares. (All factors here vary within an image, so this respects the repeated-variants structure.)"""
    d = f"{metric}_diff"
    sub = paired.dropna(subset=[d, factor])
    sub = sub[sub[factor].astype(str) != "unknown"]
    res = {"metric": metric, "factor": factor, "n_variants": len(sub), "n_originals": sub["original_id"].nunique(),
           "n_levels": sub[factor].nunique(), "test": "within-image permutation"}
    if sub[factor].nunique() < 2 or res["n_originals"] < 2:
        return {**res, "status": "skipped (need >=2 levels and >=2 original images)"}
    y = (sub[d] - sub.groupby("original_id")[d].transform("mean")).to_numpy()
    lev = pd.factorize(sub[factor].astype(str))[0]
    grp = pd.factorize(sub["original_id"])[0]
    k = lev.max() + 1

    def stat(l):
        sums = np.bincount(l, weights=y, minlength=k)
        cnt = np.bincount(l, minlength=k)
        ok = cnt > 0
        return float((sums[ok] ** 2 / cnt[ok]).sum())
    obs = stat(lev)
    rng = np.random.default_rng(13)
    idx_by_g = [np.nonzero(grp == g)[0] for g in np.unique(grp)]
    ge = 0
    for _ in range(n_perm):
        l2 = lev.copy()
        for ix in idx_by_g:
            l2[ix] = lev[rng.permutation(ix)]
        ge += stat(l2) >= obs - 1e-15
    res.update(test_statistic=obs, p_value=float((ge + 1) / (n_perm + 1)), status="ok")
    return res


def correlation_tests(paired: pd.DataFrame, metric: str, xcol: str = "norm_centroid_dist") -> dict:
    d = f"{metric}_diff"
    sub = paired.dropna(subset=[d, xcol])
    res = {"metric": metric, "x": xcol, "n_variants": len(sub), "n_originals": sub["original_id"].nunique()}
    if len(sub) < 5 or sub[xcol].nunique() < 3:
        return {**res, "status": "skipped (too few data)"}
    rho, p_naive = stats.spearmanr(sub[xcol], sub[d])
    r, pr_naive = stats.pearsonr(sub[xcol], sub[d])
    res.update(spearman_rho=float(rho), spearman_p_naive=float(p_naive), pearson_r=float(r), pearson_p_naive=float(pr_naive))
    # cluster bootstrap CI of Spearman rho (resample original images)
    rng = np.random.default_rng(3)
    groups = {k: g[[xcol, d]].to_numpy() for k, g in sub.groupby("original_id")}
    keys = list(groups)
    boots = []
    for _ in range(min(config.N_BOOTSTRAP, 1000)):
        pick = rng.integers(0, len(keys), len(keys))
        arr = np.vstack([groups[keys[i]] for i in pick])
        if np.unique(arr[:, 0]).size > 2 and np.unique(arr[:, 1]).size > 2:
            boots.append(stats.spearmanr(arr[:, 0], arr[:, 1])[0])
    if boots:
        a = (1 - config.CI_LEVEL) / 2
        res.update(spearman_ci_low=float(np.quantile(boots, a)), spearman_ci_high=float(np.quantile(boots, 1 - a)))
    if res["n_originals"] >= 3:
        try:
            fit = _mixed(sub.assign(_x=(sub[xcol] - sub[xcol].mean()) / sub[xcol].std(ddof=1)), f"{d} ~ _x")
            if np.isfinite(fit.pvalues["_x"]):
                res.update(mixed_slope_per_SD_of_x=float(fit.params["_x"]) * fit._y_sd, mixed_slope_p=float(fit.pvalues["_x"]))
            else:
                res["mixed_status"] = "not estimable"
        except Exception as e:
            res["mixed_status"] = f"failed: {type(e).__name__}"
    res["status"] = "ok"
    res["interpretation"] = (f"Spearman rho = {rho:+.2f}: " +
                             ("deeper (more central) objects are linked to a larger metric change." if rho > 0.1 else
                              "deeper (more central) objects are linked to a smaller metric change." if rho < -0.1 else
                              "essentially no monotonic link between depth and metric change.") +
                             " The plain p-value ignores clustering (treat as optimistic); use the cluster CI / mixed-model slope.")
    return res


def run_all(paired: pd.DataFrame) -> dict:
    """Returns dict of DataFrames: overall_paired, factor_tests, correlations."""
    overall = pd.DataFrame([paired_tests(paired, m) for m in METRICS])
    ft = pd.DataFrame([factor_tests(paired, m, f) for m in METRICS for f in FACTORS if f in paired.columns])
    if "p_value" in ft.columns:
        ft["p_holm"] = holm(ft["p_value"].to_numpy())
        ft["p_fdr_bh"] = fdr_bh(ft["p_value"].to_numpy())
        ft["significant_after_holm"] = ft["p_holm"] < config.ALPHA
        ft["interpretation"] = ft.apply(lambda r: (
            f"Whether the {r['metric']} change differs across {r['factor']} levels: "
            + ("no test possible." if r["status"] != "ok" else
               f"p = {r['p_value']:.3g} (Holm-adjusted {r['p_holm']:.3g}) -> "
               + ("evidence of a difference between levels." if r["p_holm"] < config.ALPHA else "no reliable difference after multiple-comparison correction."))), axis=1)
    cx = [c for c in ("norm_centroid_dist", "norm_min_dist") if c in paired.columns]
    corr = pd.DataFrame([correlation_tests(paired, m, x) for m in METRICS for x in cx])
    if "mixed_slope_p" in corr.columns:
        corr["mixed_slope_p_holm"] = holm(corr["mixed_slope_p"].to_numpy())
    return {"overall_paired": overall, "factor_tests": ft, "correlations": corr}
