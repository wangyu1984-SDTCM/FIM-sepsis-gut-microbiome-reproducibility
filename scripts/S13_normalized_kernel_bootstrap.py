"""S13 normalized-kernel sensitivity with additive and sum-plus-product kernels.

All predictions use the same grouped outer folds as the existing normalized-kernel
sensitivity. Conditional intervals resample the original analysis units (matching
units where present, singleton participants otherwise) from fixed held-out,
participant-level error differences. They do not account for target or model
selection, fold re-training, or the outer screening process.
"""
from pathlib import Path
import sys, json, csv, hashlib, zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'work/broad_scan'
sys.path.insert(0, str(WORK))
import scan
from check_pct_nonlinear_crp import curvature

ARCHIVE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = scan.SEED
N_BOOT = 2000


def normalized_combo(k, kt):
    scale = float(np.mean(np.diag(k)))
    assert np.isfinite(scale) and scale > 0
    return k / scale, kt / scale, scale


def fit_composition_models_normalized(ix, y, binary, design, tr, te, representation, linear=False):
    residual, base = scan.fit_clinical_baseline(design, y, tr, te)
    kernels = {}
    for view in "BF":
        a, b, _ = scan.composition_inputs(ix, tr, te, view, representation)
        kernels[view] = scan.kernel(a, b, linear=linear)
    b, bt = kernels["B"]
    f, ft = kernels["F"]
    add, addt, add_scale = normalized_combo(b + f, bt + ft)
    joint, jointt, joint_scale = normalized_combo(b + f + b * f, bt + ft + bt * ft)
    values = {"clinical": base}
    for label, (k, kt) in {
        "B": (b, bt), "F": (f, ft),
        "BF_add": (add, addt), "BF_joint": (joint, jointt)
    }.items():
        values[label] = base + kt @ np.linalg.solve(k + np.eye(len(tr)), residual)
    if binary:
        values = {k: np.clip(v, 0, 1) for k, v in values.items()}
    return values, {"add_mean_diag_before": add_scale, "joint_mean_diag_before": joint_scale}


def conditional_cluster_ci(difference, groups, rng):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    blocks = [np.asarray(difference)[groups == g] for g in unique]
    draws = np.empty(N_BOOT, float)
    for b in range(N_BOOT):
        chosen = rng.integers(len(blocks), size=len(blocks))
        draws[b] = np.concatenate([blocks[i] for i in chosen]).mean()
    return np.quantile(draws, [0.025, 0.975]).tolist()


def fit_one_target(target, rows, depth, representation):
    ix = target["ix"]
    y = np.log1p(target["y"])
    groups = scan.CORE.GROUPS[ix]
    cases = scan.Y[ix] == 1
    crp = np.log1p([float(row["crp_mg_l"]) for row in rows])
    clinical = [crp]
    if target["domain"] == "Sep":
        clinical += [np.array([float(row[name]) if is_case else 0. for row, is_case in zip(rows, scan.Y)])
                     for name in ("sofa_at_sampling", "hours_from_onset")]
    additional = np.column_stack(clinical)
    errors = {
        "reduced_B_add": np.full((3, len(ix)), np.nan),
        "reduced_BF_add": np.full((3, len(ix)), np.nan),
        "reduced_BF_joint": np.full((3, len(ix)), np.nan),
        "full_B_add": np.full((3, len(ix)), np.nan),
        "full_BF_add": np.full((3, len(ix)), np.nan),
        "full_BF_joint": np.full((3, len(ix)), np.nan),
    }
    for repeat in range(3):
        folds = scan.GroupKFold(n_splits=4, shuffle=True, random_state=SEED + repeat).split(y, groups=groups)
        for tr, te in folds:
            curve = curvature(crp, ix[tr])
            flex = np.column_stack([additional, curve])
            simple_terms = [np.ones(len(ix)), crp[ix]]
            if target["domain"] == "ICU":
                simple_terms.append(cases)
            simple_linear = np.column_stack(simple_terms)
            simple_spline = np.column_stack([simple_linear, curve[ix]])

            # Match the manuscript's normalized-kernel implementation exactly:
            # scan.covariates supplies the common nuisance block (intercept,
            # group, pre-sampling antibiotic exposure, age, sex, Charlson index,
            # and ITS depth, with the target field excluded), while the model-
            # specific CRP/SOFA/time terms are appended as ``additional``.
            base_covariates = scan.covariates(rows, depth, ix, target["field"])
            # The reduced CRP baseline is the manuscript's lean spline model
            # (intercept, CRP, case indicator when applicable, and the fold-
            # specific CRP curvature term).  It intentionally does not add the
            # broader nuisance block used by the full clinical model.
            reduced_design = simple_spline
            full_design = np.column_stack([base_covariates, flex[ix]])
            reduced = fit_composition_models_normalized(ix, y, False, reduced_design, tr, te, representation)[0]
            full = fit_composition_models_normalized(ix, y, False, full_design, tr, te, representation)[0]
            variance = y[tr].var()
            for out, name in [(reduced["B"], "reduced_B_add"),
                              (reduced["BF_add"], "reduced_BF_add"),
                              (reduced["BF_joint"], "reduced_BF_joint")]:
                errors[name][repeat, te] = (out - y[te]) ** 2 / variance
            for out, name in [(full["B"], "full_B_add"),
                              (full["BF_add"], "full_BF_add"),
                              (full["BF_joint"], "full_BF_joint")]:
                errors[name][repeat, te] = (out - y[te]) ** 2 / variance
    check_names = ["reduced_B_add", "reduced_BF_add", "reduced_BF_joint",
                   "full_B_add", "full_BF_add", "full_BF_joint"]
    assert all(np.isfinite(errors[k]).all() for k in check_names)
    return ix, groups, errors


def add_rows(target_tag, subset_name, mask, representation, errors, groups, out_rows, rng):
    # Additive and sum-plus-product normalized combined kernels for both baselines.
    pairs = [
        ("full clinical baseline", "additive", "full_B_add", "full_BF_add"),
        ("full clinical baseline", "sum-plus-product", "full_B_add", "full_BF_joint"),
        ("reduced baseline", "additive", "reduced_B_add", "reduced_BF_add"),
        ("reduced baseline", "sum-plus-product", "reduced_B_add", "reduced_BF_joint"),
    ]
    for baseline, kernel, ref, ext in pairs:
        diff = (errors[ext] - errors[ref]).mean(axis=0)
        low, high = conditional_cluster_ci(diff[mask], groups[mask], rng)
        out_rows.append({
            "target": target_tag, "baseline": baseline, "subset": subset_name,
            "representation": representation, "kernel": kernel,
            "n": int(mask.sum()), "bacterial_mse": float(errors[ref][:, mask].mean()),
            "combined_mse": float(errors[ext][:, mask].mean()),
            "difference": float(diff[mask].mean()), "ci_low": float(low), "ci_high": float(high),
            "bootstrap_units": int(len(np.unique(groups[mask]))), "bootstrap_resamples": N_BOOT,
            "interval_definition": "fixed held-out participant errors; resample original analysis units"
        })
def main():
    scan.cohort.verified_inputs()
    reads, provenance = scan.cohort.read_depth(ARCHIVE)
    rows = scan.read_metadata()
    _, definitions = scan.targets(rows)
    selected = [next(t for t in definitions if t["tag"] == tag)
                for tag in ("pct_ng_ml@ICU", "pct_ng_ml@Sep")]
    out_rows = []
    patient_rows = []
    rng = np.random.default_rng(SEED + 913)
    for target in selected:
        for rep in ("sqrt", "clr"):
            ix, groups, errors = fit_one_target(target, rows, np.log(reads), rep)
            if target["domain"] == "ICU":
                subsets = [("all participants", np.ones(len(ix), bool)),
                           ("sepsis cases", scan.Y[ix] == 1),
                           ("health examination controls", scan.Y[ix] == 0)]
            else:
                subsets = [("sepsis cases", np.ones(len(ix), bool))]
            for name, mask in subsets:
                add_rows(target["tag"], name, mask, rep, errors, groups, out_rows, rng)
            # Reproducibility table with repeated-fold averaged errors per participant.
            for j, sample_ix in enumerate(ix):
                row = {"target": target["tag"], "representation": rep, "sample_index": int(sample_ix),
                       "analysis_unit": str(groups[j])}
                for key, val in errors.items():
                    if np.isfinite(val[:, j]).all():
                        row[key] = float(val[:, j].mean())
                patient_rows.append(row)
    fields = list(out_rows[0])
    with (OUT / "S13_normalized_kernel_bootstrap.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(out_rows)
    pfields = []
    for row in patient_rows:
        for key in row:
            if key not in pfields:
                pfields.append(key)
    with (OUT / "S13_normalized_kernel_per_patient_errors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pfields, extrasaction="ignore"); w.writeheader(); w.writerows(patient_rows)
    (OUT / "S13_normalized_kernel_bootstrap_provenance.json").write_text(
        json.dumps({"provenance": provenance, "seed": SEED + 913, "n_boot": N_BOOT,
                    "definition": "conditional percentile CI from fixed held-out participant-level error differences, resampling original analysis units"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(out_rows), "patient_rows": len(patient_rows), "output": str(OUT / 'S13_normalized_kernel_bootstrap.csv')}, ensure_ascii=False))


if __name__ == "__main__":
    main()



