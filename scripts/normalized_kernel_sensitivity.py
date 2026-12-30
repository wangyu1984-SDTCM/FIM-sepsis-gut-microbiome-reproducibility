"""Reviewer sensitivity analysis for combined-kernel normalization.

Reproduces the PCT outer folds used in the manuscript, but divides every
combined training kernel by its own mean diagonal before fitting kernel ridge
regression. Single-kingdom kernels retain the original normalization.
"""
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/broad_scan"))
import scan
from check_pct_nonlinear_crp import curvature

ARCHIVE = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/FIM脓毒症肠道微生态论文/reviewer_revision_202612"
SEED = scan.SEED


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


def fit_predictions_normalized(ix, y, binary, rows, depth, name, tr, te, representation,
                               additional=None, linear=False):
    z = scan.covariates(rows, depth, ix, name)
    if additional is not None:
        z = np.column_stack([z, additional[ix]])
    return fit_composition_models_normalized(ix, y, binary, z, tr, te, representation, linear)


def evaluate(target, rows, depth, representation):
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
    model_names = ["mean", "crp_minimal_linear", "crp_minimal_spline",
                   "crp_minimal_spline_rbf_B", "crp_minimal_spline_rbf_BF",
                   "crp_minimal_spline_linear_BF", "clinical_linear",
                   "old_rbf_B", "old_rbf_BF", "clinical_spline",
                   "rbf_B", "rbf_F", "linear_BF", "rbf_BF"]
    if target["domain"] == "ICU":
        model_names += ["clinical_spline_group_slopes", "rbf_B_group_slopes", "rbf_BF_group_slopes"]
    errors = {k: np.full((3, len(ix)), np.nan) for k in model_names}
    scales = []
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

            def fit(design, linear=False):
                return fit_predictions_normalized(ix, y, False, rows, depth, target["field"], tr, te,
                                                  representation, design, linear=linear)[0]

            lean_linear = fit_composition_models_normalized(ix, y, False, simple_linear, tr, te, representation)[0]
            lean_spline = fit_composition_models_normalized(ix, y, False, simple_spline, tr, te, representation)[0]
            lean_spline_linear = fit_composition_models_normalized(ix, y, False, simple_spline, tr, te,
                                                                    representation, linear=True)[0]
            values = {
                "mean": np.full(len(te), y[tr].mean()),
                "crp_minimal_linear": lean_linear["clinical"],
                "crp_minimal_spline": lean_spline["clinical"],
                "crp_minimal_spline_rbf_B": lean_spline["B"],
                "crp_minimal_spline_rbf_BF": lean_spline["BF_add"],
                "crp_minimal_spline_linear_BF": lean_spline_linear["BF_add"],
            }
            original = fit(additional)
            spline = fit(flex)
            linear_bf = fit(flex, linear=True)
            values.update({"clinical_linear": original["clinical"], "old_rbf_B": original["B"],
                           "old_rbf_BF": original["BF_add"], "clinical_spline": spline["clinical"],
                           "rbf_B": spline["B"], "rbf_F": spline["F"], "linear_BF": linear_bf["BF_add"],
                           "rbf_BF": spline["BF_add"]})
            if target["domain"] == "ICU":
                main_effects = np.column_stack([np.ones(len(crp)), scan.Y, crp])
                interaction = crp * scan.Y
                interaction -= main_effects @ np.linalg.lstsq(main_effects[ix[tr]], interaction[ix[tr]], rcond=None)[0]
                with_slopes = fit(np.column_stack([flex, interaction]))
                values.update({"clinical_spline_group_slopes": with_slopes["clinical"],
                               "rbf_B_group_slopes": with_slopes["B"],
                               "rbf_BF_group_slopes": with_slopes["BF_add"]})
            variance = y[tr].var()
            for name, predicted in values.items():
                errors[name][repeat, te] = (predicted - y[te]) ** 2 / variance
            # Record only the normalization constants for diagnostics.
            scales.append({"repeat": repeat + 1, "test_n": len(te),
                           "combined_rbf_add_mean_diag": fit_composition_models_normalized(ix, y, False,
                               simple_spline, tr, te, representation)[1]["add_mean_diag_before"],
                           "combined_rbf_joint_mean_diag": fit_composition_models_normalized(ix, y, False,
                               simple_spline, tr, te, representation)[1]["joint_mean_diag_before"]})
    assert all(np.isfinite(e).all() for e in errors.values())
    subsets = {"all": np.ones(len(ix), bool)}
    if target["domain"] == "ICU":
        subsets.update({"cases": cases, "controls": ~cases})
    rows_out = []
    for subset, mask in subsets.items():
        for model in model_names:
            rows_out.append({"target": target["tag"], "representation": representation,
                             "subset": subset, "n": int(mask.sum()), "model": model,
                             "scaled_mse_normalized_combined": float(errors[model][:, mask].mean())})
    # Main paired deltas. Negative means the extended model has lower error.
    contrasts = []
    for left, right in [("crp_minimal_spline_rbf_BF", "crp_minimal_spline_rbf_B"),
                        ("crp_minimal_spline_linear_BF", "crp_minimal_spline"),
                        ("rbf_BF", "rbf_B"), ("linear_BF", "old_rbf_B")]:
        by_patient = (errors[left] - errors[right]).mean(0)
        for subset, mask in subsets.items():
            contrasts.append({"target": target["tag"], "representation": representation,
                              "subset": subset, "n": int(mask.sum()), "extended": left,
                              "reference": right, "delta_extended_minus_reference": float(by_patient[mask].mean())})
    return rows_out, contrasts, scales


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scan.cohort.verified_inputs()
    reads, provenance = scan.cohort.read_depth(ARCHIVE)
    rows = scan.read_metadata()
    _, definitions = scan.targets(rows)
    selected = [next(t for t in definitions if t["tag"] == tag)
                for tag in ("pct_ng_ml@ICU", "pct_ng_ml@Sep")]
    all_rows, all_contrasts, diagnostics = [], [], []
    for target in selected:
        for rep in ("sqrt", "clr"):
            a, b, c = evaluate(target, rows, np.log(reads), rep)
            all_rows.extend(a); all_contrasts.extend(b); diagnostics.extend(c)
    (OUT / "normalized_kernel_PCT_errors.csv").write_text(
        "\n".join([",".join(all_rows[0].keys())] + [",".join(str(r[k]) for k in all_rows[0]) for r in all_rows]), encoding="utf8")
    (OUT / "normalized_kernel_PCT_contrasts.csv").write_text(
        "\n".join([",".join(all_contrasts[0].keys())] + [",".join(str(r[k]) for k in all_contrasts[0]) for r in all_contrasts]), encoding="utf8")
    (OUT / "normalized_kernel_diagnostics.json").write_text(json.dumps({"provenance": provenance, "folds": diagnostics}, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"errors": all_rows, "contrasts": all_contrasts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
