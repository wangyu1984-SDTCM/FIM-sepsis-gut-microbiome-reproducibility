"""Check whether a flexible CRP baseline accounts for the PCT model gain."""

import argparse
import json
from pathlib import Path

import numpy as np

from scan import (CORE, SEED, WORK, Y, GroupKFold, cohort, fit_composition_models,
                  fit_predictions, read_metadata, save_csv, targets)


def curvature(crp, train):
    low, middle, high = np.quantile(crp[train], [.10, .50, .90])
    assert low < middle < high
    lower_hinge = np.maximum(crp - low, 0) ** 3
    middle_hinge = np.maximum(crp - middle, 0) ** 3
    upper_hinge = np.maximum(crp - high, 0) ** 3
    curve = (lower_hinge - ((high - low) * middle_hinge - (middle - low) * upper_hinge)
             / (high - middle)) / (high - low) ** 2
    linear = np.column_stack([np.ones(len(crp)), crp])
    # Preserve the same spline space while penalizing curvature separately from slope.
    return curve - linear @ np.linalg.lstsq(linear[train], curve[train], rcond=None)[0]


def evaluate(target, rows, depth, representation):
    ix = target['ix']
    y = np.log1p(target['y'])
    groups = CORE.GROUPS[ix]
    cases = Y[ix] == 1
    crp = np.log1p([float(row['crp_mg_l']) for row in rows])
    clinical = [crp]
    if target['domain'] == 'Sep':
        clinical += [np.array([float(row[name]) if is_case else 0. for row, is_case in zip(rows, Y)])
                     for name in ('sofa_at_sampling', 'hours_from_onset')]
    additional = np.column_stack(clinical)
    model_names = ['mean', 'crp_minimal_linear', 'crp_minimal_spline', 'crp_minimal_spline_rbf_B',
                   'crp_minimal_spline_rbf_BF', 'crp_minimal_spline_linear_BF',
                   'clinical_linear', 'old_rbf_B', 'old_rbf_BF',
                   'clinical_spline', 'rbf_B', 'rbf_F', 'linear_BF', 'rbf_BF']
    if target['domain'] == 'ICU':
        model_names += ['clinical_spline_group_slopes', 'rbf_B_group_slopes', 'rbf_BF_group_slopes']
    squared_errors = {k: np.full((3, len(ix)), np.nan) for k in model_names}
    abs_errors = {k: np.full((3, len(ix)), np.nan) for k in model_names}
    for repeat in range(3):
        folds = GroupKFold(n_splits=4, shuffle=True, random_state=SEED + repeat).split(y, groups=groups)
        for train, test in folds:
            assert not set(groups[train]) & set(groups[test])
            assert np.isnan(squared_errors['mean'][repeat, test]).all()
            curve = curvature(crp, ix[train])
            flex = np.column_stack([additional, curve])
            simple_terms = [np.ones(len(ix)), crp[ix]]
            if target['domain'] == 'ICU':
                simple_terms.append(cases)
            simple_linear = np.column_stack(simple_terms)
            simple_spline = np.column_stack([simple_linear, curve[ix]])
            lean_linear = fit_composition_models(ix, y, False, simple_linear, train, test, representation)
            lean_spline = fit_composition_models(ix, y, False, simple_spline, train, test, representation)
            lean_spline_linear_bf = fit_composition_models(ix, y, False, simple_spline, train, test, representation,
                                                         linear=True)
            values = {'mean': np.full(len(test), y[train].mean()), 'crp_minimal_linear': lean_linear['clinical'],
                      'crp_minimal_spline': lean_spline['clinical'], 'crp_minimal_spline_rbf_B': lean_spline['B'],
                      'crp_minimal_spline_rbf_BF': lean_spline['BF_add'],
                      'crp_minimal_spline_linear_BF': lean_spline_linear_bf['BF_add']}

            def fit(terms, linear=False):
                return fit_predictions(ix, y, False, rows, depth, target['field'], train, test,
                                       representation, terms, linear=linear)

            original = fit(additional)
            spline = fit(flex)
            linear_bf = fit(flex, linear=True)
            values.update({'clinical_linear': original['clinical'], 'old_rbf_B': original['B'],
                           'old_rbf_BF': original['BF_add'], 'clinical_spline': spline['clinical'],
                           'rbf_B': spline['B'], 'rbf_F': spline['F'], 'linear_BF': linear_bf['BF_add'],
                           'rbf_BF': spline['BF_add']})
            if target['domain'] == 'ICU':
                # Check that using one CRP slope in two disjoint CRP ranges is not driving the result.
                main_effects = np.column_stack([np.ones(len(crp)), Y, crp])
                interaction = crp * Y
                interaction -= main_effects @ np.linalg.lstsq(main_effects[ix[train]], interaction[ix[train]], rcond=None)[0]
                with_slopes = fit(np.column_stack([flex, interaction]))
                values.update({'clinical_spline_group_slopes': with_slopes['clinical'],
                               'rbf_B_group_slopes': with_slopes['B'], 'rbf_BF_group_slopes': with_slopes['BF_add']})
            variance = y[train].var()
            assert variance > 0
            for name, predicted in values.items():
                error = predicted - y[test]
                squared_errors[name][repeat, test] = error ** 2 / variance
                abs_errors[name][repeat, test] = abs(error)
    assert all(np.isfinite(e).all() for e in squared_errors.values())
    subsets = {'all': np.ones(len(ix), bool)}
    if target['domain'] == 'ICU':
        subsets.update({'cases': cases, 'controls': ~cases})
    scores = [{'target': target['tag'], 'representation': representation, 'subset': label, 'n': int(mask.sum()),
               'model': model, 'scaled_mse': float(squared_errors[model][:, mask].mean()),
               'log_pct_mae': float(abs_errors[model][:, mask].mean())}
              for label, mask in subsets.items() for model in model_names]
    comparisons = [('clinical_spline', 'clinical_linear'), ('rbf_BF', 'old_rbf_BF'),
                   ('rbf_BF', 'clinical_spline'), ('rbf_BF', 'crp_minimal_spline'), ('rbf_BF', 'mean'),
                   ('rbf_BF', 'linear_BF'), ('rbf_BF', 'rbf_B'), ('old_rbf_BF', 'old_rbf_B'),
                   ('crp_minimal_spline', 'crp_minimal_linear'),
                   ('crp_minimal_spline_rbf_BF', 'crp_minimal_spline'),
                   ('crp_minimal_spline_rbf_BF', 'crp_minimal_spline_rbf_B'),
                   ('crp_minimal_spline_rbf_BF', 'crp_minimal_spline_linear_BF'),
                   ('crp_minimal_spline_rbf_BF', 'mean')]
    if target['domain'] == 'ICU':
        comparisons += [('rbf_BF_group_slopes', 'clinical_spline_group_slopes'),
                        ('rbf_BF_group_slopes', 'rbf_B_group_slopes')]
    contrasts = []
    for left, right in comparisons:
        difference = squared_errors[left] - squared_errors[right]
        by_patient = difference.mean(axis=0)
        interval = cohort.conditional_interval(by_patient, groups, np.random.default_rng(SEED))
        contrasts.append({'target': target['tag'], 'representation': representation, 'model': left,
                          'reference': right, 'delta': float(by_patient.mean()),
                          'conditional_low': interval[0], 'conditional_high': interval[1],
                          'repeats_with_lower_error': int((difference.mean(axis=1) < 0).sum())})
    return scores, contrasts


def run(archive):
    cohort.verified_inputs()
    reads, _ = cohort.read_depth(archive)
    rows = read_metadata()
    _, definitions = targets(rows)
    scores, contrasts = [], []
    prior = json.loads((WORK / 'candidate_checks.json').read_text(encoding='utf8'))
    previous = {(item['target'], model['representation']): model
                for item in prior['targeted_learning'] for model in item['models']}
    for target in definitions:
        if target['field'] != 'pct_ng_ml':
            continue
        for representation in ('sqrt', 'clr'):
            a, b = evaluate(target, rows, np.log(reads), representation)
            previous_model = previous[target['tag'], representation]
            original_scores = {r['model']: r['scaled_mse'] for r in a if r['subset'] == 'all'}
            for label, original in [('mean', 'intercept_only'), ('clinical_linear', 'clinical'),
                                    ('old_rbf_B', 'B'), ('old_rbf_BF', 'BF_add')]:
                assert np.isclose(original_scores[label], previous_model[original], atol=1e-12, rtol=0)
            scores.extend(a)
            contrasts.extend(b)
    assert len(scores) == 130 and len(contrasts) == 56
    save_csv('PCT非线性CRP模型误差.csv', scores)
    save_csv('PCT非线性CRP误差差值.csv', contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_archive', type=Path)
    run(parser.parse_args().report_archive)
