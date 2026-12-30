"""Compare sparse linear models and the existing kernel ridge models for case-only PCT."""

import argparse
import csv
import warnings
from pathlib import Path

import numpy as np

from check_pct_nonlinear_crp import curvature
from scan import (CORE, OUT, SEED, GroupKFold, Y, cohort, composition_inputs, covariates,
                  fit_clinical_baseline, fit_composition_models, read_metadata, save_csv, targets)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet


# Fractions of the fold-specific penalty at which all coefficients are zero.
GRID = [(1., .5)] + [(fraction, ratio) for fraction in (.5, .25, .125, .0625, .03125)
                     for ratio in (.8, .5, .2)]
REPEATS, FOLDS = 3, 4


def fit_inputs(ix, y, design, crp, train, test, representation):
    assert not set(CORE.GROUPS[ix[train]]) & set(CORE.GROUPS[ix[test]])
    spline = curvature(crp, train)
    x = np.column_stack([design, spline])
    residual, prediction = fit_clinical_baseline(x, y, train, test)
    taxa = {}
    for view in 'BF':
        a, b, names = composition_inputs(ix, train, test, view, representation)
        center = a.mean(axis=0)
        scale = np.maximum(a.std(axis=0), .10)
        taxa[view] = ((a - center) / scale, (b - center) / scale, names)
    return x, residual, prediction, taxa


def elastic_fit(taxa, panel, residual, baseline, fraction, l1_ratio):
    train, test, names = [np.concatenate([taxa[view][j] for view in panel], axis=(0 if j == 2 else 1))
                          for j in range(3)]
    alpha = fraction * np.max(np.abs(train.T @ residual)) / (len(train) * l1_ratio)
    assert alpha > 0
    if fraction == 1:
        return baseline, np.zeros(len(names)), names, alpha
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=False, max_iter=100000, tol=1e-8)
    model.fit(train, residual)
    return baseline + model.predict(test), model.coef_, names, alpha


def choose_parameters(ix, y, design, crp, train, representation, seed):
    loss = {panel: np.zeros(len(GRID)) for panel in ('B', 'BF')}
    groups = CORE.GROUPS[ix[train]]
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=seed).split(train, groups=groups)
    for a, b in inner:
        subtrain, valid = train[a], train[b]
        _, residual, baseline, taxa = fit_inputs(ix, y, design, crp, subtrain, valid, representation)
        for panel in loss:
            for i, (fraction, ratio) in enumerate(GRID):
                pred, _, _, _ = elastic_fit(taxa, panel, residual, baseline, fraction, ratio)
                loss[panel][i] += np.square(pred - y[valid]).sum() / y[subtrain].var()
    return {panel: GRID[np.argmin(values)] for panel, values in loss.items()}


def evaluate(ix, y, design, crp, label, representation):
    groups = CORE.GROUPS[ix]
    models = ('mean', 'clinical', 'elastic_B', 'elastic_BF', 'ridge_B', 'ridge_BF', 'ridge_linear_BF')
    predictions = {name: np.full((REPEATS, len(ix)), np.nan) for name in models}
    variances = np.empty((REPEATS, len(ix)))
    fold_details = []
    selections = {'B': [], 'BF': []}
    for repeat in range(REPEATS):
        outer = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat).split(y, groups=groups)
        for fold, (train, test) in enumerate(outer):
            assert np.isnan(predictions['mean'][repeat, test]).all()
            chosen = choose_parameters(ix, y, design, crp, train, representation, SEED + 100 + repeat * FOLDS + fold)
            x, residual, baseline, taxa = fit_inputs(ix, y, design, crp, train, test, representation)
            ridge = fit_composition_models(ix, y, False, x, train, test, representation)
            ridge_linear = fit_composition_models(ix, y, False, x, train, test, representation, linear=True)
            assert np.array_equal(baseline, ridge['clinical'])
            pred = {'mean': y[train].mean(), 'clinical': baseline, 'ridge_B': ridge['B'],
                    'ridge_BF': ridge['BF_add'], 'ridge_linear_BF': ridge_linear['BF_add']}
            for panel, (fraction, l1_ratio) in chosen.items():
                pred['elastic_' + panel], weights, names, alpha = elastic_fit(taxa, panel, residual, baseline,
                                                                              fraction, l1_ratio)
                assert len(names) == len(set(names))
                selections[panel].append(dict(zip(names.tolist(), weights.tolist())))
                fold_details.append({'baseline': label, 'representation': representation, 'panel': panel,
                                     'repeat': repeat + 1, 'fold': fold + 1, 'training_n': len(train),
                                     'heldout_n': len(test), 'alpha_fraction': fraction, 'l1_ratio': l1_ratio,
                                     'alpha': alpha, 'n_eligible': len(names), 'n_selected': int((abs(weights)>1e-8).sum())})
            for name, value in pred.items():
                predictions[name][repeat, test] = value
            variances[repeat, test] = y[train].var()
    assert all(np.isfinite(p).all() for p in predictions.values()) and np.all(variances > 0)
    errors = {name: np.square(pred - y) / variances for name, pred in predictions.items()}
    scores = [{'baseline': label, 'representation': representation, 'model': name, 'n': len(ix),
               'scaled_mse': float(errors[name].mean()), 'log_pct_mae': float(np.abs(pred - y).mean())}
              for name, pred in predictions.items()]
    comparisons = [('elastic_BF', 'elastic_B'), ('elastic_BF', 'clinical'), ('elastic_BF', 'mean'),
                   ('elastic_BF', 'ridge_BF'), ('elastic_BF', 'ridge_linear_BF'), ('elastic_B', 'ridge_B'),
                   ('ridge_BF', 'ridge_B')]
    contrasts = []
    for model, reference in comparisons:
        difference = errors[model] - errors[reference]
        low, high = cohort.conditional_interval(difference.mean(axis=0), groups, np.random.default_rng(SEED))
        contrasts.append({'baseline': label, 'representation': representation, 'model': model,
                          'reference': reference, 'delta': float(difference.mean()), 'conditional_low': low,
                          'conditional_high': high, 'repeats_lower_error': int((difference.mean(axis=1) < 0).sum())})
    features = []
    for panel, fits in selections.items():
        for name in sorted(set().union(*fits)):
            eligible = sum(name in fit for fit in fits)
            weights = np.array([fit.get(name, 0.) for fit in fits])
            positive, negative = int((weights > 1e-8).sum()), int((weights < -1e-8).sum())
            selected = positive + negative
            features.append({'baseline': label, 'representation': representation, 'panel': panel, 'genus': name,
                             'total_fits': len(fits), 'eligible_fits': eligible, 'selected_fits': selected,
                             'positive_fits': positive, 'negative_fits': negative,
                             'median_nonzero_coef': float(np.median(weights[np.abs(weights)>1e-8])) if selected else '',
                             'stable_in_this_representation': selected >= 9 and max(positive, negative) == selected})
    features.sort(key=lambda r: (r['panel'], -r['selected_fits'], r['genus']))
    return scores, contrasts, features, fold_details


def run(archive):
    cohort.verified_inputs()
    reads, _ = cohort.read_depth(archive)
    rows = read_metadata()
    _, definitions = targets(rows)
    target = next(t for t in definitions if t['tag'] == 'pct_ng_ml@Sep')
    ix, y = target['ix'], np.log1p(target['y'])
    assert len(ix) == len(set(CORE.GROUPS[ix])) == 26 and (Y[ix] == 1).all()
    crp = np.log1p([float(rows[i]['crp_mg_l']) for i in ix])
    clinical = covariates(rows, np.log(reads), ix, target['field'])
    lean = np.column_stack([np.ones(len(ix)), crp])
    full = np.column_stack([clinical, crp, *[[float(rows[i][name]) for i in ix]
                                           for name in ('sofa_at_sampling', 'hours_from_onset')]])
    with (OUT / 'PCT非线性CRP模型误差.csv').open(encoding='utf-8-sig', newline='') as stream:
        prior = {(r['representation'], r['model']): float(r['scaled_mse']) for r in csv.DictReader(stream)
                 if r['target'] == target['tag'] and r['subset'] == 'all'}
    results = [[], [], [], []]
    for label, design in [('crp_only', lean), ('clinical_adjusted', full)]:
        for rep in ('sqrt', 'clr'):
            output = evaluate(ix, y, design, crp, label, rep)
            prefix = 'crp_minimal_spline_' if label == 'crp_only' else ''
            baseline = 'crp_minimal_spline' if label == 'crp_only' else 'clinical_spline'
            expected = {'mean': 'mean', 'clinical': baseline, 'ridge_B': prefix + 'rbf_B',
                        'ridge_BF': prefix + 'rbf_BF', 'ridge_linear_BF': prefix + 'linear_BF'}
            for r in output[0]:
                if r['model'] in expected:
                    assert np.isclose(r['scaled_mse'], prior[rep, expected[r['model']]], rtol=0, atol=1e-12), r
            for table, entries in zip(results, output):
                table.extend(entries)
    for name, entries in zip(('模型误差', '误差差值', '菌属入选频率', '训练折参数'), results):
        save_csv('PCT弹性网' + name + '.csv', entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report_archive', type=Path)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        run(parser.parse_args().report_archive)
