"""Decompose the existing case-only CLR linear kernel ridge predictions."""

import csv
from itertools import combinations

import numpy as np

from check_pct_nonlinear_crp import curvature
from scan import (CORE, OUT, SEED, GroupKFold, cohort, composition_inputs, fit_clinical_baseline,
                  fit_composition_models, read_metadata, save_csv, targets)
from scipy.stats import spearmanr


def linear_view(ix, train, test, view):
    a, b, names = composition_inputs(ix, train, test, view, 'clr')
    scale = np.maximum(a.std(0), .10)
    a, b = (a - a.mean(0)) / scale, (b - a.mean(0)) / scale
    size = np.mean(np.einsum('ij,ij->i', a, a))
    return a / np.sqrt(size), b / np.sqrt(size), scale * np.sqrt(size), names


def fit_fold(ix, y, crp, train, test, explain=False):
    design = np.column_stack([np.ones(len(ix)), crp, curvature(crp, train)])
    residual, base = fit_clinical_baseline(design, y, train, test)
    views = {view: linear_view(ix, train, test, view) for view in 'BF'}
    kernels = {view: (a @ a.T, b @ a.T) for view, (a, b, _, _) in views.items()}
    penalty = np.eye(len(train))
    beta = np.linalg.solve(kernels['B'][0] + kernels['F'][0] + penalty, residual)
    prediction = {'CRP': base, 'BF': base + (kernels['B'][1] + kernels['F'][1]) @ beta}
    if not explain:
        return prediction

    independent = fit_composition_models(ix, y, False, design, train, test, 'clr', linear=True)
    assert np.allclose(independent['BF_add'], prediction['BF'], atol=1e-12, rtol=0)
    prediction.update({view: independent[view] for view in 'BF'})
    terms, rows, logs, ranks = {}, [], {}, {}
    for view, (a, b, scale, names) in views.items():
        # A CLR score can be written as a zero-sum contrast of log proportions.
        weights = (a.T @ beta) / scale
        weights -= weights.mean()
        assert np.isclose(weights.sum(), 0., atol=1e-12)
        clr_train, clr_test, _ = composition_inputs(ix, train, test, view, 'clr')
        train_terms = (clr_train - clr_train.mean(0)) * weights
        test_terms = (clr_test - clr_train.mean(0)) * weights
        assert np.allclose(test_terms.sum(1), kernels[view][1] @ beta, atol=1e-12, rtol=0)
        terms[view] = test_terms.sum(1)
        ranks[view] = np.argsort(-train_terms.std(0), kind='stable')
        rows.extend(zip(names, weights, train_terms.std(0), test_terms.T))
        logs[view] = test_terms

    for n_top in (1, 2, 5, 10):
        top = sum(logs[v][:, ranks[v][:n_top]].sum(1) for v in 'BF')
        prediction[f'top_{n_top}_each'] = base + top
        prediction[f'without_top_{n_top}_each'] = prediction['BF'] - top
    assert np.allclose(terms['B'] + terms['F'], prediction['BF'] - base, atol=1e-12, rtol=0)
    return prediction, terms, rows


def refit_differences(ix, y, crp, folds, omitted):
    fold_differences = []
    for repeat in folds:
        differences = []
        for train, test in repeat:
            train, test = train[~np.isin(train, omitted)], test[~np.isin(test, omitted)]
            p = fit_fold(ix, y, crp, train, test)
            delta = ((y[test] - p['CRP']) ** 2 - (y[test] - p['BF']) ** 2) / y[train].var()
            differences.extend(delta)
        assert len(differences) == len(ix) - len(omitted)
        fold_differences.append(np.mean(differences))
    return np.asarray(fold_differences)


def check_fungal_contrast(ix, y, crp, folds, largest_gains, rows):
    names = ['F:Fusarium', 'F:Cladosporium', 'F:Candida']
    raw = CORE.X['F'][ix][:, [CORE.NAMES['F'].index(name) for name in names]]
    both_sides = (raw[:, :2] >= .0001).any(1) & (raw[:, 2] >= .0001)
    all_detected = (raw >= .0001).all(1)
    antibiotic = np.array([rows[i]['abx_used_pre_sampling'] == 'yes' for i in ix])
    records = []
    for omitted in ([], largest_gains):
        keep = ~np.isin(np.arange(len(ix)), omitted)
        heldout_residual = np.full((3, len(ix)), np.nan)
        for r, repeat in enumerate(folds):
            for train, test in repeat:
                train, test = train[keep[train]], test[keep[test]]
                design = np.column_stack([np.ones(len(ix)), crp, curvature(crp, train)])
                _, base = fit_clinical_baseline(design, y, train, test)
                heldout_residual[r, test] = y[test] - base
        residual = heldout_residual[:, keep].mean(0)
        for floor in (1e-6, 1e-5, 1e-4):
            log_proportions = np.log(raw[keep] + floor)
            contrast = log_proportions[:, :2].mean(1) - log_proportions[:, 2]
            subsets = {'all': np.ones(keep.sum(), bool), 'both_sides_detected': both_sides[keep],
                       'all_three_detected': all_detected[keep], 'pre_sample_abx_yes': antibiotic[keep],
                       'pre_sample_abx_no': ~antibiotic[keep]}
            for label, mask in subsets.items():
                rho = spearmanr(contrast[mask], residual[mask]).statistic
                records.append({'omitted': '+'.join(f'P{i+1:02}' for i in omitted), 'subset': label,
                                'n': int(mask.sum()), 'pseudocount_proportion': floor, 'spearman_rho': rho})
    return records


def run():
    cohort.verified_inputs()
    rows = read_metadata()
    _, definitions = targets(rows)
    target = next(t for t in definitions if t['tag'] == 'pct_ng_ml@Sep')
    ix, y = target['ix'], np.log1p(target['y'])
    crp = np.log1p([float(rows[i]['crp_mg_l']) for i in ix])
    groups = CORE.GROUPS[ix]
    n = len(ix)
    assert len(set(groups)) == n == 26
    folds = [list(GroupKFold(n_splits=4, shuffle=True, random_state=SEED + repeat).split(y, groups=groups))
             for repeat in range(3)]
    predictions, errors = {}, {}
    b_score, f_score = np.full((3, n), np.nan), np.full((3, n), np.nan)
    scores_by_genus = {}
    for r, repeat in enumerate(folds):
        for train, test in repeat:
            assert not set(groups[train]) & set(groups[test])
            prediction, terms, taxa = fit_fold(ix, y, crp, train, test, explain=True)
            b_score[r, test], f_score[r, test] = terms['B'], terms['F']
            for key, pred in prediction.items():
                predictions.setdefault(key, np.full((3, n), np.nan))[r, test] = pred
                errors.setdefault(key, np.full((3, n), np.nan))[r, test] = (y[test] - pred) ** 2 / y[train].var()
            multiplier = (2 * (y[test] - prediction['CRP']) - terms['B'] - terms['F']) / y[train].var()
            for name, weight, sd, contributions in taxa:
                g = scores_by_genus.setdefault(name, {'weights': [], 'sd': [], 'contributions': np.zeros((3, n)),
                                                     'attributed_gain': np.zeros((3, n))})
                g['weights'].append(weight)
                g['sd'].append(sd)
                g['contributions'][r, test] = contributions
                g['attributed_gain'][r, test] = contributions * multiplier

    assert all(np.isfinite(v).all() for v in errors.values())
    with (OUT / 'PCT弹性网模型误差.csv').open(encoding='utf-8-sig', newline='') as stream:
        prior = {r['model']: float(r['scaled_mse']) for r in csv.DictReader(stream)
                 if r['baseline'] == 'crp_only' and r['representation'] == 'clr'}
    for model, reference in [('CRP', 'clinical'), ('BF', 'ridge_linear_BF')]:
        assert np.isclose(errors[model].mean(), prior[reference], atol=1e-12, rtol=0)
    gain = errors['CRP'] - errors['BF']
    g_by_case = gain.mean(0)
    rank = np.argsort(-g_by_case, kind='stable')
    assert np.allclose(sum(d['attributed_gain'] for d in scores_by_genus.values()), gain, atol=1e-12, rtol=0)
    per_case = []
    for i in range(n):
        per_case.append({'case': f'P{i+1:02}', 'pct_ng_ml': float(target['y'][i]), 'crp_mg_l': float(rows[ix[i]]['crp_mg_l']),
                         'pre_sample_antibiotics': rows[ix[i]]['abx_used_pre_sampling'],
                         'crp_mse': float(errors['CRP'][:, i].mean()), 'joint_mse': float(errors['BF'][:, i].mean()),
                         'gain': g_by_case[i], 'bacterial_score': b_score[:, i].mean(), 'fungal_score': f_score[:, i].mean(),
                         'crp_log_pct_prediction': predictions['CRP'][:, i].mean(),
                         'joint_log_pct_prediction': predictions['BF'][:, i].mean()})
    deletions = []
    for k in (1, 2):
        for omit in combinations(range(n), k):
            keep = ~np.isin(np.arange(n), omit)
            refit = refit_differences(ix, y, crp, folds, omit)
            deletions.append({'omitted_n': k, 'omitted': '+'.join(per_case[i]['case'] for i in omit),
                              'fixed_gain': float(g_by_case[keep].mean()), 'refit_gain': float(refit.mean()),
                              'refit_better_repeats': int((refit > 0).sum())})

    genus = []
    for name, data in scores_by_genus.items():
        view = name[0]
        raw = CORE.X[view][ix, CORE.NAMES[view].index(name)]
        weights = np.array(data['weights'])
        genus.append({'genus': name, 'observed_at_0.01_pct_n': int((raw >= .0001).sum()),
                      'eligible_folds': len(weights), 'positive_folds': int((weights > 0).sum()),
                      'negative_folds': int((weights < 0).sum()), 'median_log_contrast_weight': np.median(weights),
                      'mean_train_term_sd': np.sum(data['sd']) / 12,
                      'mean_abs_heldout_term': np.abs(data['contributions']).mean(),
                      'attributed_scaled_mse_gain': data['attributed_gain'].mean()})
    genus.sort(key=lambda r: -r['mean_abs_heldout_term'])
    overall = []
    for model, loss in errors.items():
        delta = (errors['CRP'] - loss).mean(0)
        low, high = cohort.conditional_interval(delta, groups, np.random.default_rng(SEED))
        overall.append({'model': model, 'scaled_mse': loss.mean(), 'log_pct_mae': np.abs(predictions[model] - y).mean(),
                        'gain_from_CRP': delta.mean(), 'conditional_low': low, 'conditional_high': high})
    fungal_contrast = check_fungal_contrast(ix, y, crp, folds, sorted(rank[:2]), rows)
    for title, data in [('模型拆解', overall), ('逐病例误差', [per_case[i] for i in rank]),
                        ('剔除重训', deletions), ('菌属贡献', genus), ('真菌组成对比', fungal_contrast)]:
        save_csv('PCT线性核岭' + title + '.csv', data)


if __name__ == '__main__':
    run()
