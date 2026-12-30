"""Recover the existing PCT selection evidence without changing the models."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import decompose_pct_ridge as linear
import scan


OUT = scan.ROOT / 'outputs/FIM脓毒症肠道微生态论文/PCT_选择记录与分组误差'
REPS = ('sqrt', 'clr')
POPS = {'ICU': 'Sepsis and healthy examination controls', 'Sep': 'Sepsis only'}
SELECTED = {'Cladosporium', 'Fusarium', 'Candida'}
S10A = 'S10a_Clinical_Screen_99_Target_Population_Results.csv'
S10B = 'S10b_Clinical_Screen_Held_Out_Fold_Errors.csv'
S11A = 'S11a_PCT_CLR_Linear_Fungal_Weight_Summary.csv'
S11B = 'S11b_PCT_CLR_Linear_Weights_By_Fold.csv'
S12 = 'S12_Pooled_PCT_Error_By_Group.csv'


def read_csv(name):
    with (scan.OUT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_depth():
    provenance = json.loads((scan.WORK / 'summary.json').read_text(encoding='utf8'))['source']
    prior_work = scan.ROOT.parents[1] / '2026-10-28' / scan.ROOT.name / 'work/sequencing_report'
    raw_bytes = (prior_work / provenance['entry']).read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == provenance['entry_sha256']
    rows = csv.DictReader(raw_bytes.decode('utf-8-sig').splitlines(), delimiter='\t')
    reads = {row['SampleID']: int(row['Non-singleton']) for row in rows}
    depth = np.asarray([reads[i] for i in scan.CORE.IDS])
    assert (depth > 0).all()
    return np.log(depth)


def folds(target, repeat):
    y, ix = target['y'], target['ix']
    options = dict(n_splits=4, shuffle=True, random_state=scan.SEED + repeat)
    groups = scan.CORE.GROUPS[ix]
    if target['binary']:
        return scan.StratifiedGroupKFold(**options).split(y, y, groups)
    return scan.GroupKFold(**options).split(y, groups=groups)


def export_screen(targets, metadata, depth):
    archive = {(r['target'], r['representation']): r for r in read_csv('AI临床目标扫描.csv')}
    combined, fold_rows, ranking = [], [], defaultdict(list)
    for target in targets:
        tag, ix, y, name, domain, binary = (
            target[k] for k in ('tag', 'ix', 'y', 'field', 'domain', 'binary')
        )
        metric = 'Brier' if binary else 'normalized_MSE'
        label = dict(clinical_field=name, positive_category=target['category'],
                     population=POPS[domain], n=len(ix), metric=metric)
        wide = dict(label)
        for rep in REPS:
            saved = archive.pop((tag, rep))
            assert saved['metric'] == metric and int(saved['n']) == len(ix)
            rep_losses = []
            for repeat in range(3):
                losses = np.full((len(ix), 2), np.nan)
                for fold, (train, test) in enumerate(folds(target, repeat), 1):
                    groups = scan.CORE.GROUPS[ix]
                    assert not set(groups[train]) & set(groups[test])
                    pred = scan.fit_predictions(ix, y, binary, metadata, depth, name, train, test, rep)
                    denominator = 1. if binary else y[train].std() ** 2
                    assert denominator > 1e-12
                    model_errors = [(pred[m] - y[test]) ** 2 / denominator for m in ('B', 'BF_add')]
                    assert np.isnan(losses[test]).all()
                    losses[test] = np.column_stack(model_errors)
                    single, joint = losses[test].mean(0)
                    fold_rows.append(dict(label, representation=rep, repeat=repeat + 1, fold=fold,
                                          training_n=len(train), held_out_n=len(test),
                                          loss_B=single, loss_BF_add=joint,
                                          delta_BF_add_minus_B=(losses[test, 1] - losses[test, 0]).mean()))
                assert np.isfinite(losses).all()
                rep_losses.append(losses)
            rep_losses = np.asarray(rep_losses)
            repeat_deltas = (rep_losses[:, :, 1] - rep_losses[:, :, 0]).mean(axis=1)
            recorded = [float(saved[k]) for k in ('B', 'BF_add', 'F_given_B')]
            reconstructed = [*rep_losses.mean(axis=(0, 1)), repeat_deltas.mean()]
            assert np.allclose(recorded, reconstructed, atol=1e-10, rtol=0), (tag, rep, recorded, reconstructed)
            better = int((repeat_deltas < 0).sum())
            assert int(saved['F_given_B_better_repeats']) == better, (tag, rep)
            wide.update({f'{rep}_loss_B': recorded[0], f'{rep}_loss_BF_add': recorded[1],
                         f'{rep}_delta_BF_add_minus_B': recorded[2], f'{rep}_better_repeats': better})
            wide.update({f'{rep}_delta_repeat_{i}': delta for i, delta in enumerate(repeat_deltas, 1)})
            ranking[(domain, metric, rep)].append(wide)
        combined.append(wide)
    assert not archive and len(combined) == 99 and len(fold_rows) == 2376
    assert sum(all(r[f'{rep}_delta_BF_add_minus_B'] < 0 for rep in REPS) for r in combined) == 24
    assert sum(all(r[f'{rep}_better_repeats'] == 3 for rep in REPS) for r in combined) == 14
    for (_, _, rep), bucket in ranking.items():
        ordered = sorted(r[f'{rep}_delta_BF_add_minus_B'] for r in bucket)
        for row in bucket:
            row[f'{rep}_rank_within_population_metric'] = ordered.index(row[f'{rep}_delta_BF_add_minus_B']) + 1
            row[f'{rep}_rank_group_size'] = len(bucket)
    combined.sort(key=lambda r: (r['population'], r['metric'], r['clr_rank_within_population_metric']))
    write_csv(S10A, combined)
    write_csv(S10B, fold_rows)
    return [row for row in combined if row['clinical_field'] == 'pct_ng_ml']


def export_weights(target, metadata):
    archive = {r['genus'][2:]: r for r in read_csv('PCT线性核岭菌属贡献.csv') if r['genus'].startswith('F:')}
    ix, y = target['ix'], np.log1p(target['y'])
    crp = np.log1p([float(metadata[i]['crp_mg_l']) for i in ix])
    fungal_names = list(scan.CORE.NAMES['F'])
    raw = scan.CORE.X['F'][ix]
    losses = np.full((3, len(ix), 2), np.nan)
    details = []
    for repeat in range(3):
        for fold, (train, test) in enumerate(folds(target, repeat), 1):
            pred, terms, taxa = linear.fit_fold(ix, y, crp, train, test, explain=True)
            variance = y[train].var()
            losses[repeat, test] = np.column_stack([(y[test] - pred[m]) ** 2 / variance for m in ('CRP', 'BF')])
            multiplier = (2 * (y[test] - pred['CRP']) - terms['B'] - terms['F']) / variance
            by_genus = {name[2:]: (weight, sd, contributions) for name, weight, sd, contributions in taxa
                        if name.startswith('F:')}
            rank_sd = {name: i for i, name in enumerate(
                sorted(by_genus, key=lambda name: -by_genus[name][1]), 1)}
            rank_abs_weight = {name: i for i, name in enumerate(
                sorted(by_genus, key=lambda name: -abs(by_genus[name][0])), 1)}
            threshold_n = max(3, int(np.ceil(.15 * len(train))))
            detected = (raw[train] >= .0001).sum(axis=0)
            for genus in archive:
                eligible = genus in by_genus
                detected_n = detected[fungal_names.index('F:' + genus)]
                assert eligible == (detected_n >= threshold_n)
                weight, sd, contributions = by_genus.get(genus, (None, 0., np.zeros(len(test))))
                details.append(dict(genus=genus, in_reported_contrast=int(genus in SELECTED),
                                    repeat=repeat + 1, fold=fold, training_n=len(train), held_out_n=len(test),
                                    train_detected_at_0_01_percent_n=detected_n, min_training_detected_n=threshold_n,
                                    eligible=int(eligible), log_contrast_weight=weight,
                                    weight_sign=int(np.sign(weight)) if eligible else None,
                                    train_term_sd=sd if eligible else None,
                                    rank_by_train_term_sd=rank_sd.get(genus),
                                    rank_by_absolute_weight=rank_abs_weight.get(genus),
                                    mean_abs_heldout_term=np.abs(contributions).mean(),
                                    attributed_scaled_mse_gain=np.mean(contributions * multiplier)))
    simple = {r['model']: float(r['scaled_mse']) for r in read_csv('PCT弹性网模型误差.csv')
              if r['baseline'] == 'crp_only' and r['representation'] == 'clr'}
    assert np.isfinite(losses).all()
    assert np.allclose(losses.mean(axis=(0, 1)), [simple['clinical'], simple['ridge_linear_BF']], atol=1e-10, rtol=0)
    assert len(archive) == 46 and len(details) == 12 * len(archive)
    results = []
    for rank, (genus, initial) in enumerate(archive.items(), 1):
        records = [r for r in details if r['genus'] == genus]
        eligible = [r for r in records if r['eligible']]
        weights = np.array([r['log_contrast_weight'] for r in eligible])
        verified = dict(eligible_folds=len(eligible), positive_folds=int((weights > 0).sum()),
                        negative_folds=int((weights < 0).sum()), median_log_contrast_weight=np.median(weights),
                        mean_train_term_sd=sum(r['train_term_sd'] for r in eligible) / 12)
        for metric in ('mean_abs_heldout_term', 'attributed_scaled_mse_gain'):
            verified[metric] = np.average([r[metric] for r in records], weights=[r['held_out_n'] for r in records])
        assert np.allclose(list(verified.values()), [float(initial[k]) for k in verified], atol=1e-10, rtol=0), genus
        assert int(initial['observed_at_0.01_pct_n']) == (raw[:, fungal_names.index('F:' + genus)] >= .0001).sum()
        results.append(dict(rank_by_mean_abs_heldout_term=rank, genus=genus, in_reported_contrast=int(genus in SELECTED),
                            observed_at_0_01_percent_n=int(initial['observed_at_0.01_pct_n']),
                            **{k: initial[k] for k in verified}))
    write_csv(S11A, results)
    write_csv(S11B, details)


def export_pooled_errors():
    archive = {(r['representation'], r['subset'], r['model']): r
               for r in read_csv('PCT非线性CRP模型误差.csv') if r['target'] == 'pct_ng_ml@ICU'}
    results = []
    model_pairs = {
        'full_clinical_CRP_spline': ('rbf_B', 'rbf_BF'),
        'full_clinical_CRP_spline_and_group_specific_linear_CRP_slope': ('rbf_B_group_slopes', 'rbf_BF_group_slopes'),
        'group_and_CRP_spline_only': ('crp_minimal_spline_rbf_B', 'crp_minimal_spline_rbf_BF'),
    }
    subgroups = [('all', 'Combined'), ('cases', 'Sepsis cases'), ('controls', 'Healthy examination controls')]
    for baseline, models in model_pairs.items():
        for rep in REPS:
            rows = []
            for subset, subgroup in subgroups:
                b, joint = [archive[(rep, subset, model)] for model in models]
                assert b['n'] == joint['n']
                row = dict(clinical_baseline=baseline, representation=rep, subgroup=subgroup, n=int(b['n']))
                for field in ('scaled_mse', 'log_pct_mae'):
                    a, c = float(b[field]), float(joint[field])
                    row.update({f'{field}_B': a, f'{field}_BF': c, f'{field}_delta_BF_minus_B': c - a})
                rows.append(row)
            all_rows, cases, controls = rows
            assert (all_rows['n'], cases['n'], controls['n']) == (56, 26, 30)
            for field in ('scaled_mse', 'log_pct_mae'):
                for contrast in ('B', 'BF', 'delta_BF_minus_B'):
                    key = field + '_' + contrast
                    assert np.isclose(all_rows[key], np.average([cases[key], controls[key]], weights=[26, 30]),
                                      atol=1e-10, rtol=0)
                delta = field + '_delta_BF_minus_B'
                assert cases[delta] < 0 < controls[delta]
            results.extend(rows)
    write_csv(S12, results)


def main():
    scan.cohort.verified_inputs()
    depth = load_depth()
    metadata = scan.read_metadata()
    _, targets = scan.targets(metadata)
    assert len({r['field'] for r in targets}) == 61
    assert sum(r['domain'] == 'ICU' for r in targets) == 33
    case_pct = next(r for r in targets if r['tag'] == 'pct_ng_ml@Sep')
    OUT.mkdir(parents=True, exist_ok=True)
    pct = export_screen(targets, metadata, depth)
    export_weights(case_pct, metadata)
    export_pooled_errors()
    print(json.dumps(pct, indent=2))


if __name__ == '__main__':
    main()
