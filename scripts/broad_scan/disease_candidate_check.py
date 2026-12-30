"""Learn disease-associated genus candidates locally and check fixed terms in Haak ICU data."""

import csv
import gzip
from collections import Counter

import numpy as np

from scan import A, CORE, OUT, ROOT, SEED, Y, cohort, coefficients, read_metadata, save_csv
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


def read_gzip(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def load_data():
    public = ROOT / 'outputs/46例PCA梯度与公开ICU复核/公开数据'
    metadata = [r for r in read_gzip(public / 'metadata.txt.gz') if r['Category'] in ('Sepsis', 'Non septic ICU')]
    ids = [r['sample'] for r in metadata]
    assert len(set(ids)) == len(ids) == 33
    data = [r for r in read_gzip(public / 'data.txt.gz') if r['sample'] in ids]
    local = np.flatnonzero(A == 0)
    assert (len(local), int(Y[local].sum())) == (46, 16)
    raw, external, names = {}, {}, {}
    for view, label in [('B', 'Bacteria'), ('F', 'Fungi')]:
        values = {(r['sample'], r['feature'].casefold()): float(r['value']) for r in data if r['view'] == label}
        shared = {k for _, k in values}
        selected = [j for j, name in enumerate(CORE.NAMES[view]) if name[2:].casefold() in shared]
        names[view] = [CORE.NAMES[view][j] for j in selected]
        raw[view] = CORE.X[view][local][:, selected]
        external[view] = np.array([[values[patient, name[2:].casefold()] for name in names[view]] for patient in ids])
    clinical = read_metadata()
    own = np.array([[float(clinical[i]['age']), clinical[i]['sex'] == 'M', float(clinical[i]['charlson_index'])]
                    for i in local])
    public_clinical = np.array([[float(r['Age']), r['Sexs'].casefold() in ('m','male'),
                                 sum(r[k].upper() == 'TRUE' for k in ('Penicillins', 'Cephalosporins', 'Carbapenems',
                                     'Macrolides', 'Aminoglycosides', 'Quinolones', 'Co_trimoxazole', 'Metronidazole', 'Vancomycin'))]
                                for r in metadata])
    public_y = np.array([r['Category'] == 'Sepsis' for r in metadata], int)
    assert public_y.sum() == 24 and np.ptp(public_clinical[:, 1]) > 0
    return local, raw, external, names, own, public_clinical, public_y


def residual(x, q):
    return x - q @ (q.T @ x)


def score(x, y):
    den = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / den) if den > 1e-9 else 0.


def clr(x):
    return x - x.mean(1, keepdims=True)


def learn(raw, names, clinical, y):
    n = len(y)
    present = {v: x >= .0001 for v, x in raw.items()}
    minimum = max(3, int(np.ceil(.15 * n))) if n < 46 else 8
    panel = {v: np.flatnonzero(p.sum(0) >= minimum) for v,p in present.items()}
    log = {v: np.log(raw[v] + 1e-6) for v in 'BF'}
    q = np.linalg.qr(np.column_stack([np.ones(n), clinical]))[0]
    y_adj = residual(y, q)
    def enough(vi, i, vj, j):
        return (present[vi][:, i] & present[vj][:, j]).sum() >= (5 if n == 46 else 4)
    fungal = [(score(residual(log['F'][:, i] - log['F'][:, j], q), y_adj), i, j)
              for offset, i in enumerate(panel['F']) for j in panel['F'][offset+1:] if enough('F',i,'F',j)]
    normalized = {v: clr(log[v][:, panel[v]]) for v in 'BF'}
    b, f = [cohort.scale(normalized[v], normalized[v])[0] for v in 'BF']
    br, fr = residual(b,q), residual(f,q)
    crossed = []
    for a, i in enumerate(panel['B']):
        b_unit = br[:, a] / max(np.linalg.norm(br[:, a]), 1e-12)
        f_clean = fr - np.outer(b_unit, b_unit @ fr)
        f_unit = f_clean / np.maximum(np.linalg.norm(f_clean, axis=0),1e-12)
        prod = residual(b[:, a,None] * f, q)
        prod -= np.outer(b_unit, b_unit @ prod) + f_unit * (f_unit * prod).sum(0)
        yt = y_adj - b_unit * (b_unit @ y_adj)
        y_res = yt[:,None] - f_unit * (f_unit * yt[:,None]).sum(0)
        for c, j in enumerate(panel['F']):
            if enough('B',i,'F',j):
                crossed.append((score(prod[:,c],y_res[:,c]), i, j))
    chosen = {}
    for key, candidates in [('ratio', fungal), ('interaction', crossed)]:
        rho, i, j = max(candidates, key=lambda r: abs(r[0]))
        left = 'F' if key == 'ratio' else 'B'
        chosen[key] = {'key':key, 'names':(names[left][i],names['F'][j]), 'indices':(i,j), 'panel':panel,
                       'direction':1 if rho > 0 else -1, 'n_candidates':len(candidates), 'rank_score':rho}
    return chosen


def candidate_terms(log, candidate):
    i, j = candidate['indices']
    if candidate['key'] == 'ratio':
        return np.empty((len(log['F']), 0)), log['F'][:, i] - log['F'][:, j]
    terms = []
    for v, k in [('B',i), ('F',j)]:
        panel = candidate['panel'][v]
        terms.append(clr(log[v][:,panel])[:, np.flatnonzero(panel==k)[0]])
    return np.column_stack(terms), None


def heldout_loss(y, clinical, log, candidate, train, test):
    main, x = candidate_terms(log, candidate)
    a, b = cohort.scale(main[train], main[test])
    if x is None:
        train_term, test_term = a.prod(1), b.prod(1)
    else:
        train_term, test_term = x[train], x[test]
    a, b = np.column_stack([clinical[train],a]), np.column_stack([clinical[test],b])
    result = []
    for left, right in [(a,b), (np.column_stack([a,train_term]), np.column_stack([b,test_term]))]:
        left, right = cohort.scale(left, right)
        p = LogisticRegression(C=1., max_iter=2000).fit(left,y[train]).predict_proba(right)[:,1]
        result.append(cohort.loss(y[test],p))
    return result[0], result[1]


def effect(y, clinical, log, candidate, groups, omitted=None):
    main, x = candidate_terms(log, candidate)
    if omitted is not None:
        mask = groups != omitted
        main, y, clinical, groups = main[mask], y[mask], clinical[mask], groups[mask]
        x = None if x is None else x[mask]
    main = cohort.scale(main,main)[0]
    if x is None:
        x = main.prod(1)
    z = np.column_stack([np.ones(len(y)), clinical, main])
    q = np.linalg.qr(z)[0]
    predictor = residual((x - x.mean()) / x.std(), q)
    outcome = residual(y,q)
    gm = (np.unique(groups)[:,None] == groups).astype(float)
    beta, p = coefficients(predictor[:,None],outcome,gm,z.shape[1],np.square(q).sum(1)[:,None])
    return float(beta[0]), float(p[0])


def run(archive):
    cohort.verified_inputs()
    reads,_ = cohort.read_depth(archive)
    ix, raw, external, names, own, ext, public_y = load_data()
    groups, y = CORE.GROUPS[ix], Y[ix]
    log = {v: np.log(x+1e-6) for v,x in raw.items()}
    folds, records = [], []
    for r in range(3):
        split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED+r)
        for k, (train, test) in enumerate(split.split(y,y,groups)):
            assert not set(groups[train]) & set(groups[test])
            assert len(set(y[train])) == 2
            for key, candidate in learn({v:x[train] for v,x in raw.items()},names,own[train,:2],y[train]).items():
                a,b = heldout_loss(y,own[:,:2],log,candidate,train,test)
                folds.append({'family':key,'repeat':r+1,'fold':k+1,'first':candidate['names'][0],
                              'second':candidate['names'][1],'direction':candidate['direction'],
                              'n_test':len(test),'reference_loss':a.sum(),'candidate_loss':b.sum()})
    fixed = learn(raw,names,own[:,:2],y)
    for key, candidate in fixed.items():
        local_beta,_ = effect(y,own[:,:2],log,candidate,groups)
        assert np.sign(local_beta) == candidate['direction']
        selected = [r for r in folds if r['family']==key]
        exact = sum((r['first'],r['second'])==candidate['names'] and r['direction']==candidate['direction'] for r in selected)
        print(key, candidate['names'], candidate['n_candidates'], exact, Counter((r['first'],r['second']) for r in selected).most_common(3))
        n = sum(r['n_test'] for r in selected)
        print('heldout',sum(r['reference_loss'] for r in selected)/n,sum(r['candidate_loss'] for r in selected)/n)
        for label, ys, zs, xs, gs in [('local',y,own[:,:2],log,groups),
             ('local_alt_pseudocount',y,own[:,:2],{v:np.log(x+1e-5) for v,x in raw.items()},groups),
             ('local_adjusted',y,np.column_stack([own,np.log(reads[ix])]),log,groups),
             ('external',public_y,ext[:,:2],external,np.arange(len(public_y))),
             ('external_adjusted',public_y,ext,external,np.arange(len(public_y)))]:
            beta,p = effect(ys,zs,xs,candidate,gs)
            signs = [effect(ys,zs,xs,candidate,gs,omitted=g)[0] for g in np.unique(gs)]
            # Recover the interval from the same group-robust t statistic.
            df = len(set(gs))-1
            stat = t.isf(p/2,df)
            interval = t.ppf(.975,df)*abs(beta)/stat if 0 < stat < np.inf else np.nan
            p_directional = p/2 if beta*local_beta>0 else 1-p/2
            records.append({'family':key,'first':candidate['names'][0],'second':candidate['names'][1],
                            'cohort':label,'n':len(ys),'beta':beta,'ci_low':beta-interval,'ci_high':beta+interval,
                            'p_two_sided':p,'directional_bonferroni':min(1.,2*p_directional) if label.startswith('external') else '',
                            'leave_group_out_min':min(signs),'leave_group_out_max':max(signs),'local_selected_folds':exact})
            print(label, round(beta,4), [round(beta-interval,4),round(beta+interval,4)], round(p,4), [round(min(signs),4),round(max(signs),4)])
    save_csv('疾病候选留出.csv', folds)
    save_csv('疾病候选外部复核.csv', records)


if __name__ == '__main__':
    from pathlib import Path
    import sys
    run(Path(sys.argv[1]))
