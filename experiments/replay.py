"""CPU replay. Python 3.10+, NumPy. No network or GPU needed."""
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / 'data', ROOT / 'results'
SEED = 88427
BOOT = 4000
DRAWS = 20000


def load(name):
    with (DATA / name).open(encoding='utf8') as f:
        yield from csv.DictReader(f)


def table(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def winner(votes, finished):
    """If unfinished votes still matter return None. Ties go to earliest index."""
    pos = np.flatnonzero(finished)
    if not len(pos):
        return None
    c = Counter(votes[j] for j in pos)
    first = {votes[j]: j for j in reversed(pos)}
    w = max(c, key=c.get)  # Counter keeps order of first appearance
    r = len(votes) - len(pos)
    if not r or c[w] > r + max((v for z, v in c.items() if z != w), default=0):
        return w
    # Could giving all unobserved votes to any one challenger beat w?
    j = np.flatnonzero(~finished)[0]
    for z in [None] + [z for z in c if z != w]:
        if c[z] + r > c[w] or (c[z] + r == c[w] and min(first.get(z, j), j) < first[w]):
            return None
    return w


def verify_lock():
    # Exhaustive for a ternary alphabet, including non-prefix completion orders.
    for n in range(1, 7):
        possibilities = defaultdict(set)
        for votes in itertools.product(range(3), repeat=n):
            w = Counter(votes).most_common(1)[0][0]
            for mask in itertools.product([True, False], repeat=n):
                state = tuple(z if keep else None for z, keep in zip(votes, mask))
                possibilities[state].add(w)
        for state, wins in possibilities.items():
            w = winner(state, np.array([z is not None for z in state]))
            if w is not None:
                assert wins == {w}
            # An extra never-seen label cannot win more easily than an existing competitor.
            if len(wins) == 1:
                assert w == next(iter(wins))


def replay_votes():
    runs = defaultdict(list)
    for r in load('votes.csv'):
        runs[r['run'], int(r['question'])].append(tuple(int(r[z]) for z in
            ('draw', 'tokens', 'answer_id', 'correct', 'k')))
    records = []
    idx = np.arange(16)
    for (run, question), group in sorted(runs.items()):
        group.sort()
        assert len(group) == group[0][-1] and len(group) % 16 == 0
        assert [g[0] for g in group] == list(range(1, len(group)+1))
        for j in range(0, len(group), 16):
            _, t, z, y, _ = np.array(group[j:j+16]).T
            full = Counter(z).most_common(1)[0][0]
            ref = int(y[list(z).index(full)])
            row = dict(run=run, question=question, start=j+1, full=t.sum(),
                       full_winner=full, correct=ref)
            for batch in [1, 4]:
                for k in range(batch, 17, batch):
                    w = winner(z, idx < k)
                    if w is not None:
                        break
                assert w == full
                row[f'batch{batch}'] = t[:k].sum()
                row[f'draws{batch}'] = k
                row[f'winner{batch}'] = w
            for limit in sorted(set((t+127)//128*128)):
                w = winner(z, t <= limit)
                if w is not None:
                    break
            assert w == full
            row['parallel'] = np.minimum(limit, t).sum()
            row['winner_parallel'] = w
            for k in range(1, 9):
                row[f'cost{k}'] = t[:k].sum()
                row[f'hits{k}'] = y[:k].sum()
            assert row['draws1'] >= 8
            records.append(row)
    assert len(records) == 480
    table('vote_groups.csv', records)
    c = lambda key: np.array([r[key] for r in records])
    prompt = c('question')
    assert np.all(np.bincount(prompt)[1:] == 16)
    summary = []
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(30, [1/30]*30, size=BOOT)
    weight = counts[:, prompt-1]
    for key in ['full', 'batch1', 'batch4', 'parallel']:
        gains = 1 - (weight @ c(key)) / (weight @ c('full'))
        n = c('draws'+key[-1]) if key.startswith('batch') else np.full(len(records), 16)
        summary.append(dict(schedule=key, groups=len(records), correct=c('correct').sum(),
                            tokens=c(key).sum(), saved=1-c(key).sum()/c('full').sum(),
                            low=np.quantile(gains, .025), high=np.quantile(gains,.975),
                            attempts=n.sum(), avg_draws=n.mean(),
                            saved_groups=(c(key)<c('full')).sum()))
    table('vote_summary.csv', summary)
    print('Vote results', summary)
    return records


def q_opt(s, r):
    if not (0 <= r < s < 1):
        return 1.
    return float(np.clip(np.sqrt((1-s)*r/(s*(1-r))), .1, 1.))


def moments(t, y, spent, b, q, fixed=0):
    """Empirical iid distribution, integrate over independent continuation coins."""
    v = y.var()
    c = fixed + t.mean()
    s = (t-spent).mean()/c
    rem = (y-b)**2
    r = rem.mean()/v
    cost = (fixed + spent + q*(t-spent)).mean()
    extra = ((1/q-1)*rem).mean()
    return dict(s=s, r=r, per_attempt=cost/c, n_ratio=1+extra/v,
                saved=1-cost/c*(1+extra/v), cost=cost, variance=v+extra)


def multilevel(t, y, folds, fixed):
    """Use all dyadic checkpoints supported by the training folds; no prefix features."""
    cost = np.zeros(len(t))
    extra = np.zeros(len(t))
    for f in range(5):
        tr, va = folds != f, folds == f
        cuts = [j for j in [128,256,512,1024,2048,4096,8192,16384]
                if 15 <= np.sum(tr & (t>j)) < tr.sum()]
        cap = [*cuts, np.iinfo(np.int32).max]
        center = [y[tr & (t>j)].mean() for j in cuts]
        risk = [y[tr].var()] + [np.mean((t[tr]>j)*(y[tr]-m)**2)
                                 for j,m in zip(cuts,center)] + [0.]
        a = -np.diff(risk)
        c = np.diff([0.] + [fixed + np.minimum(t[tr],j).mean() for j in cap])
        assert np.all(a>=-1e-10) and np.all(c>=0)
        blocks = pool(a.clip(min=0),c)
        pi = np.zeros(len(cap))
        start = 0
        for x,z,i in blocks:
            assert z>0
            pi[start:i] = np.sqrt(x/z)
            start = i
        pi = np.maximum(pi/pi[0], .1)
        prev = 0
        for j,p in zip(cap,pi):
            cost[va] += (np.minimum(t[va],j)-np.minimum(t[va],prev))*p
            prev = j
        for j,m,d in zip(cuts,center,np.diff(1/pi)):
            extra[va] += (t[va]>j)*(y[va]-m)**2*d
    return cost, extra


def pool(a,c):
    blocks = []
    for i, (ai,ci) in enumerate(zip(a,c),1):
        while blocks and blocks[-1][0]*ci <= ai*blocks[-1][1]:
            ap, cp, _ = blocks.pop()
            ai, ci = ai+ap, ci+cp
        blocks.append((ai,ci,i))
    return blocks


def oracle_envelope(t, y, fixed=0):
    """Empirical optimum for independent nested time limits and tail centering.
    No prefix features. For diagnosis only. Uses labels in the evaluation population.
    """
    n, h = len(y), int(t.max())
    tail = n - np.bincount(t, minlength=h+1).cumsum()
    sy = y.sum() - np.bincount(t, weights=y, minlength=h+1).cumsum()
    risk = np.zeros(h+1)
    risk[:h] = sy[:-1]*(1-sy[:-1]/tail[:-1])/n
    a = -np.diff(risk)
    c = tail[:-1]/n
    c[0] += fixed
    assert np.min(a)>-1e-12 and np.isclose(a.sum(), y.var())
    assert np.isclose(c.sum(), t.mean()+fixed)
    gap = 1-np.cumsum(c)[:-1]/c.sum()-risk[1:-1]/risk[0]
    # Pool adjacent ratios until they decrease. Costs inside each block share a probability.
    blocks = pool(a.clip(min=0),c)
    root = sum(np.sqrt(x*z) for x,z,_ in blocks)
    gain = 1-root**2/(risk[0]*c.sum())
    if np.max(gap)<=1e-11:
        assert abs(gain)<1e-9
        gain=0.
    # Evaluate the limiting survival curve to check the value independently.
    pi = np.zeros(h)
    start = 0
    for x,z,i in blocks:
        pi[start:i] = np.sqrt(x/z)
        start = i
    pi /= pi[0]
    assert np.all(np.diff(pi)<=1e-10)
    inv = 1/np.maximum(pi,1e-12)
    variance = y.var()+risk[1:-1]@np.diff(inv)
    assert np.isclose(root**2, variance*(c@pi),rtol=2e-8)
    return dict(cuts=h-1,positive_cuts=int((gap>1e-12).sum()), max_gap=gap.max(),
                best_gap_cut=int(gap.argmax()+1), blocks=len(blocks), upper_saving=gain)


def single():
    groups = defaultdict(list)
    for r in load('single.csv'):
        groups[r['model'], r['bench'], r['mode']].append(
            [int(r[z]) for z in ('question','draw','tokens','correct','within_2048')])
    assert len(groups)==9 and sum(map(len,groups.values()))==4686
    rows, choices, oracle = [], [], []
    prefix = np.r_[0., np.cumsum(1/np.sqrt(np.arange(1,32769)))]
    for key, group in sorted(groups.items()):
        model, bench, mode = key
        ids, draws, t, y, hard = np.array(sorted(group)).T
        for overhead in [0, 512]:
            oracle.append(dict(model=model,bench=bench,mode=mode,fixed=overhead,
                               **oracle_envelope(t,y,overhead)))
        uniq, inv, nums = np.unique(ids, return_inverse=True, return_counts=True)
        assert nums.min()==nums.max() and len(set(zip(ids,draws)))==len(t)
        assert t.min()>0 and t.max() <= (16384 if bench=='math500' else 32768)
        folds = np.random.default_rng(SEED).permutation(len(uniq))[inv.flatten()] % 5
        # Pilot and validation split by question, not individual rollouts.
        q = np.ones(len(t))
        b = y.astype(float)
        spent = t.copy()
        for f in range(5):
            tr, va = folds!=f, folds==f
            best, tau, center, prob = 0., 0, 0., 1.
            for cut in [128,256,512,1024,2048,4096,8192,16384]:
                tail = tr & (t>cut)
                if tail.sum()<15 or tr.sum()==tail.sum():
                    continue
                m = y[tail].mean()
                s = (t[tr]-cut).clip(min=0).sum()/t[tr].sum()
                r = ((y[tail]-m)**2).sum()/tr.sum()/y[tr].var()
                p = q_opt(s,r)
                g = 1-(1-s*(1-p))*(1+r*(1/p-1))
                if g>best+1e-12:
                    best, tau, center, prob = g, cut, m, p
            if tau:
                mask = va & (t>tau)
                b[mask], q[mask], spent[mask] = center, prob, tau
            choices.append(dict(model=model, bench=bench, mode=mode, fold=f, tau=tau,
                                b=center, q=prob, pilot_saving=best, heldout_n=va.sum()))
        root_ratio = prefix[t].mean()*((np.sqrt(t)*y*y).mean()-y.mean()**2)/(t.mean()*y.var())
        m = moments(t,y,spent,b,q)
        # Include fixed per-attempt setup with the policy kept frozen.
        ft = moments(t,y,spent,b,q,512)
        # Sensitivity to the question mix at the already fitted policies.
        m0 = (t-spent)*(1-q)
        extra = (1/q-1)*(y-b)**2
        w = np.random.default_rng(SEED+7).multinomial(len(uniq),np.ones(len(uniq))/len(uniq),size=BOOT)
        def avg(x):
            return w @ np.bincount(inv.flatten(), weights=x) / len(y)
        mu = avg(y)
        bs = 1-(1-avg(m0)/avg(t))*(1+avg(extra)/(mu*(1-mu)))
        # Retrospective sensitivity: same simple rule on every source.
        a = 1024
        simple = moments(t, y, np.minimum(t,a), np.where(t>a,.8,y), .4)
        # Stratified design: same number of samples per question, fixed n.
        within = y.reshape(len(uniq),-1).var(axis=1, ddof=1).mean()
        strat = 1-m['per_attempt']*(1+extra.mean()/within)
        def multi_stats(fixed):
            c, e = multilevel(t, y, folds, fixed)
            ratio = (fixed+c.mean())/(fixed+t.mean())
            g = 1-(fixed+avg(c))/(fixed+avg(t))*(1+avg(e)/(mu*(1-mu)))
            return (1-ratio*(1+e.mean()/y.var()), 1-ratio*(1+e.mean()/within),
                    np.quantile(g,.025), np.quantile(g,.975))
        mg, ms, ml, mh = multi_stats(0)
        mg512, ms512, _, _ = multi_stats(512)
        row = dict(model=model,bench=bench,mode=mode,prompts=len(uniq),n=len(t),
                   mean_tokens=t.mean(), accuracy=y.mean(), cap2048_acc=hard.mean(),
                   cap2048_saved=1-np.minimum(t,2048).sum()/t.sum(), root_ratio=root_ratio,
                   attempted_saving=1-m['per_attempt'], n_ratio=m['n_ratio'],
                   saved=m['saved'], low=np.quantile(bs,.025),high=np.quantile(bs,.975),
                   saved_fixed512=ft['saved'], saved_stratified=strat, fixed_rule_saved=simple['saved'],
                   multilevel=mg, multilevel512=mg512, multi_strat=ms, multi_strat512=ms512,
                   multi_low=ml, multi_high=mh)
        rows.append(row)
        print(key, 'sqrt cost x %.2f, CV %.3f [%.3f,%.3f], fixed512 %.3f, strat %.3f'%(
            root_ratio,m['saved'],row['low'],row['high'],ft['saved'],strat))
    table('single_summary.csv', rows)
    table('single_policies.csv', choices)
    table('oracle.csv', oracle)


def simulate(t, y, a, b, q, budget, seed):
    """Hard pathwise cap. Discard only the last incomplete round. No clipping."""
    rng = np.random.default_rng(seed)
    estimates, counts = [], []
    cost = (a+q*(t-a)).mean()
    for start in range(0,DRAWS,250):
        n = min(250, DRAWS-start)
        total, score = np.zeros(n, dtype=np.int64), np.zeros(n)
        num = np.zeros(n, dtype=np.int64)
        rows = np.arange(n)
        while len(rows):
            width = int(max(32, (budget-total[rows]).max()/cost*1.25))
            idx = rng.integers(len(t),size=(len(rows),width))
            keep = rng.random(idx.shape)<q
            c = np.where(keep,t[idx],a[idx])
            z = b[idx]+keep*(y[idx]-b[idx])/q
            valid = (np.cumsum(c,axis=1)+total[rows,None])<=budget
            total[rows] += (valid*c).sum(1)
            score[rows] += (valid*z).sum(1)
            num[rows] += valid.sum(1)
            rows = rows[valid[:,-1]]
        assert total.max()<=budget and num.min()>=3
        estimates.extend(score/num)
        counts.extend(num)
    err = np.asarray(estimates)-y.mean()
    return dict(budget=int(budget), repetitions=DRAWS, target=y.mean(), mean_n=np.mean(counts),
                bias=err.mean(), rmse=np.mean(err**2)**.5, mc_se_rmse=np.std(err**2,ddof=1)/
                (2*np.mean(err**2)**.5*DRAWS**.5))


def vote_metric(records):
    # Run-level split on the same 30 questions. This is exploratory, not a new benchmark.
    tr = [r for r in records if r['run'] != '20260312_163117']
    te = [r for r in records if r['run'] == '20260312_163117']
    assert len(tr)==len(te)==240
    def arr(ds, key):
        return np.asarray([r[key] for r in ds])
    ty, tt = arr(tr,'correct'), arr(tr,'batch1')
    y, t, full = arr(te,'correct'), arr(te,'batch1'), arr(te,'full')
    candidates = []
    for k in range(1,9):
        hits, cost = arr(tr,f'hits{k}'), arr(tr,f'cost{k}')
        # Jeffreys smoothing for the mean given the number of correct prefix votes
        pred = (np.bincount(hits,weights=ty,minlength=k+1)+.5)/(np.bincount(hits,minlength=k+1)+1)
        m = moments(tt,ty,cost,pred[hits],1.)
        q = q_opt(m['s'],m['r'])
        gain = moments(tt,ty,cost,pred[hits],q)['saved']
        candidates.append(dict(k=k, gain=gain, q=q, pred=pred.tolist()))
    chosen = max(candidates, key=lambda r:r['gain'])
    k, q = chosen['k'], chosen['q']
    b = np.array(chosen['pred'])[arr(te, f'hits{k}')]
    a = arr(te,f'cost{k}')
    m = moments(t,y,a,b,q)
    # Within-question comparison vs uniform complete samples per question.
    prompt = arr(te,'question')
    assert np.all(prompt==np.repeat(np.arange(1,31),8))
    within = y.reshape(30,8).var(axis=1, ddof=1).mean()
    extra = (1/q-1)*(y-b)**2
    strat = 1-m['per_attempt']*(1+extra.mean()/within)
    # Question-level resampling, fitted design kept fixed.
    w = np.random.default_rng(SEED).multinomial(30,[1/30]*30,size=BOOT)
    def avg(x):
        return w @ x.reshape(30,8).mean(axis=1) / 30
    mu = avg(y)
    gain = 1-avg(a+q*(t-a))/avg(t)*(1+avg(extra)/(mu*(1-mu)))
    rho = 1-m['saved']
    base = 20_000_000
    h = int(t.max())  # exact for the finite empirical population only
    assert base>3*h
    certified = int(np.ceil(rho*(base+2*h)+3*h))
    # Include a full, separate pilot as a conservative additional cost.
    report = dict(calibration_n=len(tr), test_n=len(te), cal_cost=int(tt.sum()),
                  test_full_cost=int(full.sum()), test_lock_cost=int(t.sum()),
                  pilot_break_even=tt.sum()/m['saved'] if m['saved']>0 else None,
                  full_vs_corrected_saving=1-rho*t.mean()/full.mean(), stratified_saving=strat,
                  test_gain_percentiles=np.quantile(gain,[.025,.975]).tolist(),
                  test_true_mean=y.mean(), chosen=chosen, moments=m, h=h,
                  finite_budget_saving=1-certified/base, candidates=candidates)
    (OUT/'vote_estimator.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    paths = []
    for label,price,aa,bb,qq in [('locked',base,t,y,1.),
            ('corrected',round(base*rho),a,b,q),('corrected_bound',certified,a,b,q)]:
        paths.append(dict(method=label, **simulate(t,y,aa,bb,qq,price,SEED+len(paths))))
    table('hard_budget.csv',paths)
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'},indent=2))
    print('Hard budget',paths)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    verify_lock()
    single()
    vote_metric(replay_votes())
