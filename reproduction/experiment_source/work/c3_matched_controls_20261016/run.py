"""Complete reviewer C3 on the exact frozen 1,800 primary executions.

Reuse the final published predictions and report counts. Fit one no-report
public-bias rule on preceding public data, then evaluate all six conditions.
All writes are isolated from manuscript and historical experiment artifacts.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, sys, time

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(ROOT / 'work/solver_completion_20261015'))
import runtime as rt
np, pd = rt.np, rt.pd
rt.torch.set_num_threads(1)
OUT = ROOT / 'outputs/c3_matched_controls_20261016'
PAPER = ROOT / 'outputs/current_manuscript'
SCENES = ['metro', 'beijing', 'occupancy']
CONDS = ['Base', 'N512', 'N4096', 'epsilon1', 'rho0.2', 'alpha0.05']
METHODS = ['our', 'GLS', 'Scalar-D10', 'Public forecast', 'Public bias', 'Persistence']
METRICS = ['rmse', 'mae', 'mse', 'shape_rmse', 'increment_rmse', 'p95', 'maximum', 'physical_rmse']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=rt.p.json_default), encoding='utf8')
    os.replace(tmp, path)


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def bias_grid():
    # One null candidate, followed by 12 public-only bias/shrinkage choices.
    return [dict(id='none', kind='none', strength=0.)] + [
        dict(id=f'{kind}_{strength:g}', kind=kind, strength=strength)
        for kind in ['site', 'horizon', 'field'] for strength in [.25, .5, .75, 1.]
    ]


def public_bias(pk, rule):
    """No target reference, private counts, or participation information accepted."""
    mu, errors = pk['mu'], pk['errors']
    kind, strength = rule['kind'], rule['strength']
    if kind == 'none':
        bias = 0.
    elif kind == 'site':
        bias = errors.mean(axis=(0, 2, 3))[:, None, None]
    elif kind == 'horizon':
        bias = errors.mean(axis=(0, 3))[:, :, None]
    elif kind == 'field':
        bias = errors.mean(axis=0)
    else:
        raise ValueError(kind)
    return np.clip(mu + strength * bias, pk['lo'][:, None, None], pk['hi'][:, None, None])


def register():
    dst = OUT / 'contract.json'
    assert not dst.exists(), 'Contract already registered.'
    manifest = pd.read_csv(PAPER / 'reproduction/primary_case_manifest.csv')
    assert len(manifest) == 1800
    assert len(manifest.groupby(['scene', 'condition'])) == 18
    assert (manifest.groupby(['scene', 'condition']).size() == 100).all()
    protected = {}
    for base in [PAPER, ROOT / 'outputs/current_manuscript']:
        for path in base.rglob('*'):
            if path.is_file() and path.suffix in {'.tex', '.pdf', '.bib', '.cls'}:
                protected[str(path.relative_to(ROOT))] = sha(path)
    protected['outputs/mainline_decision_20261016/TABLE_II_updated.csv'] = sha(ROOT / 'outputs/mainline_decision_20261016/TABLE_II_updated.csv')
    public_cases = pd.read_csv(PAPER / 'reproduction/public_case_manifest.csv')
    assert len(public_cases) == 96
    for sc in SCENES:
        assert public_cases[public_cases.scene == sc].start.max() + 8 <= manifest[manifest.scene == sc].start.min()
    save(dst, dict(
        frozen_utc=stamp(), task='C3 exact-primary matched strong controls',
        source_version='003_narrative_20261016; no automatic context replacement',
        executions=1800, scenes=SCENES, conditions=CONDS,
        methods=METHODS, supplementary=['Public bias horizon=1', 'Public bias field=1'],
        exact_protocol=read(PAPER / 'reproduction/primary_split.json'),
        our='Reuse our-completed from solver_completion original/target: exactly the retained manuscript rule on the original packets.',
        strong_controls='Reuse fully solved GLS and Scalar-D10 from the same original/target files; independent frozen public policies; no private re-encoding.',
        calibration='Same preceding eight public policy blocks and two predictor/report repetitions per scene/budget as the retained methods. The early public forecast-error tensor is shared with our/GLS/Scalar. No target truth is used to fit/select public controls.',
        public_forecast='Physical-bound projection of the frozen neural forecast; identical eight-window horizon; no target reports.',
        persistence='Last scalar at the end of the last public window, repeated over all eight future windows and eight queries; common physical projection; no within-target update.',
        public_bias='A fixed public forecast-error mean (site, horizon, or full-field) times strength, with 13 predeclared candidates. Select by mean public episode NRMSE on preceding policy blocks, tie by candidate ID. Same rule for budgets 1 and 4 and every other condition. Raw forecast is explicitly available as strength zero.',
        public_bias_candidates=bias_grid(),
        supplementary_bias='Unshrunk horizon and full-field public corrections are reported irrespective of their target ranking; never promoted using target errors.',
        metrics=METRICS,
        statistical_unit='20 chronological nonoverlapping reference episodes per scene; average five report executions (three shared predictors) within each episode. Same block indices resampled jointly across six conditions and all methods. Scenes resampled separately, interpreted conditionally on the three existing sources.',
        inference=dict(bootstrap=20000, circular_moving_block_length=4, sensitivity_lengths=[1,2,8], seed=2026101603,
            pointwise='Two-sided percentile 95% paired circular moving-block bootstrap intervals.',
            simultaneous='Approximate bootstrap max-|standardized centered error| simultaneous bands across all 18 cells x 5 predeclared comparisons, for NRMSE; derived from the same joint draws.',
            aggregate='Equal-cell mean percentage reduction; also ratio of scene mean errors. Same reference blocks paired across all conditions.',
            practical_gain_pct=2., adverse_block_threshold_pct=5.,
            threshold_note='Diagnostic reporting thresholds, not a validated business tolerance or a stopping criterion. All outcomes reported.'),
        scope='Retrospective matched evaluation of previously exposed environments; not an untouched-environment confirmation. Existing 13 literature configurations are preserved and not rerun.',
        verification='Rerun each decoder on the first chronological block / first report for all 18 cells; check against cached arrays. Recompute all metrics from predictions. Verify exact current main-table our values and unchanged literature rows.',
        protected=protected, code_sha=sha(__file__),
        manifest_sha=sha(PAPER / 'reproduction/primary_case_manifest.csv'),
        endpoint_policy_sha=sha(PAPER / 'reproduction/endpoint_policies.json')))
    print('REGISTERED C3: 1,800 exact primary cases; 6 main methods; 20,000 block draws.', flush=True)


def calibrate():
    ct = read(OUT / 'contract.json')
    assert ct['code_sha'] == sha(__file__)
    assert not (OUT / 'runs.csv').exists()
    pub = pd.read_csv(PAPER / 'reproduction/public_case_manifest.csv')
    rows = []
    for row in pub[pub.epsilon == 4.].itertuples(index=False):
        raw = rt.packet(ROOT / row.packet)
        other = pub[(pub.scene == row.scene) & (pub.predictor_seed == row.predictor_seed) & (pub.block == row.block) & (pub.epsilon == 1.)].iloc[0]
        other_pk = rt.packet(ROOT / other.packet)
        assert all(np.array_equal(raw[k], other_pk[k]) for k in ['truth', 'mu', 'errors'])
        for cf in bias_grid():
            pred = public_bias(raw, cf)
            rows.append(dict(scene=row.scene, block=row.block, start=row.start, predictor=row.predictor_seed, candidate=cf['id'], **rt.metrics(pred, raw['truth'])))
    df = pd.DataFrame(rows)
    assert len(df) == 3 * 8 * 2 * 13
    df.to_csv(OUT / 'public_calibration_cases.csv', index=False)
    scores = df.groupby(['scene', 'candidate'], as_index=False)[['rmse', 'mae']].mean()
    scores.to_csv(OUT / 'public_calibration_scores.csv', index=False)
    rules = {}
    for sc in SCENES:
        name = scores[scores.scene == sc].sort_values(['rmse', 'candidate']).iloc[0].candidate
        rules[sc] = next(x for x in bias_grid() if x['id'] == name)
    save(OUT / 'public_bias_policy.json', dict(frozen_utc=stamp(), rules=rules,
        public_cases_unique=48, public_blocks_per_scene=8, no_target_access=True,
        forecasts_identical_across_public_budgets=True, scores_file='public_calibration_scores.csv'))
    print('PUBLIC BIAS FROZEN', json.dumps(rules), flush=True)


def evaluate():
    ct = read(OUT / 'contract.json')
    assert ct['code_sha'] == sha(__file__)
    manifest = pd.read_csv(PAPER / 'reproduction/primary_case_manifest.csv')
    rules = read(OUT / 'public_bias_policy.json')['rules']
    policies = read(PAPER / 'reproduction/endpoint_policies.json')
    frozen = read(rt.OUT / 'policies.json')['policies']['original']
    for sc in SCENES:
        for ep in ['1.0', '4.0']:
            for method in ['primary', 'GLS', 'Scalar-D10']:
                assert policies[sc][ep][method] == frozen[sc][ep][method]
    all_data = {sc: rt.p.scene_data(sc) for sc in SCENES}
    original_ct = read(rt.r.OUT / 'contract.json')
    rows, audit_rows, manifest_rows = [], [], []
    start_time = time.perf_counter()
    (OUT / 'predictions').mkdir(exist_ok=True)
    for i, row in enumerate(manifest.itertuples(index=False)):
        wi = CONDS.index(row.condition)
        tag = rt.r.label([row.scene, row.report_seed, row.block, wi])
        raw = rt.packet(ROOT / row.packet)
        src = rt.OUT / 'original/target' / (tag + '.npz')
        cached = rt.packet(src)
        record = read(src.with_suffix('.json'))
        assert record['case'] == [row.scene, row.report_seed, row.block, wi]
        assert record['eps'] == row.epsilon
        assert int(raw['start']) == row.start
        assert sha(ROOT / row.packet) == original_ct['assets'][tag]['packet_hash']
        assert np.array_equal(raw['truth'], cached['truth'])
        z = dict(raw, **rt.r.bounds(row.scene))
        rule = policies[row.scene][str(float(row.epsilon))]['primary']
        expected = rt.mix(cached['Base'], cached['our-completed-auxiliary'], rule['weight'], z)
        assert np.array_equal(expected, cached['our-completed'])
        mu = raw['mu']
        last = all_data[row.scene]['y'][int(row.start) - 1, :, -1]
        preds = {
            'our': cached['our-completed'], 'GLS': cached['GLS'], 'Scalar-D10': cached['Scalar-D10'],
            'Public forecast': rt.bounded(mu, z),
            'Public bias': public_bias(z, rules[row.scene]),
            'Persistence': rt.bounded(np.broadcast_to(last[:, None, None], mu.shape), z),
            'Public bias horizon=1': public_bias(z, dict(kind='horizon', strength=1.)),
            'Public bias field=1': public_bias(z, dict(kind='field', strength=1.)),
        }
        meta = dict(case=tag, scene=row.scene, condition=row.condition, epsilon=row.epsilon,
                    block=row.block, start=row.start, report_seed=row.report_seed, predictor_seed=row.predictor_seed)
        for method, pred in preds.items():
            assert pred.shape == raw['truth'].shape and np.isfinite(pred).all()
            assert np.all(pred >= z['lo'][:, None, None]) and np.all(pred <= z['hi'][:, None, None])
            met = rt.metrics(pred, raw['truth'], all_data[row.scene]['std'])
            rows.append(dict(meta, method=method, **met))
            if method in ['our', 'GLS', 'Scalar-D10']:
                old = record['metrics']['our-completed' if method == 'our' else method]
                assert all(abs(met[k] - old[k]) < 1e-11 for k in ['rmse', 'mae', 'mse', 'shape_rmse', 'increment_rmse'])
        np.savez_compressed(OUT / 'predictions' / (tag + '.npz'), truth=raw['truth'], **preds)
        manifest_rows.append(dict(meta, input=row.packet, input_sha=sha(ROOT / row.packet), cached_predictions=str(src.relative_to(ROOT)), cached_sha=sha(src)))
        if (i + 1) % 300 == 0:
            print('EVALUATED', i + 1, '/', len(manifest), 'seconds', round(time.perf_counter() - start_time, 1), flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 1800 * 8
    df.to_csv(OUT / 'runs.csv', index=False)
    pd.DataFrame(manifest_rows).to_csv(OUT / 'execution_manifest.csv', index=False)
    groups = ['scene', 'condition', 'epsilon', 'method']
    df.groupby(groups, as_index=False)[METRICS].mean().to_csv(OUT / 'cell_means.csv', index=False)
    df.groupby(groups + ['block', 'start'], as_index=False)[METRICS].mean().to_csv(OUT / 'block_metrics.csv', index=False)
    main = pd.read_csv(ROOT / 'outputs/mainline_decision_20261016/TABLE_II_updated.csv')
    current = df[df.method == 'our'].groupby(['scene', 'condition'], as_index=False)[['rmse', 'mae']].mean()
    baseline = main[main.label == 'our'].rename(columns={'dataset': 'scene'})
    joined = current.merge(baseline, on=['scene', 'condition'], suffixes=('_new', '_paper'), validate='one_to_one')
    assert len(joined) == 18
    deltas = {k: float(abs(joined[k + '_new'] - joined[k + '_paper']).max()) for k in ['rmse', 'mae']}
    assert max(deltas.values()) < 1e-12
    # Preserve all original 13 literature configurations and add matched controls in a separate table.
    main.to_csv(OUT / 'retained_literature_main_table.csv', index=False)
    protected_ok = all(sha(ROOT / name) == digest for name, digest in ct['protected'].items())
    assert protected_ok
    save(OUT / 'evaluation_audit.json', dict(completed_utc=stamp(), primary_cases=len(manifest),
         primary_method_evaluations=1800 * 6, sensitivity_method_evaluations=1800 * 2,
         newly_computed_prediction_rules=['Public forecast', 'Public bias', 'Persistence', 'Public bias horizon=1', 'Public bias field=1'],
         cached_predictions_reused=['our', 'GLS', 'Scalar-D10'],
         all_cached_metrics_recomputed=True, all_private_packet_fingerprints_match=True,
         main_table_our_max_abs_difference=deltas, protected_manuscript_and_literature_unchanged=protected_ok,
         seconds=time.perf_counter() - start_time))
    print('EVALUATION COMPLETE. Exact current manuscript row verified.', flush=True)


def verify_decoders():
    spec = importlib.util.spec_from_file_location('c3_verify_solver', ROOT / 'work/solver_completion_20261015/solver.py')
    sv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sv)
    policies = read(PAPER / 'reproduction/endpoint_policies.json')
    rows = []
    for sc in SCENES:
        for wi, cond in enumerate(CONDS):
            case = [sc, 101, 0, wi]
            inp, base, truth, refs, ep = rt.get_target('original', case)
            z = rt.clean_input(inp)
            pol = policies[sc][str(float(ep))]
            cache = rt.packet(rt.OUT / 'original/target' / (rt.r.label(case) + '.npz'))
            began = time.perf_counter()
            gls, dg = sv.solve_gls(sc, z, ep, pol['GLS']['config'])
            scalar, sd = rt.c.scalar(z, ep, pol['Scalar-D10']['config'], 'Scalar-D10')
            scalar = rt.bounded(scalar, z)
            auxiliary, ad = sv.fit(sc, z, ep, pol['primary']['partner'], pol['primary']['config'])
            our = rt.mix(base, auxiliary, pol['primary']['weight'], z)
            for method, prediction, key in [('our', our, 'our-completed'), ('GLS', gls, 'GLS'), ('Scalar-D10', scalar, 'Scalar-D10')]:
                dif = float(np.max(abs(prediction - cache[key])))
                passed = bool(np.allclose(prediction, cache[key], rtol=1e-7, atol=1e-8))
                rows.append(dict(scene=sc, condition=cond, method=method, max_abs_diff=dif, passed=passed))
            print('DECODER CHECK', sc, cond, 'seconds', round(time.perf_counter() - began, 2), 'maxdiff', max(x['max_abs_diff'] for x in rows[-3:]), flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'decoder_reexecution_check.csv', index=False)
    save(OUT / 'decoder_reexecution_check.json', dict(cases=18, method_outputs=54,
        passed=all(x['passed'] for x in rows), maximum_difference=max(x['max_abs_diff'] for x in rows)))
    assert all(x['passed'] for x in rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['register', 'calibrate', 'evaluate', 'verify'])
    mode = parser.parse_args().mode
    {'register': register, 'calibrate': calibrate, 'evaluate': evaluate, 'verify': verify_decoders}[mode]()
