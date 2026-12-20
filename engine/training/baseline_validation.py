"""Public-only calibration of named author baselines and inference helper API.

This module does not modify the authors' networks or the shared encoder. The
TIME-DMF/TTDI public base and output regularization are selected publicly while
their original functional-MSE loss families are retained. PCKV keeps its author
aggregation; OSCAR keeps BerRR/SpaIE/LapCRH with disclosed neutral padding.

Inference API:
  calibration_context(mu, R, errors) -> dict(prior, mean, radius, old_radius)
  predict_author(name, counts, mu, rad, centers, eps, views, errors, choice,
                 seed=..., times=...) -> (field, diagnostics)
  pckv_variants(records, mu, d, R, world, errors, seed=..., gamma=...)
                 -> (named_fields, diagnostics)
  predict_oscar_context(records, mu, d, R, world, errors, choice,
                        configuration, K=..., seed=...) -> (field, diagnostics)
  load_selection(scene, family, report_view='uniform') -> complete frozen policy

CLI execution is explicit; importing this file never launches validation.
  --scene metro --family neural --chunk 0 --chunks 6 --report-view uniform
  --scene metro --family pckv --chunk 0 --chunks 6
  --scene metro --family oscar --chunk 0 --chunks 6
  --scene metro --family neural --collect --report-view uniform

The caller/root orchestrates heavy tasks. Parameter choice never keys on true
rho, actual bad identities or actual attack alpha. A fixed public task cap may
be supplied to a separate estimator, but is not a tuning oracle here.
"""
from round_common import *
from validate_models import public_assets, WORLDS
from split_lock import public_starts
from data_and_prior import scene_data, episode
from protocol import draw_records, encode, oscar_input
from mechanism import ATOMS, GRID, CUTS
from paper_baselines import train_neural, oscar
from fine_channel import pckv_estimate
from grid_baselines_v4 import oscar_context
import argparse
import copy
from collections import defaultdict

PUBLIC_SEEDS = [211, 307]
NEURAL_REGS = [0., .002, .02, .2]
SHRINKAGES = [0., .1, .25, .5, .75, 1.]
RADIUS_MULTIPLIERS = [.75, 1., 1.5]
AUTHOR_NAMES = ['TIME-DMF', 'TTDI']


def _old_selection(scene):
    return json.loads((OLD/'results'/('tuning_v4_'+scene)/'chosen.json').read_text())


def _eps_key(eps):
    return str(float(eps))


def _gamma_key(eps, N):
    return f'{float(eps):g}:{int(N)}'


def _radius_array(R, C, T):
    rr = np.asarray(R, dtype=float)
    if rr.ndim == 1:
        rr = np.broadcast_to(rr[:, None], (C, T)).copy()
    else:
        rr = rr[:, :T].copy()
    if rr.shape != (C, T) or not np.all(np.isfinite(rr)) or np.any(rr <= 0):
        raise ValueError('Public encoding radius must be finite, positive and C x T.')
    return rr


def calibration_context(mu, R, errors):
    """Public error mean and 90%-quantile radius, including causal prefixes.

    errors is public truth minus public forecast: E x C x T_full x Q. Its first
    half-public-fold episodes are disjoint from parameter-selection targets.
    The result is a public quantization context, not a coverage guarantee.
    """
    mu = np.asarray(mu, dtype=float)
    C, T, Q = mu.shape
    ee = np.asarray(errors, dtype=float)
    if ee.ndim != 4 or ee.shape[0] < 2 or ee.shape[1] != C or ee.shape[2] < T or ee.shape[3] != Q:
        raise ValueError('Public calibration errors must be E x C x T_full x Q, E>=2.')
    ee = ee[:, :, :T]
    if not np.all(np.isfinite(ee)) or not np.all(np.isfinite(mu)):
        raise ValueError('Nonfinite public calibration asset.')
    mean = ee.mean(axis=0)
    residual = ee - mean[None]
    radius = np.maximum(.15, np.quantile(np.abs(residual), .90, axis=(0, 3)))
    return dict(prior=mu+mean, mean=mean, radius=radius,
                old_radius=_radius_array(R, C, T),
                calibration='public first-half-fold error mean; centered error 90% quantile',
                coverage_claim=False)


def _clip(field, d):
    return np.clip(field, np.asarray(d['lo'])[:, None, None], np.asarray(d['hi'])[:, None, None])


def neural_candidates(scene, eps, name):
    """Include the old selected configuration; publicly compare base/reg only.

    New innovation-base candidates keep the old selected lr/dropout/weight-decay
    family, use1500epochs and the original MSE/trust loss. The old level mode,
    if selected, is retained as a distinct candidate. Exact duplicates are not
    re-trained merely under another label.
    """
    if name not in AUTHOR_NAMES:
        raise ValueError(name)
    original = copy.deepcopy(_old_selection(scene)[_eps_key(eps)][name])
    original['epochs'] = 1500
    candidates = [dict(id='old_tuned', public_base='raw', config=original)]
    seen = {('raw', json.dumps(original, sort_keys=True))}
    for context in ['raw', 'calibrated']:
        for reg in NEURAL_REGS:
            cfg = copy.deepcopy(original)
            cfg.update(base_mode='innovation', output_reg=float(reg), epochs=1500)
            signature = (context, json.dumps(cfg, sort_keys=True))
            if signature in seen:
                continue
            candidates.append(dict(id=f'{context}_reg{reg:g}', public_base=context, config=cfg))
            seen.add(signature)
    return candidates


def predict_author(name, counts, mu, rad, centers, eps, views, errors, choice,
                   seed=101, times=None):
    """Named author network using selected public base; actual centers unchanged.

    The supplied packet/actual encoding radius/centers are never changed here.
    `choice` is a frozen entry from neural_candidates or the collected policy.
    `mu` is the original public forecast and `errors` only public calibration.
    Physical output clipping is the caller's common evaluation convention.
    """
    if name not in AUTHOR_NAMES:
        raise ValueError(name)
    base = np.asarray(mu, dtype=float)
    if choice['public_base'] == 'calibrated':
        ee = np.asarray(errors)
        if ee.shape[1] != base.shape[0] or ee.shape[2] < base.shape[1] or ee.shape[3] != base.shape[2]:
            raise ValueError('Public error array does not match author inference field.')
        base = base + ee[:, :, :base.shape[1]].mean(axis=0)
    elif choice['public_base'] != 'raw':
        raise ValueError(choice['public_base'])
    pred, diag = train_neural(name, counts, base, rad, centers, eps, views,
                             seed=seed, times=times, **copy.deepcopy(choice['config']))
    diag.update(author_name=name, public_choice=copy.deepcopy(choice),
                encoder_context='provided actual centers/R; not changed by calibrated estimator base',
                adapter='pinned author network and functional MSE family; public base/output-reg selected')
    return pred, diag


def encode_pckv_all(records, field_center, d, radius, world, seed=101, centered=True):
    """Author single-event seven-cell GRR/16symbols, every invited worker.

    Simulation attack identities are used only to generate adversarial reports;
    neither identities nor raw events are inputs to the aggregation below.
    A single method execution sends one record, not all comparator variants.
    """
    C, T, N = records['A'].shape
    center = np.asarray(field_center, dtype=float)
    if center.shape != (C, T, len(GRID)):
        raise ValueError('Public PCKV center shape must match C x T x query grid.')
    rr = _radius_array(radius, C, T)
    eps = float(world['eps'])
    if eps <= 0:
        raise ValueError('Mean aggregation needs epsilon>0.')
    out = np.zeros((C, T, 1, 16), dtype=int)
    rng = np.random.default_rng(seed+809)
    lam = (np.exp(eps)-1)/(np.exp(eps)+15)
    midpoint = (np.asarray(d['lo'])+np.asarray(d['hi']))/2
    bound = (np.asarray(d['hi'])-np.asarray(d['lo']))/2
    for c in range(C):
        for t in range(T):
            u = records['u'][c, t]
            active = records['A'][c, t]
            key = np.where(active, np.minimum(6, np.searchsorted(ATOMS, u, side='right')-1), 7)
            value_center = np.interp(u, GRID, center[c, t]) if centered else midpoint[c]
            value_radius = rr[c, t] if centered else bound[c]
            value = np.clip((records['y'][c, t]-value_center)/value_radius, -1, 1)
            value = np.where(active, value, 0.)
            latent = 2*key + np.where(rng.random(N)<(1+value)/2, 0, 1)
            report = np.where(rng.random(N)<lam, latent, rng.integers(0, 16, N))
            if np.any(records['bad'][c]):
                symbol = int(world.get('pckv_attack_symbol', 12))
                if not 0 <= symbol < 16:
                    raise ValueError('Malicious PCKV category must be in the legal domain.')
                report[records['bad'][c]] = symbol
            out[c, t, 0] = np.bincount(report, minlength=16)
    return out


def decode_pckv_author(counts, field_center, radius, epsilon):
    """Keep author corrected frequency/value aggregation and actual center."""
    center = np.asarray(field_center, dtype=float)
    C, T, Q = center.shape
    rr = _radius_array(radius, C, T)
    if counts.shape != (C, T, 1, 16):
        raise ValueError('PCKV author packet must be C x T x1x16.')
    means = pckv_estimate(counts, epsilon)
    node = np.minimum(6, np.searchsorted(ATOMS, GRID, side='right')-1)
    # The center is the one that actually generated this packet. No second bias.
    return center + rr[:, :, None]*means[:, :, 0, :7][:, :, node]


def pckv_variants(records, mu, d, R, world, errors, seed=101, gamma=1.):
    """Raw, old-center, calibrated-center and calibrated convex-context fields.

    `gamma` is public(scene,epsilon,N)-selected. This helper does not select by
    rho, alpha or test values. All author aggregation variants use the full N.
    """
    gamma = float(gamma)
    if not 0. <= gamma <= 1.:
        raise ValueError('Public convex shrinkage must lie in [0,1].')
    ctx = calibration_context(mu, R, errors)
    raw_counts = encode_pckv_all(records, mu, d, ctx['old_radius'], world, seed, centered=False)
    old_counts = encode_pckv_all(records, mu, d, ctx['old_radius'], world, seed, centered=True)
    cal_counts = encode_pckv_all(records, ctx['prior'], d, ctx['radius'], world, seed, centered=True)
    C, T, Q = np.asarray(mu).shape
    midpoint = (np.asarray(d['lo'])+np.asarray(d['hi']))/2
    bound = (np.asarray(d['hi'])-np.asarray(d['lo']))/2
    raw_center = np.broadcast_to(midpoint[:, None, None], (C, T, Q))
    raw_radius = np.broadcast_to(bound[:, None], (C, T))
    raw = decode_pckv_author(raw_counts, raw_center, raw_radius, world['eps'])
    old = decode_pckv_author(old_counts, mu, ctx['old_radius'], world['eps'])
    calibrated = decode_pckv_author(cal_counts, ctx['prior'], ctx['radius'], world['eps'])
    # Use the common physically clipped author estimate before public convex
    # fusion. Validation and formal inference use this identical order.
    adapted = gamma*_clip(calibrated, d) + (1-gamma)*ctx['prior']
    pred = {'PCKV-GRR (7 cells)': _clip(raw, d),
            'PCKV-GRR+public-prior (7 cells)': _clip(old, d),
            'PCKV-GRR+calibrated-center (7 cells)': _clip(calibrated, d),
            'PCKV-GRR+calibrated-context (7 cells)': _clip(adapted, d)}
    return pred, dict(author_name='PCKV-GRR', gamma=gamma, calibration=ctx['calibration'],
                      calibrated_center=ctx['prior'], calibrated_radius=ctx['radius'],
                      old_center=np.asarray(mu), old_radius=ctx['old_radius'],
                      packets={'raw': raw_counts, 'old_center': old_counts, 'calibrated_center': cal_counts},
                      full_N=int(records['A'].shape[-1]), symbols=16, logical_bits=4,
                      scope='each comparator is an exclusive simulated execution; not joint-release privacy',
                      adapter='author aggregation with actual center; calibrated-center reencoding then convex public-prior fusion')


def oscar_candidates(K=4):
    if K not in [4, 8]:
        raise ValueError(K)
    return [dict(id=f'{center}_radius{mult:g}', center=center, radius_multiplier=float(mult), cells=K)
            for center in ['raw', 'calibrated'] for mult in RADIUS_MULTIPLIERS]


def predict_oscar_context(records, mu, d, R, world, errors, choice, configuration,
                          K=4, seed=101):
    """Full OSCAR neutral-padding adapter with a public encoding context.

    This is a new end-to-end acquisition adapter, not the frozen our packet.
    Complete-event value l1 sensitivity1; mask epsilon/2 + values epsilon/2.
    The underlying function preserves BerRR/SpaIE/LapCRH and records its
    numerical interpretation. Radius multiplier is publicly frozen.
    """
    if K != int(choice.get('cells', K)):
        raise ValueError('OSCAR selected cell count and requested cell count disagree.')
    ctx = calibration_context(mu, R, errors)
    if choice['center'] == 'raw':
        center, radius = np.asarray(mu), ctx['old_radius']
    elif choice['center'] == 'calibrated':
        center, radius = ctx['prior'], ctx['radius']
    else:
        raise ValueError(choice['center'])
    multiplier = float(choice['radius_multiplier'])
    if multiplier <= 0:
        raise ValueError('Public radius multiplier must be positive.')
    radius = radius*multiplier
    cfg = copy.deepcopy(configuration)
    cfg.pop('value_sensitivity', None)
    pred, details = oscar_context(records, d, center, radius, world, cfg, K=K, seed=seed)
    return _clip(pred, d), dict(author_name='OSCAR', public_choice=copy.deepcopy(choice),
                               encoder_center=center, encoder_radius=radius,
                               per_site=details, neutral_padding=True,
                               value_event_l1_sensitivity=1., value_noise_scale=2/float(world['eps']),
                               mask_bit_epsilon=float(world['eps'])/4,
                               adapter='public bin-representative center/R; full OSCAR stages; reencoding is explicit')


def predict_oscar_native(records, d, world, configuration, seed=101):
    """Original physical-range/zero-filled OSCAR track; no public center change."""
    vv, presence = oscar_input(records, d)
    fields, details = [], []
    node = np.minimum(3, np.searchsorted(CUTS[0], GRID, side='right')-1)
    for c in range(records['A'].shape[0]):
        value, diag = oscar(vv[c], presence[c], world['eps'], seed=seed,
                            attack=records['bad'][c], **copy.deepcopy(configuration))
        fields.append(np.asarray(d['lo'])[c]+(np.asarray(d['hi'])[c]-np.asarray(d['lo'])[c])*value[:, node])
        details.append(diag)
    return _clip(np.asarray(fields), d), dict(author_name='OSCAR', per_site=details,
                                             adapter='native physical range/zero padding; sensitivity2')


def _jobs(family, starts):
    jobs = []
    for seed in PUBLIC_SEEDS:
        for block in range(len(starts)):
            if family in ['neural', 'all']:
                for w in [0, 3]:
                    for name in AUTHOR_NAMES:
                        jobs.append(('neural', seed, block, w, name, 0))
            if family in ['pckv', 'all']:
                for w in range(len(WORLDS)):
                    jobs.append(('pckv', seed, block, w, 'PCKV-GRR', 7))
            if family in ['oscar', 'all']:
                for w in range(len(WORLDS)):
                    for K in [4, 8]:
                        jobs.append(('oscar', seed, block, w, 'OSCAR', K))
    return jobs


def _tag(scene, family, report_view, chunk):
    return f'baseline_validation_{scene}_{family}_{report_view}_{chunk}'


def _row(scene, seed, block, start, family, w, method, config, pred, truth, seconds, report_view):
    cfg = WORLDS[w]
    error = pred-truth
    return dict(scene=scene, seed=seed, block=block, start=int(start), family=family,
                world=w, eps=cfg['eps'], N=cfg['N'], method=method, config=str(config),
                rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
                seconds=float(seconds), targets=int(error.size), packet_view=report_view)


def run_validation(scene, family='all', chunk=0, chunks=1, report_view='uniform'):
    """Run an explicitly requested shard. No new test targets are accessed."""
    if not 0 <= chunk < chunks:
        raise ValueError('Need 0 <= chunk < chunks.')
    if report_view not in ['uniform', 'views']:
        raise ValueError(report_view)
    d = scene_data(scene)
    starts = public_starts(d, 8)
    if len(starts) != 8:
        raise ValueError('Eight public nonoverlapping selection blocks are required.')
    jobs = _jobs(family, starts)[chunk::chunks]
    old_configs = _old_selection(scene)
    config = dict(scene=scene, family=family, report_view=report_view, chunk=chunk, chunks=chunks,
                  starts=starts, seeds=PUBLIC_SEEDS, worlds=WORLDS, jobs=jobs,
                  neural_reg_candidates=NEURAL_REGS, pckv_gamma_candidates=SHRINKAGES,
                  oscar_radius_multipliers=RADIUS_MULTIPLIERS,
                  source='first-half public calibration + fresh second-half public validation; no new test truth',
                  author_networks='pinned TIME-DMF/TTDI, original functional-MSE loss families',
                  selection_permissions='neural(scene,epsilon,name); PCKV(scene,epsilon,N); OSCAR(scene,epsilon,K); no true rho/actualalpha',
                  old_selected_configs=old_configs, dataset_sha256=d['hash'],
                  fold_points=[d['te'], d['ve']],
                  predictor_hashes={str(s):digest(OLD/'results'/('confirmatory_v4_'+scene)/f'prior_{s}.pt')
                                    for s in PUBLIC_SEEDS})
    out, hashes = begin_run(_tag(scene, family, report_view, chunk), config)
    began = time.time()
    rows, assets = [], {}
    for fam, seed, b, w, name, K in jobs:
        if seed not in assets:
            assets[seed] = public_assets(scene, seed, d)
            _, R, _, errors = assets[seed]
            ctx = calibration_context(np.zeros_like(errors[0]), R, errors)
            np.savez_compressed(out/f'public_calibration_{seed}.npz', errors=errors,
                                mean=ctx['mean'], Rcal=ctx['radius'], old_R=ctx['old_radius'])
        net, R, pvar, errors = assets[seed]
        truth, mu = episode(d, net, int(starts[b]))
        world = WORLDS[w]
        rec = draw_records(truth, mu, d, world, seed+b*23+w*101)
        simulation_seed = seed+b*41+w*301
        label = f'{fam}_{scene}_{seed}_{b}_{w}_{name}_K{K}'
        predictions = {'truth': truth, 'mu': mu, 'public_bias': errors.mean(axis=0)}
        diags = {}
        if fam == 'neural':
            cs, rad, centers, ng, views, _ = encode(rec, mu, d, R, world, simulation_seed,
                                                   multi=report_view == 'views')
            from experiment_io import query_times
            times = query_times(d, int(starts[b]))
            np.savez_compressed(out/f'packet_{label}.npz', counts=cs, rad=rad, centers=centers,
                                ng=ng, views=views, mu=mu, truth=truth, query_times=times)
            for candidate in neural_candidates(scene, world['eps'], name):
                start_time = time.time()
                pred, diag = predict_author(name, cs, mu, rad, centers, world['eps'], views,
                                            errors, candidate, seed=seed, times=times)
                pred = _clip(pred, d)
                rows.append(_row(scene, seed, b, starts[b], fam, w, name, candidate['id'],
                                 pred, truth, time.time()-start_time, report_view))
                predictions[candidate['id']] = pred
                diags[candidate['id']] = diag
                write_rows(out/'metrics.csv', rows)
                print('BASELINE-PUBLIC', label, candidate['id'], rows[-1]['rmse'], flush=True)
        elif fam == 'pckv':
            start_time = time.time()
            variants, diag = pckv_variants(rec, mu, d, R, world, errors, simulation_seed, gamma=1.)
            elapsed = time.time()-start_time
            prior = diag['calibrated_center']
            calibrated = variants['PCKV-GRR+calibrated-center (7 cells)']
            # The calibrated result has already received the common physical
            # clipping convention. Mixtures of it and the public prior are again
            # clipped; inference uses precisely this same convention below.
            for method, pred in variants.items():
                if 'calibrated-context' in method:
                    continue
                rows.append(_row(scene, seed, b, starts[b], fam, w, method, 'retained', pred,
                                 truth, elapsed, report_view))
                predictions[method] = pred
            for gamma in SHRINKAGES:
                pred = _clip(gamma*calibrated+(1-gamma)*prior, d)
                key = f'gamma{gamma:g}'
                rows.append(_row(scene, seed, b, starts[b], fam, w,
                                 'PCKV-GRR+calibrated-context (7 cells)', key, pred, truth, elapsed, report_view))
                predictions[key] = pred
            diags = diag
            for kind, counts in diag['packets'].items():
                predictions['counts_'+kind] = counts
            write_rows(out/'metrics.csv', rows)
            print('BASELINE-PUBLIC', label, 'PCKV family complete', flush=True)
        else:
            configuration = old_configs[_eps_key(world['eps'])]['OSCAR']
            for candidate in oscar_candidates(K):
                start_time = time.time()
                pred, diag = predict_oscar_context(rec, mu, d, R, world, errors, candidate,
                                                   configuration, K=K, seed=seed)
                rows.append(_row(scene, seed, b, starts[b], fam, w,
                                 f'OSCAR+public-context ({K} cells)', candidate['id'],
                                 pred, truth, time.time()-start_time, report_view))
                predictions[candidate['id']] = pred
                diags[candidate['id']] = diag
                write_rows(out/'metrics.csv', rows)
                print('BASELINE-PUBLIC', label, candidate['id'], rows[-1]['rmse'], flush=True)
        np.savez_compressed(out/f'predictions_{label}.npz', **predictions)
        save_json(out/f'diagnostic_{label}.json', diags)
    end_run(out, hashes, rows, began)
    return out


def collect_selection(scene, family, report_view='uniform'):
    """Validate completed shards then lock best public parameters, no test data."""
    paths = sorted((ROOT/'results').glob(f'baseline_validation_{scene}_{family}_{report_view}_*'))
    if not paths:
        raise FileNotFoundError('No validation shards found.')
    locks, rows, seen = [], [], set()
    chunks = None
    for p in paths:
        if not (p/'run.json').exists():
            raise RuntimeError(f'Incomplete shard: {p.name}')
        run = json.loads((p/'run.json').read_text())
        if not run['source_unchanged']:
            raise RuntimeError(f'Source changed in shard: {p.name}')
        lock = json.loads((p/'lock.json').read_text())
        if chunks is None:
            chunks = lock['chunks']
        if lock['chunks'] != chunks or lock['chunk'] in seen:
            raise RuntimeError('Mismatched or duplicate chunk identity.')
        seen.add(lock['chunk'])
        locks.append(lock)
        with (p/'metrics.csv').open(newline='', encoding='utf-8') as f:
            part = list(csv.DictReader(f))
        if len(part) != run['rows']:
            raise RuntimeError('CSV row count disagrees with completed run.')
        rows.extend(part)
    if seen != set(range(chunks)):
        raise RuntimeError('Not all intended chunks completed.')
    first = locks[0]
    for lock in locks[1:]:
        for key in ['starts', 'seeds', 'worlds', 'neural_reg_candidates', 'pckv_gamma_candidates',
                    'oscar_radius_multipliers', 'old_selected_configs', 'dataset_sha256',
                    'fold_points', 'predictor_hashes']:
            if lock[key] != first[key]:
                raise RuntimeError(f'Shard parameter contracts disagree: {key}')
        for rel, code_hash in first['source_hashes_at_start'].items():
            # Compare all sources present when the first shard began. Newly
            # created independent root scripts do not retroactively change the
            # executed implementation; edits to existing sources do.
            if lock['source_hashes_at_start'].get(rel) != code_hash:
                raise RuntimeError(f'Shard source versions disagree: {rel}')
    duplicates = set()
    for r in rows:
        if not np.isfinite(float(r['rmse'])) or not np.isfinite(float(r['mae'])):
            raise RuntimeError('Nonfinite baseline validation metric.')
        key = tuple(r[k] for k in ['family', 'seed', 'block', 'world', 'method', 'config'])
        if key in duplicates:
            raise RuntimeError('Duplicate validation metric: '+repr(key))
        duplicates.add(key)
    expected = 0
    for fam, seed, b, w, name, K in _jobs(family, first['starts']):
        expected += (len(neural_candidates(scene, WORLDS[w]['eps'], name)) if fam == 'neural'
                     else 3+len(SHRINKAGES) if fam == 'pckv' else len(oscar_candidates(K)))
    if len(rows) != expected:
        raise RuntimeError(f'Incomplete experiment: expected{expected}, obtained{len(rows)}.')
    scores = defaultdict(lambda: defaultdict(list))
    for r in rows:
        fam, eps, method = r['family'], _eps_key(r['eps']), r['method']
        if fam == 'neural':
            group = (fam, eps, method)
        elif fam == 'pckv':
            if 'calibrated-context' not in method:
                continue
            group = (fam, _gamma_key(float(eps), int(r['N'])))
        else:
            K = 8 if '(8 cells)' in method else 4
            group = (fam, eps, str(K))
        scores[group][r['config']].append(float(r['rmse']))
    result = dict(scene=scene, family=family, report_view=report_view, public_only=True,
                  validation_starts=first['starts'], public_seeds=PUBLIC_SEEDS,
                  selection_unit='mean per-run within scene; PCKV pools all rho/alpha axes at equal publicepsilon/N',
                  no_true_rho_or_actual_alpha_key=True, neural={}, pckv={}, oscar={}, scores={})
    for group, values in scores.items():
        means = {key: float(np.mean(value)) for key, value in values.items()}
        best = min(means, key=means.get)
        result['scores'][':'.join(group)] = dict(mean_rmse=means, count={k:len(v) for k,v in values.items()}, best=best)
        if group[0] == 'neural':
            _, eps, name = group
            entry = next(v for v in neural_candidates(scene, float(eps), name) if v['id'] == best)
            result['neural'].setdefault(eps, {})[name] = entry
        elif group[0] == 'pckv':
            result['pckv'][group[1]] = dict(gamma=float(best[len('gamma'):]), center='calibrated',
                                           radius='public centered-error90%quantile', selection_keys='scene,epsilon,N')
        else:
            _, eps, K = group
            entry = next(v for v in oscar_candidates(int(K)) if v['id'] == best)
            entry['configuration'] = copy.deepcopy(first['old_selected_configs'][eps]['OSCAR'])
            result['oscar'].setdefault(eps, {})[K] = entry
    out = ROOT/'results'/f'baseline_selection_{scene}_{family}_{report_view}'
    out.mkdir(parents=True, exist_ok=True)
    save_json(out/'chosen.json', result)
    save_json(out/'lock.json', dict(source_shards=[p.name for p in paths], public_contract=first,
                                   row_count=len(rows), source_digest=digest(Path(__file__))))
    write_rows(out/'metrics.csv', rows)
    return result


def load_selection(scene, family, report_view='uniform'):
    return json.loads((ROOT/'results'/f'baseline_selection_{scene}_{family}_{report_view}'/'chosen.json').read_text())


def resolve_pckv_gamma(selection, eps, N):
    """Exact publicepsilon/N lookup; no oracle fallback or test-time retuning."""
    return float(selection['pckv'][_gamma_key(eps, N)]['gamma'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, choices=['beijing', 'metro', 'occupancy'])
    parser.add_argument('--family', choices=['neural', 'pckv', 'oscar', 'all'], default='all')
    parser.add_argument('--chunk', type=int, default=0)
    parser.add_argument('--chunks', type=int, default=1)
    parser.add_argument('--report-view', choices=['uniform', 'views'], default='uniform')
    parser.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if args.collect:
        result = collect_selection(args.scene, args.family, args.report_view)
        print(json.dumps(result, default=serial), flush=True)
    else:
        out = run_validation(args.scene, args.family, args.chunk, args.chunks, args.report_view)
        print('VALIDATION-COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
