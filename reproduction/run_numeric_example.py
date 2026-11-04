"""Run one fixed traffic inference example, from public history to final field.

No fitting policy is selected here. This is a numerical reproduction example,
not a fresh generalization experiment or a new result used by the manuscript.
"""
from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--project-root', type=Path, default=None)
ap.add_argument('--input-archive', type=Path, default=None,
                help='Local numeric-example input ZIP (data/checkpoints are supplied separately)')
ap.add_argument('--extract-dir', type=Path, default=None, help='Optional short writable directory for bundled inputs')
ap.add_argument('--output', type=Path, default=HERE/'numeric_example_run')
ap.add_argument('--check', type=Path, default=None, help='Expected arrays.npz from a separate run')
args = ap.parse_args()
if args.project_root is None:
    archive_path = args.input_archive or HERE/'numeric_example_project.zip'
    if not archive_path.is_file():
        ap.error('Supply --input-archive PATH or --project-root PATH. The public repository contains code; numerical inputs and checkpoints are separate.')
    root = (args.extract_dir if args.extract_dir is not None else Path(tempfile.mkdtemp(prefix='pcfr3_'))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        assert all((root/name).resolve().is_relative_to(root) for name in archive.namelist())
        archive.extractall(root)
else:
    root = args.project_root.resolve()
# Retrieve the pinned author dependency under its upstream terms.
sys.path.insert(0, str(HERE.parent / 'scripts'))
from fetch_author_sources import ensure_sources
ensure_sources(root, only_mamba=True)
out = args.output.resolve()
assert (root/'work/comprehensive_completion_20261016/completion_env.py').is_file(), root
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
opened = set()
recording = True

def audit(event, values):
    if recording and event == 'open' and isinstance(values[0], (str, bytes)):
        try:
            path = Path(os.fsdecode(values[0])).resolve()
            if path.is_relative_to(root) and path.is_file():
                opened.add(path)
        except (OSError, ValueError):
            pass

sys.addaudithook(audit)
sys.path.insert(0, str(root/'work/comprehensive_completion_20261016'))
import completion_env as env

np, torch = env.np, env.torch
torch.set_num_threads(1)
scene, epsilon, seed = 'metro', 4.0, 101
world = dict(N=2048, eps=epsilon, rho=0.6, alpha=0.0, attack='positive')
dataset = env.p.scene_data(scene)
frozen = env.packet(env.HOUR/'packets/metro_101_0_0_0.npz')
start = int(frozen['start'])
network, _, _, _ = env.c.public_assets(scene, seed, dataset)
truth, forecast = env.rt.s.dp.episode(dataset, network, start)
np.testing.assert_allclose(forecast, frozen['mu'], rtol=0, atol=1e-7)

# The default selector keeps the neural center. Boundary replacement is absent.
radius = frozen['rad'][:, :, 0]
records = env.p.draw_records(truth, forecast, dataset, world, seed)
packet, _ = env.p.GENERALIZED_ENCODE(
    records, forecast, dataset, radius, world, seed, 'comp', 'residual')
packet.update(mu=forecast, errors=frozen['errors'], pvar=frozen['pvar'],
              lo=dataset['lo'], hi=dataset['hi'])
# This allowlist removes latent records and reference truth at the server API.
server_input = env.complete_input(scene, packet)
assert not any(k in server_input for k in ('truth', 'u', 'y', 'A', 'bad'))
base, _ = env.rt.s.base_fit(scene, server_input, epsilon, seed)
policy = env.rules()[scene][str(epsilon)]
predictions, diagnostics = env.solve(scene, server_input, epsilon, policy, base)
arrays = dict(forecast=forecast, radius=radius, counts=packet['counts'],
              cohort_sizes=packet['ng'], truth=truth, **predictions)
checks = {}
if args.check is not None:
    expected = np.load(args.check, allow_pickle=False)
    for name, value in arrays.items():
        if np.issubdtype(value.dtype, np.integer):
            np.testing.assert_array_equal(value, expected[name])
        else:
            np.testing.assert_allclose(value, expected[name], rtol=1e-7, atol=1e-8)
        checks[name] = float(np.max(np.abs(value-expected[name])))

for module in list(sys.modules.values()):
    fn = getattr(module, '__file__', None)
    if fn:
        path = Path(fn).resolve()
        if path.is_relative_to(root) and path.is_file():
            opened.add(path)
recording = False
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out/'arrays.npz', **arrays)
np.savez_compressed(out/'public_inputs.npz',
    history=dataset['y'][start-8:start],
    future_calendar=dataset['cal'][start-7:start+8],
    elapsed=dataset['dt'][start-7:start+8],
    public_errors=frozen['errors'], public_variance=frozen['pvar'],
    lower=dataset['lo'], upper=dataset['hi'])
summary = dict(
    purpose='One fixed numerical example; not independent scientific validation',
    scene=scene, start=start, epsilon=epsilon, world=world, random_seed=seed,
    policy=policy['primary'],
    metrics={name: env.metrics(value, truth) for name, value in predictions.items()},
    default_context='Frozen neural forecast; no automatic boundary replacement',
    server_input_keys=sorted(server_input), counts_shape=list(packet['counts'].shape),
    report_totals_valid=bool(np.all(packet['counts'].sum(-1)==packet['ng'])),
    comparison_max_absolute_errors=checks, python=platform.python_version(),
    dependencies={name: importlib.metadata.version(name)
                  for name in ['numpy','scipy','torch','pandas','einops']})
(out/'summary.json').write_text(json.dumps(summary, indent=2, default=env.p.json_default), encoding='utf8')
(out/'dependencies.json').write_text(json.dumps(sorted(str(x.relative_to(root)) for x in opened), indent=2), encoding='utf8')
print(json.dumps(summary, indent=2, default=env.p.json_default))
