"""Recompute the reported results from the archived experimental scores."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent


def run(script: Path, *arguments: str) -> None:
    print(f'== {script.name} ==', flush=True)
    env = os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '1')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUTF8'] = '1'
    subprocess.run([sys.executable, str(script), *arguments], cwd=ROOT, env=env, check=True)


def width_replays() -> None:
    for folder, program in (
        ('qwen_same_method', 'qwen_width_stats.py'),
        ('gemma_width_vqa', 'gemma_analysis.py'),
    ):
        directory = ROOT / 'formal' / folder
        run(directory / program, 'reproduce', '--root', str(directory))


def manuscript_replay(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    scratch = output.parent / f'.qira-replay-{uuid4().hex}'
    scratch.mkdir(parents=True)
    try:
        working = scratch / 'replay'
        shutil.copytree(ROOT / 'replay', working, ignore=shutil.ignore_patterns('__pycache__'))
        v7 = next(working.glob('v7执行_*'))
        for name in ('analysis', 'prediction', 'endpoints', 'h3', 'figure', 'audit'):
            run(v7 / f'qira_{name}.py')

        manuscript = working / 'manuscript_draft'
        controls = manuscript / 'qa' / 'recomputed_controls.json'
        run(manuscript / 'qa' / 'qira_controls.py', str(controls))
        figures = manuscript / 'figures'
        run(figures / 'make_figures.py')

        output.mkdir(parents=True)
        for artifact in sorted(v7.glob('QIRA_*')):
            if artifact.suffix in {'.json', '.csv', '.png'}:
                shutil.copy2(artifact, output)
        for artifact in sorted(figures.glob('fig[1-4]_*.pdf')):
            shutil.copy2(artifact, output)
        shutil.copy2(figures / 'figure_data.json', output)
        shutil.copy2(controls, output / 'qira_controls_results.json')
    finally:
        if scratch.resolve().parent == output.parent:
            shutil.rmtree(scratch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width-only', action='store_true', help='run the Qwen and Gemma score replays')
    parser.add_argument('--output', type=Path, default=ROOT / 'reproduction-output',
                        help='new directory for analysis and figure outputs')
    args = parser.parse_args()
    width_replays()
    if not args.width_only:
        manuscript_replay(args.output.resolve())


if __name__ == '__main__':
    main()
