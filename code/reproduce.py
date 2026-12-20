"""Run every stage of the paper's computations in order (about seven hours on a four-core laptop).

usage: python -I reproduce.py [workers]

Stages: core consistency checks, cost model (run on an otherwise idle machine), calibration of the reference
policy, experiments E1, E3, E4, E5 and E2 (tuning, training, evaluation), tables, numbers and figures.
Every experiment writes results/<name>.json; make_tables.py and make_figures.py regenerate everything that
the paper prints from those files, and check_tables.py verifies the typeset tables against them."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def run(*args):
    cmd = [sys.executable, '-I'] + [os.path.join(HERE, args[0])] + list(args[1:])
    print('>>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=ENV, cwd=HERE)


def main():
    workers = sys.argv[1] if len(sys.argv) > 1 else '4'
    run('test_core.py')
    run('costs.py')
    run('run_calib.py')
    run('run_e1.py')
    run('run_e3.py')
    run('run_e4.py', 'abcd')
    run('run_e5.py')
    run('run_e2.py', 'tune', workers)
    run('run_e2.py', 'train', workers)
    run('run_e2.py', 'eval', workers)
    run('make_tables.py')
    run('make_figures.py')


if __name__ == '__main__':
    main()
