"""Orchestration script to rebuild model artifacts.
It will:
 - fit and save the shared gender OHE
 - train the router model
 - train all specialty models
 - train the engineering model

This script executes module entrypoints so it behaves consistently with manual runs.
"""
import sys
import subprocess
import os

ROOT_PY = sys.executable

MODULES = [
    'training.save_gender_ohe',
    'training.train_router',
    'training.train_specialties',
    'training.train_engineering',
]


def run_module(mod):
    print(f'>> Running: python -m {mod}')
    rv = subprocess.run([ROOT_PY, '-m', mod], cwd=os.getcwd())
    if rv.returncode != 0:
        raise RuntimeError(f'Module {mod} failed with code {rv.returncode}')


def main():
    for m in MODULES:
        run_module(m)
    print('Rebuild completed.')


if __name__ == '__main__':
    main()
