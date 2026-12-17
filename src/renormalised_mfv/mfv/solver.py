"""What the features need to know about the solver that made a data file, stored beside it as <file>.solver.json.

  python -m renormalised_mfv.mfv.solver DATA.mat SUBSTEPS [--hopf-cole]      describe an existing file

``substeps`` is the number of solver steps between two stored frames. ``hopf_cole`` says that the solution is the
logarithm of a stochastic heat equation, so that the solver never formed (d_x h)^2.
"""
from __future__ import annotations

import argparse
import json
from os import PathLike
from pathlib import Path


def solver_file(data_path: str | PathLike) -> Path:
    return Path(f"{data_path}.solver.json")


def write_solver(data_path: str | PathLike, *, substeps: int, hopf_cole: bool = False) -> None:
    if type(substeps) is not int or substeps < 1 or type(hopf_cole) is not bool:
        raise ValueError("substeps must be a positive integer and hopf_cole a boolean.")
    solver_file(data_path).write_text(json.dumps({"substeps": substeps, "hopf_cole": hopf_cole}) + "\n")


def read_solver(data_path: str | PathLike) -> dict:
    """{'substeps', 'hopf_cole'}; renormalised_mfv.solver_of turns them into the solver options of from_grid."""
    path = solver_file(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Describe the solver of this file once with "
                                f"python -m renormalised_mfv.mfv.solver {data_path} SUBSTEPS [--hopf-cole]")
    facts = json.loads(path.read_text())
    if set(facts) != {"substeps", "hopf_cole"}:
        raise ValueError(f"{path} must hold exactly substeps and hopf_cole.")
    return facts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data"), p.add_argument("substeps", type=int), p.add_argument("--hopf-cole", action="store_true")
    a = p.parse_args()
    if not Path(a.data).is_file():
        raise SystemExit(f"No data file {a.data}")
    write_solver(a.data, substeps=a.substeps, hopf_cole=a.hopf_cole)
