"""Subprocess launcher for CA-ProteinMPNN + ESMFold refolding."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..config import Settings
from ..schemas import RefoldOptions


def run_refold(
    pdb_path: Path,
    repair_mask: np.ndarray,
    output: Path,
    options: RefoldOptions,
    settings: Settings,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    mask_path = output / "repair_mask.json"
    mask_path.write_text(json.dumps(np.asarray(repair_mask, dtype=bool).tolist()))
    command = [
        sys.executable, "-m", "service.refold.worker",
        "--pdb", str(pdb_path.resolve()),
        "--mask", str(mask_path.resolve()),
        "--output", str(output.resolve()),
        "--num-designs", str(options.num_designs),
        "--sampling-temp", str(options.sampling_temp),
        "--performance-eval-root", str(settings.performance_eval_root),
        "--proteinmpnn-root", str(settings.proteinmpnn_root),
        "--esmfold-model", settings.esmfold_model,
        "--device", settings.device,
    ]
    with (output / "refold.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[2],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=settings.refold_timeout)
        except subprocess.TimeoutExpired as error:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError("Refold timed out; Stage 2 PDB is retained. See refold/refold.log.") from error
    if returncode:
        raise RuntimeError("Refold failed; Stage 2 PDB is retained. See refold/refold.log.")
    return json.loads((output / "summary.json").read_text())
