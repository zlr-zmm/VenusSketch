"""Standalone CA-ProteinMPNN + ESMFold refolding worker.

Run via ``python -m service.refold.worker`` or ``python -m service.refold``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from ..config import Settings
from ..pdb import parse_single_chain_pdb
from ..schemas import RefoldOptions


def canonicalize(pdb_path: Path, target: Path) -> int:
    """Normalize input PDB to chain A with 1-based sequential residue numbers."""
    structure = parse_single_chain_pdb(pdb_path.read_text())
    lines = []
    serial = 1
    for position, residue in enumerate(structure.residues, 1):
        # ProteinMPNN's fixed positions are indexed by Cα order. Match the
        # parser's first Cα even if only an alternate conformer is available.
        seen_ca = False
        for atom in residue.atom_lines:
            if atom[12:16].strip() == "CA":
                if seen_ca:
                    continue
                seen_ca = True
            elif atom[16:17] not in {" ", "A", ""}:
                continue
            line = atom.ljust(80)
            lines.append(
                f"ATOM  {serial:5d}" + line[11:16] + " " + line[17:21]
                + f"A{position:4d} " + line[27:]
            )
            serial += 1
    target.write_text("\n".join([*lines, "TER", "END"]) + "\n")
    return len(structure.residues)


def clean_json(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_archive(output: Path) -> None:
    """Only export public artifacts. Keep local paths, logs and unrelated files private."""
    with zipfile.ZipFile(output / "refold_results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("repair_mask.json", "summary.json", "best_refold.pdb", "sequences.fasta"):
            archive.write(output / name, name)
        protocol = json.loads((output / "protocol.json").read_text())
        for key in ("performance_eval_root", "proteinmpnn_root", "esmfold_model"):
            protocol.pop(key, None)
        archive.writestr("protocol.json", json.dumps(protocol, indent=2))
        designs = json.loads((output / "all_designs.json").read_text())
        public = []
        for index, design in enumerate(designs, 1):
            source = Path(design["pdb"]).resolve()
            if not source.is_relative_to(output / "evaluation"):
                raise ValueError("Refold file must be inside this job's evaluation directory")
            name = f"evaluation/design_{index}.pdb"
            archive.write(source, name)
            public.append({k: design[k] for k in (
                "index", "sequence", "scTM", "scRMSD", "scTM_mask", "scRMSD_mask", "pLDDT", "pLDDT_mask"
            ) if k in design} | {"pdb": name})
        archive.writestr("all_designs.json", json.dumps(public, indent=2))


def evaluate(args) -> dict:
    options = RefoldOptions(num_designs=args.num_designs, sampling_temp=args.sampling_temp)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pdb_path = Path(args.pdb).resolve()
    canonical = output / "input_chain_A.pdb"
    mask_path = Path(args.mask).resolve()
    if pdb_path.parent == output:
        raise ValueError("Keep the input PDB outside the output directory")
    mask_values = json.loads(mask_path.read_text())
    if not isinstance(mask_values, list) or not all(type(value) is bool for value in mask_values):
        raise ValueError("Mask must be a JSON array of booleans")
    if mask_path.parent == output and mask_path.name != "repair_mask.json":
        raise ValueError("Keep the input mask outside the output directory or use repair_mask.json")
    protocol = {
        "input_sha256": hashlib.sha256(pdb_path.read_bytes()).hexdigest(),
        "repair_mask": mask_values,
        "num_designs": options.num_designs,
        "sampling_temp": options.sampling_temp,
        "esmfold_model": args.esmfold_model,
        "performance_eval_root": str(Path(args.performance_eval_root).resolve()),
        "proteinmpnn_root": str(Path(args.proteinmpnn_root).resolve()),
        "device": args.device,
        "reference": "generated backbone, not native target",
        "selection": "maximum full-chain scTM; same sequence for all displayed metrics",
        "fixed_sequence": "mask=False positions; refold coordinates are not constrained",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Output belongs to a different refold configuration; choose a new output directory")
    if not protocol_path.exists() and any(path != mask_path and path.name != "refold.log" for path in output.iterdir()):
        raise ValueError("Choose an empty output directory for a new evaluation")
    length = canonicalize(pdb_path, canonical)
    mask = np.asarray(mask_values, dtype=bool)
    if len(mask) != length or not mask.any() or mask.all():
        raise ValueError("Mask must match the PDB length and include both edited and fixed residues")
    if output / "repair_mask.json" != mask_path:
        (output / "repair_mask.json").write_text(json.dumps(mask_values))
    protocol_path.write_text(json.dumps(protocol, indent=2))
    perf = Path(args.performance_eval_root).resolve()
    if not (perf / "self_consistency.py").is_file():
        raise ValueError(f"Performance_eval implementation not found: {perf}")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["PROTEINMPNN_DEVICE"] = args.device.split(":", 1)[-1] if ":" in args.device else "0"
    sys.path.insert(0, str(perf))
    from pdb_utils import read_sequence_from_pdb
    from self_consistency import run_self_consistency

    print(f"Refolding {length} residues, {options.num_designs} sequences on {args.device}", flush=True)
    result = run_self_consistency(
        canonical,
        args.proteinmpnn_root,
        output / "evaluation",
        num_designs=options.num_designs,
        sampling_temp=options.sampling_temp,
        mask=mask,
        mpnn_mask=mask,
        python_bin=sys.executable,
        device=args.device,
        esmfold_model=args.esmfold_model,
    )
    designs = result["per_design"]
    reference_sequence = read_sequence_from_pdb(canonical)
    fixed_positions = np.flatnonzero(~mask)
    for design in designs:
        seq = design["sequence"]
        if len(seq) != length or any(seq[i] != reference_sequence[i] for i in fixed_positions):
            raise ValueError("Refold sequence failed fixed-context validation")
    valid = [d for d in designs if math.isfinite(d["scTM"])]
    if not valid:
        raise ValueError("No finite scTM scores returned")
    best = max(valid, key=lambda d: d["scTM"])
    shutil.copyfile(best["pdb"], output / "best_refold.pdb")
    shutil.copyfile(output / "evaluation/sequences.fasta", output / "sequences.fasta")
    summary = clean_json({
        "num_designs": len(designs),
        "selected_design_index": best["index"],
        **{k: best[k] for k in ["sequence", "scTM", "scRMSD", "scTM_mask", "scRMSD_mask", "pLDDT", "pLDDT_mask"]},
        "passes_scTM": best["scTM"] > 0.5,
        "success_count": sum(d["scTM"] > 0.5 for d in designs),
        "fixed_sequence_verified": True,
        "reference": "generated backbone",
        "selection": "best full-chain scTM",
    })
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    (output / "all_designs.json").write_text(json.dumps(clean_json(designs), indent=2, allow_nan=False))
    write_archive(output)
    return summary


def main():
    settings = Settings.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--mask", required=True, help="JSON boolean list; true = redesign")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-designs", type=int, default=4)
    parser.add_argument("--sampling-temp", type=float, default=0.1)
    parser.add_argument("--performance-eval-root", default=str(settings.performance_eval_root))
    parser.add_argument("--proteinmpnn-root", default=str(settings.proteinmpnn_root))
    parser.add_argument("--esmfold-model", default=settings.esmfold_model)
    parser.add_argument("--device", default=settings.device)
    print(json.dumps(evaluate(parser.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
