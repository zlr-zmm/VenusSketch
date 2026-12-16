"""Single-chain PDB parsing, replacement trace layout, and composite PDB export."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .schemas import ResidueRef


class PdbValidationError(ValueError):
    """Raised when an input PDB or anchor selection is invalid."""


ResidueKey = tuple[str, int, str]


@dataclass(frozen=True)
class Residue:
    key: ResidueKey
    name: str
    ca: np.ndarray
    atom_lines: tuple[str, ...]


@dataclass(frozen=True)
class ParsedStructure:
    chain: str
    residues: tuple[Residue, ...]

    @property
    def ca_coords(self) -> np.ndarray:
        return np.stack([residue.ca for residue in self.residues]).astype(np.float32)


@dataclass(frozen=True)
class TraceLayout:
    """Sequence layout after replacing the span between two anchor residues."""

    structure: ParsedStructure
    left_index: int
    right_index: int
    generated_count: int

    @property
    def fixed_indices(self) -> tuple[int, ...]:
        return tuple(range(0, self.left_index + 1)) + tuple(
            range(self.right_index, len(self.structure.residues))
        )

    @property
    def total_count(self) -> int:
        return len(self.fixed_indices) + self.generated_count

    @property
    def repair_slice(self) -> slice:
        return slice(self.left_index + 1, self.left_index + 1 + self.generated_count)

    @property
    def repair_mask(self) -> np.ndarray:
        result = np.zeros(self.total_count, dtype=bool)
        result[self.repair_slice] = True
        return result

    @property
    def content_source_indices(self) -> tuple[int | None, ...]:
        """Map each output position to source residue index, or None for generated CA."""
        before = tuple(range(0, self.left_index + 1))
        after = tuple(range(self.right_index, len(self.structure.residues)))
        return before + (None,) * self.generated_count + after


def _line_key(line: str) -> ResidueKey:
    try:
        return (line[21].strip() or "_", int(line[22:26]), line[26].strip())
    except (IndexError, ValueError) as error:
        raise PdbValidationError("PDB contains an atom record with an invalid residue identifier") from error


def parse_single_chain_pdb(pdb_text: str) -> ParsedStructure:
    """Parse ordered residues with CA coordinates while retaining original atom lines."""
    atoms_by_key: dict[ResidueKey, list[str]] = {}
    order: list[ResidueKey] = []
    ca_by_key: dict[ResidueKey, np.ndarray] = {}
    names: dict[ResidueKey, str] = {}
    chains: set[str] = set()

    models = 0
    for line in pdb_text.splitlines():
        if line.startswith("MODEL "):
            models += 1
            if models > 1:
                raise PdbValidationError("Choose a single PDB model before uploading")
        # Match the browser's ATOM-only selection. A HETATM named CA can be a calcium ion.
        if not line.startswith("ATOM  "):
            continue
        key = _line_key(line)
        if not line.isascii() or len(line) < 54:
            raise PdbValidationError("Expected fixed-width ASCII PDB atom records with XYZ coordinates")
        try:
            fields = [line[i:i+8].strip() for i in (30, 38, 46)]
            if any("_" in field for field in fields):
                raise ValueError
            xyz = [float(field) for field in fields]
            if not all(np.isfinite(x) and abs(x) <= np.finfo(np.float32).max for x in xyz):
                raise ValueError
        except ValueError as error:
            raise PdbValidationError(f"Residue {key} has invalid coordinates") from error
        if key not in atoms_by_key:
            atoms_by_key[key] = []
            order.append(key)
            names[key] = line[17:20].strip() or "UNK"
        atoms_by_key[key].append(line)
        if line[12:16].strip() == "CA" and key not in ca_by_key:
            ca_by_key[key] = np.asarray(xyz, dtype=np.float32)
            chains.add(key[0])

    if not ca_by_key:
        raise PdbValidationError("PDB has no protein C-alpha atoms")
    if len(ca_by_key) < 2:
        raise PdbValidationError("At least two distinct C-alpha residues are required")
    if len(chains) != 1:
        raise PdbValidationError("local inference supports exactly one PDB chain")
    residues = tuple(
        Residue(key=key, name=names[key], ca=ca_by_key[key], atom_lines=tuple(atoms_by_key[key]))
        for key in order if key in ca_by_key
    )
    return ParsedStructure(chain=next(iter(chains)), residues=residues)


def residue_index(structure: ParsedStructure, ref: ResidueRef) -> int:
    wanted = (ref.chain or "_", int(ref.residue_number), ref.insertion_code or "")
    for index, residue in enumerate(structure.residues):
        if residue.key == wanted:
            return index
    raise PdbValidationError(
        f"anchor {ref.chain}:{ref.residue_number}{ref.insertion_code} is not a CA residue in the uploaded PDB"
    )


def build_trace_layout(
    structure: ParsedStructure,
    left_anchor: ResidueRef,
    right_anchor: ResidueRef,
    generated_count: int,
    *,
    max_residues: int,
) -> TraceLayout:
    left = residue_index(structure, left_anchor)
    right = residue_index(structure, right_anchor)
    if left == right:
        raise PdbValidationError("the two endpoints must be different residues")
    if left > right:
        left, right = right, left
    layout = TraceLayout(structure, left, right, generated_count)
    if layout.total_count > max_residues:
        raise PdbValidationError(
            f"replacement produces {layout.total_count} residues; model limit is {max_residues}"
        )
    return layout


def iter_content_atoms(layout: TraceLayout) -> Iterable[tuple[int, Residue]]:
    """Yield output positions and fixed source residues."""
    for final_index, source_index in enumerate(layout.content_source_indices):
        if source_index is not None:
            yield final_index, layout.structure.residues[source_index]


def write_composite_pdb(path: Path, layout: TraceLayout, refined_world: np.ndarray) -> None:
    """Write fixed scaffold atoms and generated CA coordinates as one renumbered chain."""
    if refined_world.shape != (layout.total_count, 3) or not np.isfinite(refined_world).all():
        raise ValueError("Invalid result coordinates")
    path.parent.mkdir(parents=True, exist_ok=True)
    chain = layout.structure.chain if layout.structure.chain != "_" else "A"
    lines = [
        "REMARK   1 VenusSketch Stage 2 local-refinement result",
        "REMARK   1 Original content atoms are retained; generated residues are CA-only GLY placeholders.",
        "REMARK   1 B-factor 1.00 marks generated C-alpha residues.",
    ]
    atom_serial = 1
    for final_index, source_index in enumerate(layout.content_source_indices):
        resseq = final_index + 1
        if source_index is None:
            x, y, z = refined_world[final_index]
            if any(len(f"{coord:8.3f}") != 8 for coord in (x, y, z)):
                raise ValueError("Result coordinates exceed the PDB column width")
            lines.append(
                f"ATOM  {atom_serial:5d}  CA  GLY {chain}{resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  1.00           C"
            )
            atom_serial += 1
            continue
        residue = layout.structure.residues[source_index]
        for original in residue.atom_lines:
            padded = original.ljust(80)
            rewritten = (
                f"{padded[:6]}{atom_serial:5d}{padded[11:21]}{chain}{resseq:4d} "
                f"{padded[27:]}"
            ).rstrip()
            lines.append(rewritten)
            atom_serial += 1
    if atom_serial > 100000 or layout.total_count > 9999:
        raise ValueError("Result exceeds PDB serial number limits")
    lines.extend(["TER", "END"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
