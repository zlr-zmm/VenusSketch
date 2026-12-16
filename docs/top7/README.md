# Top7 · One sketch with and without helix labels

The orange stroke makes **four turns** from the green anchor to the purple anchor. We generated its 129 screen points before inference and replayed them in the [web viewer](viewer.png). Both runs use the same stroke, camera, scaffold, anchors, length and seed. The only difference between the saved requests is `generated_sse`.

![The Top7 strand and the same four-turn stroke, followed by two outputs. With no user labels all 15 positions are coil. With 15 helix labels nine positions are helical and six are coil.](label-comparison.png)

| Run | Stage 1 prediction | Labels passed to Stage 2 | Assignment from exported Cα positions |
| --- | --- | --- | --- |
| [No user labels](unlabeled.json) | `CCCCCCCCCCCCCCC` | `CCCCCCCCCCCCCCC` | [`CCCCCCCCCCCCCCC`](unlabeled.pdb) |
| [15 helix labels](request.json) | `CCCCCCCCCCCCCCC` | `HHHHHHHHHHHHHHH` | [`HHHHHHHHHCCCCCC`](stage2_result.pdb) |

When the secondary-structure field is blank, [Stage 2 uses the labels predicted by Stage 1](../../service/stage2/model.py). Entering labels replaces those predictions for the edited span. The final strips in the figure come from the exported coordinates. In this comparison, the helical segment appears only with explicit helix labels.

## Coordinates and assignments

The [input](input.pdb) contains 92 Cα positions from [Top7, PDB 1QYS](https://www.rcsb.org/structure/1QYS) by Kuhlman et al. It retains chain A positions 3–94, including the Cα of modified residue A37. All residue names are `GLY` placeholders.

- The original span A16–A22 contains seven β-strand positions between anchors A15 and A23.
- The exported chain starts at 1. The same anchors are now A13 and A29. In the labeled run, A14–A22 are helical and A23–A28 are coil.
- All 85 retained Cα coordinates, including both anchors, match the input at PDB precision in both runs.

We applied [Biotite 0.40.0 `annotate_sse`](https://www.biotite-python.org/latest/apidoc/biotite.structure.annotate_sse.html) to each complete trace before extracting the span between the anchors. The P-SEA assignments use `H` for helix, `E` for strand and `C` for coil. Both runs used the local checkpoints on CPU, Stage 2 seed 42, 50 integration steps and a start time of 0.85. Refolding was off.
