<div align="center">

<h1>Editing protein structures with sketches through multimodal geometric modeling</h1>

<h3>Official Implementation of <b>VenusSketch</b></h3>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Molstar](https://img.shields.io/badge/Frontend-React%20%2B%20Mol%2A-0b6571?logo=react&logoColor=white)](https://molstar.org/)
[![Node.js](https://img.shields.io/badge/Node.js-22.12%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![License](https://img.shields.io/badge/License-Non--Commercial%20Academic-b91c1c)](LICENSE)

[Example](#top7-example) · [Installation](#1-installation) · [Checkpoints](#2-model-files) · [Launch](#3-launch) · [Usage](#4-usage) · [License](#license)

<br/>

<img src="docs/venussketch-demo.svg" alt="Illustration of the VenusSketch workflow from two anchors and a 2D stroke to a refined 3D backbone" width="100%" />

</div>

---

**VenusSketch** lets you edit a protein backbone by drawing a single stroke between two residues in a 3D viewer. The stroke specifies a path on screen but leaves its depth ambiguous. Stage 1 uses the camera view and the surrounding structure to predict a 3D Cα trace. Stage 2 refines the trace in the full chain while keeping the anchors and the rest of the scaffold fixed.

## Top7 example

![Top7 before editing, a four-turn sketch with 15 supplied helix labels, and the refined trace with nine helix and six coil positions](docs/top7/comparison.png)

In [Top7 (PDB 1QYS)](https://www.rcsb.org/structure/1QYS), seven residues form a β-strand between A15 and A23. We supplied a four-turn sketch and 15 helix labels. The refined segment has **nine consecutive helical positions followed by six coil positions**, as assigned from the exported Cα coordinates. All 85 retained Cα positions match the input.

With the same sketch and the secondary-structure field left blank, all 15 positions were assigned coil. The [side-by-side comparison](docs/top7/README.md) includes both requests and outputs.

[Input PDB](docs/top7/input.pdb) · [Sketch and camera](docs/top7/request.json) · [Output PDB](docs/top7/stage2_result.pdb) · [Viewer screenshot](docs/top7/viewer.png)

---

## 1. Installation

Clone the repository and run the remaining commands from its root directory.

```bash
git clone https://github.com/zlr-zmm/VenusSketch.git
cd VenusSketch
```

### Try the viewer

With Node.js 22.12 or newer, npm and a WebGL browser, you can inspect the example and draw a stroke without installing the models.

```bash
(cd web && npm ci && npm run dev)
```

Open [the viewer](http://127.0.0.1:5174) and load [the Top7 input](docs/top7/input.pdb). The UI displays **API offline** when only the frontend is running. Stop the viewer with **Ctrl+C** before launching both servers.

### Run both stages

Use Linux with Bash, Python 3.10 or newer, and the Node.js setup above. The default device is `cuda:0`. Set `VENUS_DEVICE=cpu` in `.env` to use a CPU.

```bash
conda create -n venussketch -c conda-forge python=3.11 pymol-open-source -y
conda activate venussketch
python -m pip install -r service/requirements.txt
```

<details>
<summary><b>Optional dependencies for refolding</b></summary>

```bash
python -m pip install transformers==4.57.6 accelerate biopython tmtools
```

</details>

---

## 2. Model files

The source includes the model definitions and the Top7 example. Inference requires two separate checkpoints. Check [GitHub Releases](https://github.com/zlr-zmm/VenusSketch/releases) for availability.

| File | Local path | Used for |
| --- | --- | --- |
| `stage1_best.pt` | `checkpoints/stage1/best.pt` | Sketch lifting and secondary-structure prediction |
| `stage2_latest.pt` | `checkpoints/stage2/latest.pt` | Backbone refinement |
| `performance_eval.tar.gz` | Extract into `external/` to create `external/Performance_eval/` | Optional refolding |

<details>
<summary><b>Optional refolding assets</b></summary>

Refolding also requires [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) under `external/ProteinMPNN/` and [ESMFold](https://huggingface.co/facebook/esmfold_v1). The evaluator expects `self_consistency.py`, `metrics.py` and `pdb_utils.py` in `external/Performance_eval/`. To use a local ESMFold model, set `VENUS_ESMFOLD_MODEL` in `.env`.

</details>

---

## 3. Launch

To override the default device, API port or model paths, copy [`.env.example`](.env.example) to `.env` and edit the copy. Then start the application.

```bash
./start.sh
```

The launcher installs the frontend packages on first use and starts both servers. Open [VenusSketch](http://127.0.0.1:5174) or check [API capabilities](http://127.0.0.1:8001/api/capabilities) for missing model files and dependencies. Press **Ctrl+C** to stop both servers.

---

## 4. Usage

![The VenusSketch interface showing a locked view of Top7, a four-turn stroke and the supplied helix labels](docs/top7/viewer.png)

1. **Load a structure.** Select or drop a single-chain `.pdb` or `.ent` file up to 10 MB. Try [Top7](docs/top7/input.pdb) or the [synthetic trace](docs/synthetic-trace.pdb).
2. **Pick two anchors.** Click residues or enter their PDB identifiers. The Top7 example uses `15` and `23`. The viewer hides the residues between them.
3. **Set the length.** The residue count excludes the anchors. Leave secondary structure blank to use Stage 1 predictions, or enter one label per position from Start to End. Use `C` for coil, `H` for helix, `E` for strand and `U` for unknown.
4. **Draw a stroke.** Rotate the structure until both anchors are visible. Click **Lock view** and draw from the green Start anchor to the purple End anchor.
5. **Inspect and download.** Click **Run inference**, review the refined backbone, then select **Download Stage 2 PDB**.

The exported PDB keeps the original coordinates of retained atoms and renumbers the chain from 1. New positions contain **Cα atoms only**, with `GLY` as a placeholder. Optional refolding uses CA-ProteinMPNN and ESMFold to report self-consistency metrics and provides a separate full-atom prediction.

---

## License

This repository and released model weights are licensed strictly for **non-commercial academic research and educational use only** — any commercial use is prohibited without prior written permission. See [`LICENSE`](LICENSE) for full terms.
