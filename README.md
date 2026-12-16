<div align="center">

<h1>Editing protein structures with sketches through multimodal geometric modeling</h1>

<h3>Official Implementation of <b>VenusSketch</b></h3>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Molstar](https://img.shields.io/badge/Frontend-React%20%2B%20Mol%2A-0b6571?logo=react&logoColor=white)](https://molstar.org/)
[![Node.js](https://img.shields.io/badge/Node.js-22.12%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Original code license](https://img.shields.io/badge/Code-MIT-blue)](LICENSE)

[Example](#top7-example) · [Datasets](#datasets) · [Installation](#1-installation) · [Checkpoints](#2-checkpoints) · [Launch](#3-launch) · [Usage](#4-usage) · [License](#license)

<br/>

<img src="docs/venussketch-demo.svg" alt="Illustration of the VenusSketch workflow from two anchors and a 2D stroke to a refined 3D backbone" width="100%" />

</div>

---

**VenusSketch** lets you edit a protein backbone by drawing a single stroke between two residues in a 3D viewer. The stroke specifies a path on screen but leaves its depth ambiguous. Stage 1 uses the camera view and the surrounding structure to predict a 3D Cα trace. Stage 2 refines the trace in the full chain while keeping the anchors and the rest of the scaffold fixed.

## Top7 example

![Top7 before editing, a four-turn sketch with 15 supplied helix labels, and the refined trace with nine helix and six coil positions](docs/top7-example.png)

In [Top7 (PDB 1QYS)](https://www.rcsb.org/structure/1QYS), seven residues form a β-strand between A15 and A23. We supplied a four-turn sketch and 15 helix labels. The refined segment has **nine consecutive helical positions followed by six coil positions**, as assigned from the exported Cα coordinates. All 85 retained Cα positions match the input.

[Input PDB](docs/top7/input.pdb) · [Output PDB](docs/top7/stage2_result.pdb)

## Datasets

[**Sketch2Backbone**](https://huggingface.co/datasets/LrZhang/Sketch2Backbone) contains **443,255 synthetic samples** in a single collection named `corpus`. Each record pairs a 2D sketch with a residue mask, input and reference Cα coordinates, camera parameters and secondary-structure labels.

[Browse the corpus](https://huggingface.co/datasets/LrZhang/Sketch2Backbone/viewer/default/corpus) · [Download the Parquet files](https://huggingface.co/datasets/LrZhang/Sketch2Backbone/tree/main/data) · [Restore PyTorch and PNG files](https://huggingface.co/datasets/LrZhang/Sketch2Backbone#download-the-full-corpus)

Download the full corpus (54.06 GB) with the Hugging Face CLI.

```bash
hf download LrZhang/Sketch2Backbone --repo-type dataset --local-dir Sketch2Backbone
```

To preview one shard, install `datasets` and `Pillow`.

```python
from datasets import load_dataset

shard = "hf://datasets/LrZhang/Sketch2Backbone/data/corpus-00000-of-00433.parquet"
sample = load_dataset("parquet", data_files={"corpus": shard}, split="corpus")[0]
print(sample["sample_id"], sample["image"].size)
```

The two evaluation sets are available separately.

| Benchmark | Tasks | Access |
| --- | --- | --- |
| [Sketch2Backbone-Test](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Test) | **470** local edits across 100 CATH domains, including the revised mask for `1u34A00_view01` | [ZIP](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Test/resolve/main/Sketch2Backbone-Test.zip) · [Browse](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Test/viewer/default/test) |
| [Sketch2Backbone-Linker](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Linker) | **368** inter-domain linker tasks from 350 AlphaFold DB predictions and 18 experimental structures | [ZIP](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Linker/resolve/main/Sketch2Backbone-Linker.zip) · [Browse](https://huggingface.co/datasets/LrZhang/Sketch2Backbone-Linker/viewer/default/test) |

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

## 2. Checkpoints

**[Download both checkpoints (ZIP, 137 MiB)](https://github.com/zlr-zmm/VenusSketch/releases/download/v1.0.0/VenusSketch-checkpoints.zip)** and extract the archive in the repository root. It places both files in [`checkpoints/`](checkpoints/). A fresh clone includes the directories only. You can [try the viewer](#try-the-viewer) without either model.

```bash
curl -fL https://github.com/zlr-zmm/VenusSketch/releases/download/v1.0.0/VenusSketch-checkpoints.zip -o VenusSketch-checkpoints.zip
unzip -n VenusSketch-checkpoints.zip
```

For individual downloads, save each file at the path shown below. Inference requires both files.

| Download | Save as | Used for |
| --- | --- | --- |
| [`stage1_best.pt`](https://github.com/zlr-zmm/VenusSketch/releases/download/v1.0.0/stage1_best.pt) | `checkpoints/stage1/best.pt` | Sketch lifting and secondary-structure prediction |
| [`stage2_latest.pt`](https://github.com/zlr-zmm/VenusSketch/releases/download/v1.0.0/stage2_latest.pt) | `checkpoints/stage2/latest.pt` | Backbone refinement |

To store the files elsewhere, set `VENUS_STAGE1_CHECKPOINT` and `VENUS_STAGE2_CHECKPOINT` in `.env`.

<details>
<summary><b>Optional refolding assets</b></summary>

Extract [`performance_eval.tar.gz`](https://github.com/zlr-zmm/VenusSketch/releases/download/v1.0.0/performance_eval.tar.gz) into `external/` to create `external/Performance_eval/`. Refolding also requires [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) under `external/ProteinMPNN/` and [ESMFold](https://huggingface.co/facebook/esmfold_v1). To use a local ESMFold model, set `VENUS_ESMFOLD_MODEL` in `.env`.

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

![The VenusSketch interface showing a locked view of Top7, a four-turn stroke and the supplied helix labels](docs/viewer.png)

1. **Load a structure.** Select or drop a single-chain `.pdb` or `.ent` file up to 10 MB, such as the [Top7 input](docs/top7/input.pdb).
2. **Pick two anchors.** Click residues or enter their PDB identifiers. The Top7 example uses `15` and `23`. The viewer hides the residues between them.
3. **Set the length.** The residue count excludes the anchors. Leave secondary structure blank to use Stage 1 predictions, or enter one label per position from Start to End. Use `C` for coil, `H` for helix, `E` for strand and `U` for unknown.
4. **Draw a stroke.** Rotate the structure until both anchors are visible. Click **Lock view** and draw from the green Start anchor to the purple End anchor.
5. **Inspect and download.** Click **Run inference**, review the refined backbone, then select **Download Stage 2 PDB**.

The exported PDB keeps the original coordinates of retained atoms and renumbers the chain from 1. New positions contain **Cα atoms only**, with `GLY` as a placeholder. Optional refolding uses CA-ProteinMPNN and ESMFold to report self-consistency metrics and provides a separate full-atom prediction.

---

## License

The original VenusSketch code and documentation use the MIT License. Model weights are restricted to non-commercial academic research and education. See [`LICENSE`](LICENSE) for the full terms.
