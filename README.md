# Bidirectionally coupled oscillators — Arnold tongues

Source code accompanying the review paper. Two oscillators are coupled
bidirectionally with strength *K* and detuned symmetrically about a common
frequency $f_0$ ($f_1 = f_0 + \Delta f/2$, $f_2 = f_0 - \Delta f/2$). The study
maps **Arnold tongues** — the regions of the $K$–$\Delta f$ plane where the pair
phase-locks — across four oscillator models spanning levels of abstraction:

| Model | Description |
|---|---|
| **Kuramoto** | analytical phase oscillators |
| **Van der Pol** | relaxation oscillators |
| **Matsuoka** | half-centre neural oscillators |
| **AdEx spiking CPG** | 4-neuron adaptive-exponential spiking network |

## Contents

| File | What it is |
|---|---|
| [`interactive_oscillators.ipynb`](interactive_oscillators.ipynb) | **Interactive, CPU-only** notebook: run example time-domain simulations of all four models, varying coupling and detuning with sliders. Runs free online (see below). |
| `arnold_tongues.ipynb` | Full study notebook: GPU/CUDA Arnold-tongue parameter sweeps plus the publication figures. **Requires an NVIDIA GPU + CUDA toolkit.** |
| `main_bidir.cu` | Unified CUDA sweep tool used by `arnold_tongues.ipynb`. |
| `requirements.txt` | Python dependencies for the interactive notebook. |
| `CITATION.cff` | Citation metadata for this code. |
| `LICENSE` | MIT License. |

## Run the interactive notebook online (free, no install)

**Binder** — full interactive widgets, no account needed:

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ferrarioa5/code_jexpbiol_2026/main?labpath=interactive_oscillators.ipynb)

**Google Colab** — [open here](https://colab.research.google.com/github/ferrarioa5/code_jexpbiol_2026/blob/main/interactive_oscillators.ipynb), then run all cells.

## Run locally

```bash
pip install -r requirements.txt
jupyter lab interactive_oscillators.ipynb
```

Reproducing the full Arnold-tongue sweeps additionally needs an NVIDIA GPU with
the CUDA toolkit (`nvcc`); `arnold_tongues.ipynb` compiles and runs `main_bidir.cu`.
The notebook writes the sweep results to `out_bidi_<model>/` and the figures as
SVG files in the repository folder; these generated files are not tracked by git.

## Authors

- **Andrea Ferrario**: oscillator models, CUDA sweep tool and notebooks.
- **Alessandro Pazzaglia** ([@AlexPazzaglia](https://github.com/AlexPazzaglia)):
  the 4-neuron AdEx spiking CPG model and its burst-based phase analysis
  (original Brian2 implementation, ported here to CUDA and NumPy).

To cite this code, use the metadata in [`CITATION.cff`](CITATION.cff)
(GitHub's "Cite this repository" button).

## License

Released under the [MIT License](LICENSE).
