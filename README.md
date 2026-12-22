# When Noise Activates Quantum Control of Order

**Rashi Adhikari, Luis Cort Barrada and Michał Studziński**

International Centre for Theory of Quantum Technologies, University of Gdańsk, Poland

[Start with the notebook](first_steps.ipynb) · [Physics guide](docs/physics.md) · [Reproduce a figure or table](docs/computations.md) · [Run the checks](#check-the-results)

Two uses of the same unknown gate are available. Can a circuit that controls their order coherently outperform the best sequential strategy with arbitrary memory? We study inversion of the gate and recovery of a bit encoded in an unknown qubit basis.

**A first example.** Suppose a detector loses half the signs produced by interference of the two orders. Keeping an “unknown” outcome improves bit recovery by 1.20 percentage points at gate visibility $v=3/4$. Filling in the missing signs at random gives 75% correct reports and removes the entire advantage. Every trial counts.

![Circuit and three plots showing the gains, the threshold for bit readout, and the difference between flagged erasure and guessing.](figures/order.png)

[Open the vector figure](figures/order.pdf). Panel (a) shows what the decoder receives. Panel (b) compares the gains in the two tasks. Panel (c) gives the boundary for symmetric sign errors. Panel (d) is the example above.

## Your first calculation

Download the [ZIP](https://github.com/studzinskimg-afk/noise-activated-order/archive/refs/heads/main.zip) and extract it, or use Git. Run commands from the folder containing `verify.py`.

```sh
git clone https://github.com/studzinskimg-afk/noise-activated-order.git
cd noise-activated-order
python3 examples/first_calculation.py
```

This example uses only the Python standard library. The main numbers should be

```text
Ordered success      0.77343750
Flagged success      0.78544922
Gain                 123/10240 = 1.201172 percentage points
Error after guessing 25.0000%
Critical error       13.3499%
Gain after guessing  0 percentage points
```

The fraction $123/10240$ is a difference of probabilities. Multiply by 100 for percentage points. The script also compares the formula with the entire [erasure curve](analysis/prl_order/erasure.csv).

## A first reading path

1. Read [the experiment and benchmarks](docs/physics.md#the-experiment). Start with the difference between gate noise and sign errors.
2. Open [first_steps.ipynb](first_steps.ipynb). The saved outputs let you read the calculations on GitHub. To change the detector and solve the optimization yourself, follow the installation instructions below.
3. Reproduce [Table S1](docs/computations.md#table-s1-and-the-three-optimized-gains). At 10% sign error the qutrit gain is only about 0.000715 percentage points. Check the units and solver residuals before interpreting a tiny difference.
4. Work through [the exercises](docs/physics.md#short-exercises-with-solutions). They distinguish a circuit tuned for each visibility from a single circuit designed to work over an interval.

## Install the scientific environment

Use **Python 3.11** for a fresh environment. The packages are pinned in [requirements.txt](requirements.txt). On macOS or Linux run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows with PowerShell use

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the optional interactive notebook, install JupyterLab in that same environment. Select the Python kernel in this environment and use **Run All Cells**.

```sh
python -m pip install jupyterlab
python -m jupyter lab first_steps.ipynb
```

## Check the results

| Command | What it does |
| --- | --- |
| `python verify.py` | Five short checks, including the example, the fixed bit preparation and rational certificates. |
| `python verify.py --full --jobs 2` | Twenty-two checks, including the saved data, seven circuit simulations, analytical formulas, causal games, larger SDP comparisons and sign thresholds. |
| `python verify.py --full --figures --jobs 2` | Also regenerates all five PDF figures in a temporary directory and compares four numerical tables with the supplied curves. |
| `python analysis/order_noise/examples.py` | Prints the three gains at each sign error for Table S1 and further high-dimensional examples. |

Keep Python assertions enabled. Use `--jobs 1` on machines with limited memory. Check the per-script logs in `build/checks/` if a test fails. The suite reads the saved results. It does not refit the certificates or repeat every expensive scan. [The calculation guide](docs/computations.md) gives the separate regeneration commands and explains which files they overwrite.

Some solver runs report `optimal_inaccurate`. A small computed difference can even have the wrong sign. At phase-flip probability $p=0.411$, for example, the strict gain follows from [rational certificates](data/nondepol_certificates.json). Run `python src/check_noise_certificates.py` to check them. The proofs in the Supplemental Material establish statements for continuous ranges of parameters.

## Repository map

| Location | Contents |
| --- | --- |
| [docs](docs/) | Physical model, derivations, worked examples, exercises, figure and table instructions. |
| [analysis/order_noise](analysis/order_noise/) | Imperfect detectors, fixed order, endpoint expansions, qubits and higher dimensions. |
| [analysis/prl_order](analysis/prl_order/) | Physical qutrit check, interval bounds, figure scripts and plotted data. |
| [analysis](analysis/) | Optimized and prescribed bit readout checks. |
| [src](src/) | Choi conventions, symmetry reduction, optimization, independent numerical solves, circuit constructions, causal tests and certificate verifiers. |
| [data](data/) | Numerical grids, solver diagnostics, process matrices and integer certificate data. Two further sets of integer witnesses are in [src/one_memory.json](src/one_memory.json) and [src/switch_duals.json](src/switch_duals.json). |
| [figures](figures/) and [tables](tables/) | Figure files and the three automatically typeset tables. Tables S1 and S5 are covered in the calculation guide. |

## Attribution and support

When referring to these calculations, cite Rashi Adhikari, Luis Cort Barrada and Michał Studziński, *When Noise Activates Quantum Control of Order*. Include the repository URL and the revision from `git rev-parse HEAD` to identify the exact files used.

All authors acknowledge support from the National Science Centre, Poland (NCN), through SONATA BIS 14 Grant No. 2024/54/E/ST2/00316, *Efficient higher-order quantum computations*.
