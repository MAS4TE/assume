# Digital model of Bressoux

`run_digital_model.ipynb` runs a small case study through the whole chain: a few households on one
LV feeder of Bressoux, the ASSUME weekly storage market (BUC bidding), then the power flow of the
digital twin with and without the market. Everything is installed from GitHub:

| What | Where it comes from |
|---|---|
| ASSUME + the MAS4TE simulation (`../simulation.py`) | [`MAS4TE/assume`](https://github.com/MAS4TE/assume), branch `grid-sim` (this repo) |
| digital twin engine (`digital_twin` package) | [`MAS4TE/digital_twin`](https://github.com/MAS4TE/digital_twin), pinned commit in `requirements.txt` |
| battery utility calculator | [`NOWUM/battery-utility-calculator`](https://github.com/NOWUM/battery-utility-calculator), pulled in by ASSUME |
| scenario data (`data/`) | **not on GitHub**, sent separately as `data.zip` |

## Setup (once)

You need **git** and **Python 3.12**: either conda (option A) or a plain Python 3.12 from
python.org (option B). Works on macOS, Linux and Windows. First get the code:

```bash
git clone -b grid-sim https://github.com/MAS4TE/assume.git
cd assume
```

### Option A: conda

On Windows, type these in the *Anaconda Prompt*.

```bash
conda create -n MAS4TE python=3.12 -y
conda activate MAS4TE
cd mas4te/digital_twin
pip install -r requirements.txt                       # run it from this folder
python -m ipykernel install --user --name mas4te --display-name "Python (MAS4TE)"
```

### Option B: `.venv` in the repository

The env lives in `assume/.venv` (ignored by git); VS Code finds it on its own.

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
cd mas4te/digital_twin
pip install -r requirements.txt                       # run it from this folder
python -m ipykernel install --user --name mas4te --display-name "Python (MAS4TE)"
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # cmd: .venv\Scripts\activate.bat
cd mas4te\digital_twin
pip install -r requirements.txt     # run it from this folder
python -m ipykernel install --user --name mas4te --display-name "Python (MAS4TE)"
```

If PowerShell refuses to run `Activate.ps1`, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Both options register the same kernel name, **Python (MAS4TE)**: the last one installed is the one the
notebook uses.

### Data

Put the `data.zip` you received in `assume/mas4te/digital_twin` and unzip it there, so you get
`data/bressoux/scenarios/{low,medium,high}/...`:

```bash
unzip data.zip          # Windows: tar -xf data.zip  (or right click > Extract All, into this folder)
```

## Run

Open `run_digital_model.ipynb` from this folder (VS Code, or `jupyter lab` started here), pick the
kernel **Python (MAS4TE)** and run all cells. The three scenarios take about 20 minutes (6 market runs
and 9 power flows). Results go to `runs/<RUN_NAME>/` (CSV tables, PNG plots and the network map
`network_map.html`).

The parameters are in the first code cell: the feeder, the seed and the participation share that choose
the market participants, the scenarios, and the prices (flat placeholders for now, see the notes at the
end of the notebook).
