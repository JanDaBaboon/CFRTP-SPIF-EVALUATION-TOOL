# Setup on a fresh machine

You only need to do this once per computer.

**A note on the Python command.** The same program has a different name
depending on the operating system:

- **macOS/Linux**: use `python3` (plain `python` often does not exist).
- **Windows**: use `py -3` (the Python launcher installed with Python).
  If `py` is not found, use `python`.

The commands in this repo's docs are written with `python3`. On Windows,
replace `python3` with `py -3` everywhere.

If your project folder path contains spaces (for example
`C:\Users\me\My Research\CFRTP-SPIF-EVALUATION-TOOL`), put quotes around any
file path you type in a command.

## 1. Install Python

You need Python 3.10 or newer.
- **Windows**: install from https://www.python.org/downloads/. During
  install, check the box "Add Python to PATH".
- **Mac/Linux**: usually already installed. Check with `python3 --version`.

## 2. Install git

- **Windows**: install from https://git-scm.com/download/win.
- **Mac**: `xcode-select --install` (you'll get git as part of the dev
  command-line tools).
- **Linux**: `sudo apt install git` or your distro's equivalent.

## 3. Tell git who you are

Once, on each machine:

```bash
git config --global user.name "Your Name"
git config --global user.email "<your GitHub email>"
```

Use the email associated with your GitHub account.

## 4. Clone the repo

Pick a folder where you keep your projects, then:

```bash
git clone https://github.com/JanDaBaboon/CFRTP-SPIF-EVALUATION-TOOL.git
cd CFRTP-SPIF-EVALUATION-TOOL
```

If you do not want to use git on the test PC, open the same GitHub page in
a browser, choose **Code > Download ZIP**, unzip it, and open a terminal
inside the unzipped `CFRTP-SPIF-EVALUATION-TOOL` folder. The Python commands
below are the same either way.

## 5. Install Python dependencies

```bash
# macOS/Linux
python3 -m pip install -r requirements.txt

# Windows
py -3 -m pip install -r requirements.txt
```

To also run the automated tests, install pytest the same way:
`python3 -m pip install pytest` (then `python3 -m pytest -q` from the
project root should report all tests passing).

## 6. Smoke test

Generate fake test data and run the pipeline on it, just to confirm
everything is wired up (remember: `py -3` instead of `python3` on
Windows):

```bash
python3 pipeline/generate_test_data.py
python3 pipeline/spif_evaluator.py \
    pipeline/test_data/cad_bump.stl \
    pipeline/test_data/scan_simulated.ply \
    -o results/smoke_test --run-id smoke_test
```

Do **not** pass `--flip-cad-z` here — the synthetic test data already
uses the physical-part convention. Real lab CAD files DO need the flag
(see step 7).

If you see `Done — outputs in results/smoke_test/` and the folder
contains a JSON, PNG figures, and a `*_viewer.html`, the install is good.

You can delete the `results/smoke_test/` folder afterward.

## 7. Get the actual scan data

Scan files are not in the repo (too big for git). Get them from your
lab drive and put them in `data/scans/` and `data/cad/` locally.

## Done

From here on, normal usage is just:

```bash
cd CFRTP-SPIF-EVALUATION-TOOL
git pull                    # get latest changes
python3 pipeline/spif_evaluator.py data/cad/<cad>.stl data/scans/<scan>.ply \
    -o results/<run-folder> --run-id <run-id> --flip-cad-z
```

`--flip-cad-z` is required for all of our real lab CAD files (they
describe the mold cavity, not the physical part).

**Where outputs appear.** Everything goes into the folder you gave with
`-o` (one folder per run, named `results/YYYY-MM-DD_<description>/` by
convention).

**What to look at first.** Open `<run-id>_viewer.html` in a browser —
it shows the aligned scan and CAD interactively. If a result looks
wrong, check `<run-id>_alignment_check.png` next: if the scan dots in
the bottom row do not sit on the CAD outline, the alignment failed (see
`docs/OPERATION_MANUAL.md` for what to do).

For the desktop app instead of the command line, see
`docs/OPERATION_MANUAL.md` (running) and `Product/README.md`
(running from source and building the packaged app).
