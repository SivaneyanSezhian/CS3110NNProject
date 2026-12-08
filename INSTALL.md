# Installation and setup

## Supported setup

These instructions target macOS and Linux (Ubuntu/Debian) with OCaml **5.3.0**,
Dune **3.24 or newer**, and the OPAM package **csv**. Windows users should use
Ubuntu through WSL2 and follow the Linux instructions.

Verified locally on macOS 26.6.2 (Apple Silicon), OCaml 5.3.0, OPAM 2.5.2,
Dune 3.24.2, and csv 2.4: the build, all six test suites, bundled-data run,
and small inference example passed. Linux/WSL2 instructions have not been independently
verified. The program runs locally and needs no external services, API keys,
Python packages, or GPU.

## 1. Install system tools

On macOS, install Apple's command-line tools if needed:

```sh
xcode-select --install
```

If needed, install [Homebrew](https://brew.sh/) and follow its shell setup
instructions. Then install Git and OPAM:

```sh
brew install git opam pkg-config
```

On Ubuntu/Debian (including WSL2):

```sh
sudo apt update
sudo apt install -y git opam build-essential curl m4 pkg-config unzip bubblewrap
```

Internet access is needed to obtain the source, compiler, and packages. After
installation, building, testing, and running the program work offline.

## 2. Obtain the project

From the directory where you keep projects:

```sh
git clone https://github.com/SivaneyanSezhian/CS3110NNProject.git
cd CS3110NNProject
```

Alternatively, extract the submitted ZIP and `cd` into its project root: the
directory containing `dune-project`, `bin/`, `lib/`, `test/`, and `data/`.
**Run all remaining commands from that root.**

## 3. Create a fresh OPAM switch

If OPAM has never been initialized on this machine, run:

```sh
opam init --bare
```

Create a new switch and activate it in the current shell. If the name is already
in use, choose a new name in both commands to ensure a fresh switch.

```sh
opam update
opam switch create cs3110nn-install ocaml-base-compiler.5.3.0
eval "$(opam env --switch=cs3110nn-install --set-switch)"
opam install 'dune>=3.24' csv
```

The compiler supplies the `unix` library; it needs no separate installation.
The tests use the project library and standard assertions, so no separate test
framework is required. Install `csv` explicitly: the generated project OPAM file
does not currently declare this executable dependency.

In each new terminal, activate the switch again with the `eval` command above.
Check the selected tools with:

```sh
ocamlc -version
dune --version
opam list --installed csv
```

## 4. Build and test

```sh
dune build
dune runtest
```

Both commands should finish successfully. Tests cover Tensor, Function,
Autograd, Mlp, Training, and the terminal executable. Dune caches successful
tests; use `dune runtest --force` to rerun and display their results.

## 5. Try the program

The repository includes `data/sample.csv` (10,000 labelled rows); no dataset
download is needed. Run a short regression example:

```sh
dune exec CS3110NNProject -- --data data/sample.csv --split 8000,1000,1000 --learning-rate 0.005 --epochs 1 < /dev/null
```

Expect the selected split and hyperparameters, followed by final training,
validation, and test MSE. EOF from `/dev/null` closes the prediction prompt.
To use interactive prompts instead, omit the options and the redirection:

```sh
dune exec CS3110NNProject -- --epochs 1
```

Press Enter to accept the default training path and approximately 80/10/10 split.
After training, enter another CSV path to predict on it; press Enter to finish.
Use `dune exec CS3110NNProject -- --help` to see all options.

### Small self-contained input and inference example

This creates a three-row dataset in `/tmp` and uses each row in a different split:

```sh
cat > /tmp/cs3110nn-example.csv <<'CSV'
0,0,0,0,0,0,0,0,0,0,0
1,0,0,0,0,0,0,0,0,0,1
2,0,0,0,0,0,0,0,0,0,2
CSV

dune exec CS3110NNProject -- --data /tmp/cs3110nn-example.csv --split 1,1,1 --epochs 1 --predict /tmp/cs3110nn-example.csv < /dev/null
```

Expect the training report, three numbered predictions, and `Prediction MSE`.
This tiny example demonstrates the workflow; one training row is not enough to
learn a useful model.

Training CSVs must have **no header**, ten finite numeric features, and one final
numeric target per row. Prediction CSVs may contain the same ten features alone
or include a final target to obtain MSE. Keep feature order consistent. Blank
lines are ignored. Split counts must be positive and use every data row.
The terminal currently runs regression; the library's BCE support is not exposed
as a classification option.

## Independent installation check and submission contents

Local build/run verification used the existing development switch; it does not
replace the required independent fresh-clone/fresh-switch check.

- Teammate tester: **pending**.
- Tester OS and OCaml version: **pending**.
- Fresh clone, fresh switch, build, tests, and example results: **pending**.

Before submission, have a teammate other than the instructions' author follow
these steps and replace the pending fields with their actual results. The ZIP
must include `INSTALL.md`, `dune-project`, `dune`, `CS3110NNProject.opam`, `bin/`,
`lib/`, `test/`, and `data/sample.csv`. Extract the final ZIP and repeat the
build/test/example commands; that ZIP check is still pending. Build output
(`_build/`) and OPAM switches are not needed in the submission.
