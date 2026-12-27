# Plan

## The question

A patient's ejection fraction (EF) was 60 and is now 52. Did the heart weaken, or is that measurement noise?

Tidemark answers **drop**, **no drop** or **can't tell**, with a cap on how often it is wrong.

## Steps

| # | Step | Where it runs | Needs | Status |
|---|---|---|---|---|
| 1 | Decision engine, simulator, tests | Laptop | Nothing | Done |
| 2 | Count usable repeat scans in MIMIC-IV-Echo | Laptop | MIMIC access (two CSV files, no video) | Loader written, not yet run on real files |
| 3 | Run the public EchoNet model on EchoNet-Dynamic to check it is set up correctly | Google Colab GPU | EchoNet-Dynamic access | Notebook runs in Colab with the real weights in demo mode. Accuracy not checked yet: needs the dataset |
| 4 | Run the same model, and others, on repeat scans | Google Colab GPU, if the data rules allow it | EchoRisk or MIMIC access | Not started |
| 5 | Report the smallest fall each model can be trusted to detect | Laptop | Step 4 | Not started |
| 6 | Small demo page using simulated numbers only | Laptop | Step 5 | Not started |

**Step 2 decides the project.** If too few patients have repeat scans measured the same way, the choices are EchoRisk alone, or reporting measurement noise without a claim about detecting real falls.

## Getting the data

Each of these has to be done by the person who will use the data. Access is personal and cannot be shared.

**MIMIC-IV-Echo** ([page](https://physionet.org/content/mimic-iv-echo/1.0.1/))
1. Create a PhysioNet account and apply to become a credentialed user.
2. Complete the "CITI Data or Specimens Only Research" training and submit the certificate.
3. Sign the data use agreement for the project.
4. Download only `structured_measurement.csv` and `echo-study-list.csv` first, into `data/`.
5. Run `python -m tidemark.mimic data/structured_measurement.csv data/echo-study-list.csv`. It prints totals only.

**EchoRisk** ([page](https://echorisk-miccai.github.io/dataset.html))
1. Ask the organisers whether new users can still get the data now that the challenge is over.
2. Ask when the embargo on independent publications ends.

**EchoNet-Dynamic** ([page](https://echonet.github.io/dynamic/index.html))
1. Read and accept the research use agreement, then request the data through the Stanford AIMI portal linked there.
2. Put the zip in a private Google Drive and run `notebooks/echonet_check.ipynb` in Colab with `DEMO = False`.

## Rules for the data

- Nothing from any dataset goes on GitHub: no video, no frame, no table, no row. `.gitignore` blocks the usual formats.
- The [MIMIC agreement](https://physionet.org/content/mimic-iv-echo/view-dua/1.0.1/) forbids sharing access with anyone else and requires the data to be kept secure. It does not mention Colab. Ask PhysioNet before uploading any MIMIC file there.
- The EchoNet-Dynamic agreement allows personal, non-commercial research only and forbids passing on copies. Keep any Drive folder private.
- EchoNet's code licence does not allow redistributing its code, and PanEcho, a second public model, has no licence file that we could find. Neither is copied here. Ask the authors before publishing anything that includes their work.
- MIMIC's agreement says that if results are openly shared, the code must be too.

## How the real study will be judged

Decided before seeing any real result, so that it cannot be bent to fit:

- One pair per patient for calibration, and no patient on both sides of a split.
- Main measure: how often stable patients are called a drop, with an interval.
- Second measure: how often falls of 10 or more points are caught, and how often they are wrongly cleared.
- Same-scanner and new-scanner pairs are always reported separately.
- Pairs whose two EF values were measured by different methods are left out of the main result.
- "The models are not good enough" is an acceptable answer and will be published as such.
