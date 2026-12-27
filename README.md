<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="images/banner-still.webp">
  <img src="images/banner.webp" width="100%" alt="Ironheart. Is the drop between two heart scans real, or just noise? A beating heart on ultrasound, next to a wave showing how full its main chamber is. The wave falls less far on the second scan, EF 52, than on the first, EF 60.">
</picture>

<p align="center">
  <a href="https://github.com/iamZaheer01/ironheart/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamZaheer01/ironheart/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://colab.research.google.com/github/iamZaheer01/ironheart/blob/main/notebooks/echonet_check.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1f78b8"></a>
</p>

<p align="center">
  <a href="https://iamzaheer01.github.io/ironheart/">Live demo</a> &nbsp;&nbsp; <a href="#what-i-found">What I found</a> &nbsp;&nbsp; <a href="#first-test-on-real-scans">Real scans</a> &nbsp;&nbsp; <a href="#try-it">Try it</a> &nbsp;&nbsp; <a href="#where-it-stands">Where it stands</a> &nbsp;&nbsp; <a href="docs/PLAN.md">The plan</a>
</p>

A heart scan gives a number called ejection fraction (EF): the share of blood the heart pumps out with each beat. Some cancer drugs weaken the heart, so patients are scanned again and again, and a fall in EF can pause their treatment.

Many AI models estimate EF from one scan. **Ironheart compares two scans of the same patient** and answers **drop**, **no drop** or **can't tell**, with a cap on how often it is wrong.

> [!NOTE]
> **Early research, not a medical device.** The decision engine works and is tested on simulated patients. The AI model has had [one test on real scans](#first-test-on-real-scans), and Ironheart has not been tested on real patients scanned twice. Every other result below is simulated.

## Seeing the heart pump

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="images/views-still.webp">
  <img src="images/views.webp" width="100%" alt="Three pictures side by side. A chest X-ray with the heart outlined. An ultrasound of the four chambers of a beating heart. An ultrasound cut across the heart, with the main chamber squeezing.">
</picture>

An X-ray is a single still picture, so it cannot show how well the heart pumps. Ultrasound can, so Ironheart works with ultrasound and does not use X-rays.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="images/wall-still.webp">
  <img src="images/wall.webp" width="100%" alt="Eight beating hearts on ultrasound, from EF 70 down to EF 15. Blue marks the blood pushed out with each beat, and there is less of it as EF falls.">
</picture>

The white line is the main pumping chamber, and blue shows how far it squeezes with each beat. EF is usually above 50 in a healthy heart.

## Why one number is not enough

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="images/two-scans-still.webp">
  <img src="images/two-scans.webp" width="100%" alt="Two beating hearts drawn in the style of an ultrasound, side by side. The first has an EF of 60 and the second an EF of 52. They look almost the same.">
</picture>

These two hearts are drawn to scale. The solid line is the main pumping chamber, and the dashed line shows how big it was when full. The difference is hard to see, and hard to measure: a fall from 60 to 52 may mean nothing.

## Fewer sick patients told they are fine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/patients-dark.svg">
  <img src="images/patients-light.svg" width="100%" alt="Of 100 stable patients, the 10-point rule calls 3 a drop and 97 no drop. Ironheart calls 4 a drop, 51 can't tell and 45 no drop. Of 100 patients with a big fall, the 10-point rule calls 61 a drop and wrongly clears 39. Ironheart calls 65 a drop, 31 can't tell, and wrongly clears 4.">
</picture>

The simple rule treats any AI-reported fall of 10 points or more as real. It wrongly clears 39 of 100 patients whose hearts got much weaker. Ironheart clears 4, because it says "can't tell" when the scans do not settle the question.

The price is that about half of all patients get no firm answer.

## How it decides

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/cutoffs-dark.svg">
  <img src="images/cutoffs-light.svg" width="100%" alt="Two overlapping curves of the change reported by the AI, one for big falls and one for stable hearts. Below about minus 8 the answer is drop, above about minus 2 it is no drop, and between them it is can't tell.">
</picture>

Ironheart learns two cut-offs from past patients whose change was also read by a human. One is set so that at most 5% of stable patients are called a drop. The other is set so that at most 10% of patients with a big fall are cleared. Where the two groups overlap, it says so.

<details>
<summary><b>What the caps do and do not promise</b></summary>
<br>

The method is label-conditional conformal prediction. It assumes nothing about the shape of the noise.

- New patients must resemble the patients used to set the cut-offs.
- The caps hold on average over calibration sets, not for every single one.
- Falls between 5 and 10 points carry no promise.
- Same-scanner and new-scanner pairs get separate cut-offs.
- If a group has too few patients to support a promise, Ironheart will not give that answer for it.

</details>

## What I found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/detection-dark.svg">
  <img src="images/detection-light.svg" width="100%" alt="Chance of the answer drop by size of the real fall. On the same scanner Ironheart is above the 10-point rule at every size. On a new scanner it is below it, because it demands more evidence.">
</picture>

**A new scanner can fake a drop.** After a scanner change, the simple rule raises a false alarm for 6.1% of stable patients. Ironheart asks for more evidence and stays at 4.0%, but it also catches fewer real falls there. If it ignores the scanner, false alarms rise to 7.9%, above its 5% cap.

**Noise has to be measured across visits.** Two clips from one visit suggest that falls of 7.8 points can be trusted. Two separate visits give 18.1 points, because each visit adds noise that both of its clips share.

**It needs a few hundred patients.** With 50 past patients the answer is "can't tell" 93% of the time. With 300 it is 49%, and with 1,000 it is 38%.

<details>
<summary><b>All the numbers</b></summary>
<br>

| | 10-point rule | Ironheart |
|---|---:|---:|
| Stable patients called a drop, same scanner | 2.0% | 4.4% |
| Stable patients called a drop, new scanner | 6.1% | 4.0% |
| Falls of 10+ points caught | 61.5% | 65.1% |
| Falls of 10+ points wrongly cleared | 38.5% | 3.6% |
| Answered "can't tell", all patients | 0% | 48.9% |

Averages over 300 simulated studies, each with 300 past patients and 2,000 new ones. Some settings come from published studies and others are assumptions, all listed in [`simulate.py`](ironheart/simulate.py). `studies/simulation.py` also shows what happens when the assumptions are wrong.

</details>

## First test on real scans

I ran the public EchoNet model on CAMUS: 500 real patients from a French hospital it was not trained on.

| | Result |
|---|---:|
| Average error against the hospital's EF | 11.3 points |
| How far it reads too high, on average | 10.4 points |
| The same, for weak hearts (EF under 40) | 15.7 points |
| Average error the model's authors report on their own hospital's scans | 4.1 points |

**The raw readings cannot be trusted here.** Guessing the average EF for everyone would be off by 9.5 points, less than the model.

**Not all of that is the model's fault.** The hospital measured EF from two views and the model sees one. EF worked out from a human tracing of that one view is already 5.8 points above the hospital's figure, and against it the model is off by 7.5 points. I added this check after seeing the first result.

**Ironheart stayed within its limits, but mostly by holding back.** Each CAMUS patient has one visit, so I paired different patients at random, as if they were two scans of one person.

| | 10-point rule | Ironheart | Cap |
|---|---:|---:|---:|
| Stable pairs called a drop | 12.4% | 3.9% | 5% |
| Big falls wrongly cleared | 50.0% | 8.6% | 10% |
| Big falls caught | 50.0% | 23.3% | |
| Answered "can't tell" | 0% | 53.8% | |

<details>
<summary><b>What this test cannot show</b></summary>
<br>

- It is a rehearsal, not proof. Two people differ in ways that two scans of one person do not.
- Staying within the caps is what the method is built to do when new pairs resemble past ones, as they do here.
- CAMUS videos cover half a beat. I played them forwards and then backwards to make whole beats, which the model never saw in training. Two other ways of preparing the videos gave errors of 10.9 and 11.7 points.
- The main way of preparing them was fixed before I saw any result.

</details>

## Try it

**[Open the demo](https://iamzaheer01.github.io/ironheart/)** to set two scan results and see what Ironheart says, using simulated patients. Or run it yourself:

```bash
pip install -e ".[dev]"
```

```python
from ironheart import ChangeDetector
from ironheart.simulate import simulate_pairs

past = simulate_pairs(500, seed=1)  # one pair of scans per patient
detector = ChangeDetector().fit(past["ef_pred_change"], past["ef_true_change"], past["scanner_group"])

detector.decide([-14, -5, 6], ["same scanner"] * 3)
# ['drop', "can't tell", 'no drop']
```

| To do this | Run |
|---|---|
| Run the tests (add `,models` to the install to include the video code) | `pytest` |
| Rebuild every number | `python studies/simulation.py` |
| Redraw the charts (needs Windows, for the font) | `python studies/figures.py` |
| Redraw the scans and the X-ray (same, plus `,models`) | `python studies/heart.py` |
| Rebuild the demo page's patients and hearts (needs `,models`) | `python studies/demo.py` |
| Repeat the CAMUS test (needs the dataset, the weights and `,models`) | see the top of `studies/camus_check.py` |
| Check the public EchoNet model in Google Colab | [`notebooks/echonet_check.ipynb`](notebooks/echonet_check.ipynb) |

The notebook compares the published model's error with the paper's 4.1 points. It starts in a demo mode with cartoon videos, so it runs without the dataset. After changing `ironheart/echonet.py`, rebuild it with `python notebooks/build.py`.

## Where it stands

- [x] Decision engine, tested on simulated patients
- [x] Public heart model running in Colab
- [x] Demo page, using simulated patients
- [x] That model tested on 500 real patients from another hospital

### Future work, needs restricted data

Ironheart has not been tested on real patients scanned twice. These steps need datasets that are only released on request:

- Confirm the model's published accuracy on its own dataset
- Count usable repeat scans in MIMIC-IV-Echo
- Run on real repeat scans and report the smallest fall each model can be trusted to detect

[The plan](docs/PLAN.md) covers how to get each dataset and how the real study will be judged, decided before seeing any real result. No patient data is stored here, and every picture on this page is drawn by computer.

## Sources

- Repeat-scan noise and the clinic's average EF: [Dowsing et al., 2026](https://doi.org/10.1093/ehjimp/qyag142)
- AI models overestimating low EF: [Kabra et al., 2026](https://doi.org/10.1016/j.jacadv.2026.103333)
- Change between visits as an open question: [EchoRisk, 2026](https://arxiv.org/abs/2607.01039)
- The real scans: CAMUS, Leclerc et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography", IEEE Transactions on Medical Imaging, vol. 38, no. 9, pp. 2198-2210, 2019, [doi:10.1109/TMI.2019.2900516](https://doi.org/10.1109/TMI.2019.2900516)
- The model being checked: [Ouyang et al., 2020](https://doi.org/10.1038/s41586-020-2145-8). Its weights belong to the authors and are downloaded from [their release page](https://github.com/echonet/dynamic/releases), not stored here.

## Licence

The code and pictures here are under the [MIT licence](LICENSE). The EchoNet model, its weights and every dataset named above belong to their authors and keep their own terms.
