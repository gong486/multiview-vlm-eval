# ViewProbe | Multi-View Vision-Language Evaluation

ViewProbe follows a spatial question through three stages. Which view changes the answer? Can the same scene be understood from a different camera frame? What happens when a numerical hint contradicts the images?

**One image pair produced a perfect round trip and two wrong rotations.** On V049, SIFT found 13 inliers in each direction. All 13 landed on a single point in the other image. The estimated angles canceled exactly, while both missed the reference by 96.6°.

[Rotation results](results/rotation.csv) · [Follow-up experiments](FOLLOWUP.md) · [Per-question VLM results](results/by_item.csv) · [Reproduce locally](#reproduce-the-analysis)

![The ViewProbe inspector showing a collapsed fit on V049](results/study.png)

## Frame transport and conflicting evidence

The first study measured what happened when a view disappeared. Swapping two views raises a different question. For a clockwise rotation of 90° from image A to B, the reverse direction calls for 270°. A system that always returns zero passes a round-trip check. That made a comparison with the reference essential.

On **10 aerial pairs** the diagnostic compares four image-matching pipelines in both directions. Requiring mutual matches and rejecting implausible scales removed the collapsed fit on V049. The price was substantial. Only four estimates survived in 20 attempts. All four were within 5°, the same number of hits as raw SIFT.

| Pixel-based estimator | Returned / 20 | Within 5° / 20 | Median error on returned estimates |
| --- | ---: | ---: | ---: |
| ORB | 9 | 4 | 5.96° |
| SIFT | 11 | 4 | 85.00° |
| SIFT with mutual matches | 4 | 4 | 1.33° |
| SIFT with unique coordinates | 5 | 4 | 2.61° |

The next test crosses the image order with an aligned, conflicting or absent angle hint. The [trial generator and scorer](arbitration.py) cover 60 inputs. Model inference is pending. The rotation results above come from feature matching.

The [two candidate pools](results/coverage.csv) share 77 questions. After grouping shared locations, bundles and image files, 123 distinct questions fall into 101 groups. Of those questions, 22 match earlier model inputs exactly. Within the 15 that support option shuffling, the 8B model switched answers on eight while its score moved from five correct to six. [Historical subset results](results/historical.csv) reuse archived responses.

## The original 50-question study

![Original-answer match rates after removing one view, with paired differences for each of 11 CityCube questions](results/views.png)

## Which views matter?

While annotating urban scenes, I could usually point to the camera view that showed a particular landmark. A correct multiple-choice answer gave me very little information about whether the model had used that view.

The first experiment masked every view labeled as essential. An input audit exposed a problem with this comparison. **On 38 of 49 questions, masking the essential views produced the same input as masking every image.** Often the question needed both images and there were only two to begin with.

A tighter comparison became possible on 11 CityCube questions containing both essential and distracting views. Each trial removed one image and kept the remaining views in order. The two conditions now shortened the sequence by exactly the same amount.

| Qwen3-VL-Instruct | Original | Distractor removed | Essential view removed | Paired gap | 95% bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B | 72.7% | 72.7% | 45.5% | +27.3 pp | [0.0, 54.5] |
| 8B | 72.7% | 68.2% | 54.5% | +13.6 pp | [−31.8, 54.5] |

The metric counts responses that still match the **original answer key**. Removing an image can change whether the question is answerable at all. The gap subtracts the essential-removal rate from the distractor-removal rate.

The 51 removals cover 13 essential views and 38 distractors. Averaging within each question and role first gives each question equal weight. Both intervals from 10,000 paired bootstrap samples include zero. Just three questions account for the entire positive gap on 2B, so this subset cannot establish a model-size effect.

## Two cases worth inspecting

| Question | What happened |
| --- | --- |
| **Q14 · Landmark localization** | Both models found the view containing two landmarks. Both lost the original answer when that view disappeared, and kept it when a distractor disappeared. |
| **Q16 · Camera motion** | The 8B model missed the original question. It matched the key after either essential view was removed and missed after each of four distractor removals. |

Q16 is why the analysis tracks changes in both directions. Counting only correct-to-incorrect transitions would miss the most interesting behavior in that example.

## Answer consistency under option shuffling

The comparison maps each option letter back to its content before checking whether the answer changed. Some prompts also changed formatting during shuffling, so the experiment cannot isolate position bias.

| Model | Original matches | Matches after shuffling | Same content | Changed content |
| --- | ---: | ---: | ---: | ---: |
| 2B | 24 / 40 | 25 / 40 | 31 / 40 | **9 / 40** |
| 8B | 25 / 40 | 23 / 40 | 27 / 40 | **13 / 40** |

## Data and implementation

The evaluation covers 50 of 100 candidate questions across CityCube (20), UrBench (20), and SpatialUAV (10). The original inputs and 12 intervention types produced **1,264 prediction records**. For each model, 632 records reduce to 493 distinct question–input pairs once equivalent conditions are merged.

My work included selecting and labeling urban multi-view examples, testing the downstream evaluation code, and auditing saved predictions against view order, answer keys, and option mappings. The analysis pipeline adds duplicate-input checks, paired statistics, and a per-question browser.

| Component | Role |
| --- | --- |
| [ingest.py](ingest.py) · [outcomes.csv](data/outcomes.csv) | Validate archived records and export numeric observations with shared input IDs. |
| [analyze.py](analyze.py) · [summary.csv](results/summary.csv) | Match conditions within questions, estimate intervals, and align the two models. |
| [figure.py](figure.py) · [explore.py](explore.py) | Generate the figure and [offline browser template](explorer.html). |
| [matched.py](matched.py) · [tests](tests/test_viewprobe.py) | Design matched interventions and check weighting, remapping, missing pairs, and prompt leakage. |

## Reproduce the analysis

Use Python 3.10+ from the repository root. The bundled numeric records support CPU-only analysis without images or model weights.

```bash
python -m pip install -r requirements.txt
python figure.py
python explore.py
python cohorts.py
python study.py
python -m unittest discover -s tests -v
```

Open `outputs/study.html` for the rotation inspector, evidence design and linked candidate index. [Follow-up methods](FOLLOWUP.md) explain how to regenerate the local image-backed copy.

Open `outputs/explorer.html` and compare Q14 with Q16. For tables alone, run `python analyze.py`. The repository excludes source images, question text, annotation instructions, and raw responses.

<details>
<summary>Follow-up design · Separating visual content from sequence length</summary>

Removing a view shortens the sequence. A gray placeholder preserves its position. Among nine questions with one essential image, 8B matched the original key on five after removal and three after replacement.

The next experiment pairs both interventions for each role. Its validated manifest contains 11 originals, 51 removals, and 51 gray replacements. The new scorer uses the first option token, while the archived runs used free generation. All 113 inputs still need to be evaluated under the same scoring protocol. [Methods and data requirements](METHODS.md) describe the additional files needed.

</details>
