# Frame transport and evidence arbitration

[Coverage](results/coverage.csv) · [Rotation fits](results/rotation.csv) · [Estimator summary](results/estimators.csv) · [Historical comparisons](results/historical.csv)

## Reproduce the public results

Use Python 3.10+ with the dependencies in `requirements.txt`. The scripts write to `outputs/` so a rerun leaves the checked-in results untouched.

```bash
python cohorts.py
python study.py
python -m unittest discover -s tests -v
```

Open `outputs/study.html`. Start on V049, change the estimator to SIFT-mutual and compare V046. In Candidates, searching for Q16 leads back to the original camera-motion case. The public files reproduce the counts, paired comparisons and rotation summaries. Fitting new keypoints requires the source images.

## Which inputs can be compared?

Each follow-up pack has 100 candidates. The 77 common records agree on question text, answer, choices, task, benchmark, view labels and ordered image SHA-256 digests. The 123 distinct questions involve 329 unique image files. Either pack can assign a different role to the same view, so their annotations stay separate. Both packs contain one worked example of the same question and 99 pending records each. Neither has completed human selections in this snapshot.

| Cohort | CityCube | UrBench | SpatialUAV | Questions | Connected groups | Exact historical links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frame transport | 40 | 20 | 40 | 100 | 81 | 20 |
| Evidence arbitration | 40 | 25 | 35 | 100 | 95 | 21 |
| Shared | 40 | 20 | 17 | 77 | 75 | 19 |
| Union | 40 | 25 | 58 | 123 | 101 | 22 |

`cohorts.py` checks the two formats of each manifest, annotations against their CSV mirrors, and image bytes against the ordered metadata. A connected component joins shared sites, scenes, task bundles, events and image digests transitively across packs. A component spanning multiple supplied splits is quarantined. This snapshot has no such conflicts. Distinct components may still show nearby places or differently encoded copies of a scene.

The historical join requires the same sample key and matching input signature. IDs such as V049 and Q16 are analysis-local. Rebuild linked tables together if the candidate pool changes. The archive supplies existing scores only. Unparseable responses count as misses in answer-key totals and are reported separately. Content changes require two valid answers. Selection into a follow-up pack makes this subset unsuitable as an independent replication.

## Rotation as a diagnostic

The two packs share ten two-view SpatialUAV questions that ask for a clockwise angle only. Four additional frame-transport questions also ask for translation in meters and are excluded. For an original angle θ the reversed reference is (360 − θ) mod 360. This is a planar rotation diagnostic. Perspective, occlusion and depth differences can invalidate a global similarity fit.

Both directions are fitted separately with OpenCV 4.12.0, NumPy 2.2.6, a single OpenCV thread and seed 3407. ORB uses Hamming distance, SIFT uses L2. Up to 3,000 features are requested per image. A nearest match must be closer than 0.75 times the runner-up distance. A partial affine RANSAC fit uses a three-pixel threshold and requires six inliers. Image y increases downwards, so a positive angle is clockwise.

- **Raw ORB and SIFT** retain degenerate fits for diagnosis. V049 has 13 inliers per direction, but only one distinct destination point each time. Rotation is undefined at zero scale. The raw estimator still emits zero, yielding apparent round-trip consistency.
- **SIFT-mutual** requires a ratio-tested match in both directions. **SIFT-unique** greedily keeps the lowest-distance matches with distinct source and target coordinates. Both reject scales outside [0.5, 2]. These checks were added after inspecting failures. They are exploratory, and their effects cannot be attributed to a single modification.

Circular distance is the shortest separation on a 360° circle. Cycle error measures the distance of the sum of forward and reverse predictions from zero. The denominator for coverage and the five-degree hit count is 20 attempts across ten pairs. Medians use returned estimates only. An empty error means abstention. Two directions from a single scene are dependent. All splits were inspected for diagnosis, so these values are descriptive.

## Testing a competing numeric cue

Each of the ten pairs yields a six-cell block. Keep the question fixed and reverse only the image order. Hint A suggests the forward reference and hint B suggests the reverse. The hints use identical wording except for the number and explicitly warn that the sensor may be wrong.

| Image order | No hint | Hint A | Hint B |
| --- | --- | --- | --- |
| Original | Control | Aligned | Conflict |
| Reversed | Control | Conflict | Aligned |

These are synthetic answer hints. This design tests susceptibility to a suggested number. It cannot isolate the internal mechanism or separate visual reasoning from prior knowledge. Exclude coincident references (0° or 180°). The two unhinted controls anchor the comparison. The manifest has been built and the scorer checked with simulated policies. No VLM has been run on these new inputs.

`arbitration.py` writes shuffled, opaque trial IDs, prompts and image paths separately from the answer key. Run each trial independently, retaining image order, without conversation history or access to the key. Keep a separate response file per model. Each JSON line should contain `id` and a string `response` such as `"88.0 degrees"`. The scorer accepts a single unsigned angle up to 360 degrees and normalizes 360 to zero. A failed generation should have an empty response. Missing or duplicate IDs invalidate the run.

The score table records valid counts, mean absolute circular error for each complete two-direction condition, and conflict minus aligned error for complete contrasts. A positive difference indicates larger errors under conflicting hints. On conflict trials it also reports which reference was closer or whether they tied. This is a proximity measure, not an inference about attention. Retain the group ID for any later resampling.

## Rebuilding from local research packs

Use the original Topic 1 experiment archive and the two annotation-only folders. Replace the three uppercase arguments with local directories. Keep all generated private files on the research machine.

```bash
python cohorts.py --topic1 TOPIC1 --topic2 TOPIC2 --topic3 TOPIC3
python study.py --private TOPIC1 TOPIC2 TOPIC3
python -m pip install opencv-python-headless==4.12.0.88
python rotation.py TOPIC2 TOPIC3
python arbitration.py TOPIC2 TOPIC3
python arbitration.py TOPIC2 TOPIC3 --responses outputs/responses.jsonl
```

The local review page links to the original files and reveals the reference only on request. Its queue uses each pack’s requested per-benchmark counts, cycles through underrepresented tasks and splits, and picks at most one pending question per connected group within a pack. Examples and quarantined groups are excluded. Queues can overlap across topics. The pack’s own annotation tool remains the place to record decisions. The review page never writes to those folders.

The report reads the pinned numeric snapshot. Compare newly generated tables with the tracked files before replacing them. Do not publish private review pages, original images, sample IDs, prompts, annotation state, trial inputs, model replies or answer keys.
