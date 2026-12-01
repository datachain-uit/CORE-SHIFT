# Data card for early course-quality prediction

This study evaluates retrospective early-window prediction on previously unseen
course families. Labels describe operational quality inferred from behavior;
they are not independent expert ratings of teaching quality.

## Source and cohort

The source is [MOOCCubeX](https://github.com/THU-KEG/MOOCCubeX), described by Yu et al.,
"MOOCCubeX: A Large Knowledge-centered Repository for Adaptive Learning in MOOCs,"
CIKM, pp. 4643-4652. The derived enrollment-level dataset is not publicly released.
Source access and intermediate event mappings are required to reconstruct it.

The labeled cohort has 178,598 student-course enrollments, 1,808 course runs and
1,740 course families. It represents about 1.71% of the 10,455,017 temporally
eligible source pairs. Unlabeled pairs are excluded rather than assigned class A.

| Split | Families | Course runs | Enrollments | E | G | A | Snapshot rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,219 | 1,278 | 131,906 | 522 | 36,006 | 95,378 | 527,624 |
| Dev | 173 | 179 | 22,717 | 263 | 6,606 | 15,848 | 90,868 |
| Test | 348 | 351 | 23,975 | 263 | 4,225 | 19,487 | 95,900 |

Each enrollment has four snapshots with one fixed label. Snapshot rows are not
independent students. FullTrain-B uses all 527,624 early-window training rows.

## Labels

Available chapter indices are COELO (engagement), AFELO (affect) and ACELO
(cognitive activity). COELO averages available TS/RV/AV/IF components and requires
at least two components. AFELO combines visits and comment sentiment, without a
rating component. ACELO aggregates correctly answered catalog exercises with
attempt-dependent weights bounded below by 0.1.

For available indices I and weights w=(1, alpha, 1), the chapter score is
`sqrt(sum_available(w * (1-I)^2) / sum_available(w))`. Missing components contribute
to neither sum. Valid zeros are included. An enrollment's q is the mean of its
available chapter scores. The primary target uses alpha=1.

| Label | Score interval |
|---|---|
| E | q < 0.2 |
| G | 0.2 <= q < 0.4 |
| A | q >= 0.4 |

The P95 normalization references for constructing labels were computed on the
source population before cohort filtering and splitting. They include later dev
and test enrollments. This label-construction scope differs from feature
preprocessing, which uses training data only.

## Observation points and features

P1/P2/P3/P4 use 25%/50%/75%/90% of the enrollment's observed course window:
`cutoff = enroll_time + fraction * (course_end - enroll_time)`. Enrollment time
is the start of its enrollment day; course end is the end of the last day with
observed course activity. The endpoint is retrospective and is not a scheduled
course completion date known at deployment.

Events fall in the closed interval [enroll_time, cutoff]. Video and comment
records use event_time; exercises use submit_time. Video segments are retained
in full if their start is in the window, including a tail beyond cutoff. Video
timestamps use the original UTC-naive convention without an automatic local
timezone conversion. Exercise context IDs retain their entire context arrays.
Comments are deduplicated by identity and course rather than by equal text;
empty comments are retained.

The raw representation has 85 features: 24 video, 23 exercise, 23 comment and
15 static features. Before training-only feature screening, the learner view has
76 features and the selector view has 74, excluding gender and phase fraction.
Observation masks, identifiers, targets and split metadata are excluded from X.
Hour features use sine/cosine encoding. Gender is one-hot encoded for LR, using
the complete training pool to define frequent categories; missing and other
categories have separate columns.

Feature screening excludes unapproved columns with absolute Spearman correlation
at least 0.5 with q in any training observation point. The train-only transformation
applies log1p to specified nonnegative columns, centers by training median and
scales by training IQR. A near-zero IQR becomes 1. Missing normalized values become
0 (the training median); no missingness indicators are included in X. Static
statistics use one row per training enrollment. Evaluation splits only transform.

An absent behavioral group is NULL before preprocessing, including catalog counts
joined within that group. Standard deviations may also be missing for one event.
The shares with no valid event in any behavioral group are:

| Split | P1 | P4 |
|---|---:|---:|
| Train | 34.35% | 9.65% |
| Dev | 45.25% | 16.53% |
| Test | 58.81% | 46.65% |

## Course-family split

Families are connected components of a video-content similarity graph. Courses
with at least five ccid values can merge at Jaccard similarity at least 0.9.
The latest-opening 20% of families, rounded up, form test. Dev samples 10% of the
remaining families using seed 42, stratified by family-size quartile and E-class
presence. The rest form train. This yields 1,219/173/348 families.

Families, course runs and enrollments are disjoint across splits; a student can
appear through different courses. The split is fixed across selector seeds.
Of 1,219 training families, 924 remain active after the first test family opens.
The split therefore does not impose complete temporal precedence of training
activity over test activity.

Across all 351 test course runs, the largest run contains 17.78% of the 23,975
test enrollments. The effective course-run count is 21.63, computed as
`1 / sum(s_c ** 2)`, where `s_c` is a run's share of all test enrollments.
These concentration statistics use all test runs, rather than only the 109
runs eligible for the course-level error endpoint. Exact aggregate values are
in `results/course_run_concentration.json`.

## Reconstruction interfaces and limitations

`core_shift.data.features.build_phase_features` consumes an enrollment-phase
spine, event tables, resource/exercise catalogs and profile mappings. Synthetic
examples in `tests/test_features.py` define their columns and timestamp types.
Sentiment scores are prepared inputs; source sentiment caches are not distributed.
`core_shift.data.preparation.chapter_quality` computes the available-component
distance; `core_shift.data.labels.enrollment_table` aggregates chapter scores.
Pass `already_normalized=True` when aggregating the normalized distances returned
by `chapter_quality`.
`core_shift.data.family_split` implements grouping and assignment.

The `features` and `prepare` commands build feature tables and numeric archives
from locally reconstructed inputs. See the README for the archive schema.
Original events, row-level features and predictions, identifiers, fitted models
and local input paths are not included in this repository.

The experiment uses one dataset and one family split. Label components share
behavioral sources with predictors. Retrospective cutoffs, population-wide label
references, cohort filtering and uneven log coverage constrain deployment
claims. These limitations apply when interpreting the near-constant FullTrain-B
skill on the full test set.
