"""Data labels for course-quality coreset evaluation."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Literal
import numpy as np
import pandas as pd
CLASSES = ('E', 'G', 'A')
CUTS = (0.2, 0.4)
PHASES = {'P1': 0.25, 'P2': 0.5, 'P3': 0.75, 'P4': 0.9}

@dataclass(frozen=True)
class EnrollmentSummary:
    source_rows: int
    enrollment_rows: int
    loqv_was_divided_by_sqrt3: bool
    unopened_chapter_policy: str
    minimum_q: float
    maximum_q: float
    chapter_count_min: int
    chapter_count_max: int

@dataclass(frozen=True)
class SplitDecisionThresholds:
    max_timestamp_missing_rate: float
    min_test_courses_per_class: int = 10
    max_dev_ci_half_width: float = 0.005

    def validate(self) -> None:
        if not 0 <= self.max_timestamp_missing_rate <= 1:
            raise ValueError('max_timestamp_missing_rate must be in [0,1]')
        if self.min_test_courses_per_class <= 0:
            raise ValueError('min_test_courses_per_class must be positive')
        if self.max_dev_ci_half_width <= 0:
            raise ValueError('max_dev_ci_half_width must be positive')

def quality_class(q: np.ndarray | pd.Series) -> np.ndarray:
    values = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError('q must be finite and in [0,1]')
    positions = np.searchsorted(np.asarray(CUTS), values, side='right')
    return np.asarray(CLASSES, dtype=object)[positions]

def enrollment_table(chapter_rows: pd.DataFrame, *, learner_col: str='learner_id', course_col: str='course_id', loqv_col: str='euclid_to_111', already_normalized: bool | None=None, unopened_chapter_policy: Literal['included_as_rows', 'excluded_not_open']) -> tuple[pd.DataFrame, EnrollmentSummary]:
    required = {learner_col, course_col, loqv_col}
    missing = sorted(required - set(chapter_rows.columns))
    if missing:
        raise KeyError(f'Missing enrollment construction columns: {missing}')
    if unopened_chapter_policy not in {'included_as_rows', 'excluded_not_open'}:
        raise ValueError('Specify the unopened-chapter policy in the data card')
    values = pd.to_numeric(chapter_rows[loqv_col], errors='coerce').to_numpy(float)
    if not np.all(np.isfinite(values)):
        raise ValueError('Chapter quality contains missing or nonnumeric values')
    divide = bool(values.max(initial=0.0) > 1.0 + 1e-09) if already_normalized is None else not already_normalized
    normalized = values / np.sqrt(3.0) if divide else values
    if np.any(normalized < -1e-09) or np.any(normalized > 1 + 1e-09):
        raise ValueError('Chapter quality is outside [0,1] after normalization')
    grouped = chapter_rows.assign(_loqv=normalized).groupby([learner_col, course_col], sort=True)['_loqv']
    table = grouped.agg(q='mean', n_chapters='size').reset_index()
    table['y'] = quality_class(table['q'])
    counts = table['n_chapters'].to_numpy(dtype=int)
    summary = EnrollmentSummary(source_rows=int(len(chapter_rows)), enrollment_rows=int(len(table)), loqv_was_divided_by_sqrt3=divide, unopened_chapter_policy=unopened_chapter_policy, minimum_q=float(table['q'].min()), maximum_q=float(table['q'].max()), chapter_count_min=int(counts.min()), chapter_count_max=int(counts.max()))
    return (table, summary)

def validate_enrollment_table(table: pd.DataFrame, *, learner_col: str='learner_id', course_col: str='course_id') -> dict[str, Any]:
    required = {learner_col, course_col, 'q', 'y', 'n_chapters'}
    missing = sorted(required - set(table.columns))
    if missing:
        raise KeyError(f'Enrollment table is missing columns: {missing}')
    if table.duplicated([learner_col, course_col]).any():
        raise ValueError('Each student-course pair must appear exactly once')
    expected = quality_class(table['q'])
    if not np.array_equal(expected, table['y'].astype(str).to_numpy()):
        raise ValueError('Labels do not match the quality thresholds')
    variation = table.groupby(course_col)['y'].nunique()
    varying_courses = int((variation > 1).sum())
    if varying_courses == 0:
        raise ValueError('No within-course label variation; check the observation unit')
    return {'schema_version': 1, 'unique_enrollment_pairs': True, 'label_formula_matches': True, 'courses': int(variation.size), 'courses_with_label_variation': varying_courses, 'label_counts': table['y'].value_counts().reindex(CLASSES, fill_value=0).to_dict()}

def phase_cutoffs(enroll_time: pd.Series, course_end: pd.Series) -> pd.DataFrame:
    enrolled = pd.to_datetime(pd.Series(enroll_time), errors='coerce').reset_index(drop=True)
    ended = pd.to_datetime(pd.Series(course_end), errors='coerce').reset_index(drop=True)
    if enrolled.isna().any() or ended.isna().any():
        raise ValueError('Enrollment or course-end timestamps are missing or invalid')
    if (ended < enrolled).any():
        raise ValueError('course_end precedes enroll_time')
    return pd.DataFrame({phase: enrolled + (ended - enrolled) * ratio for phase, ratio in PHASES.items()})

def temporal_course_split(courses: pd.DataFrame, *, group_col: str='course_root_id', start_col: str='course_start', fractions: tuple[float, float, float]=(0.7, 0.1, 0.2)) -> pd.Series:
    if not np.isclose(sum(fractions), 1.0) or any((value <= 0 for value in fractions)):
        raise ValueError('Fractions must be positive and sum to 1')
    first = courses.groupby(group_col, as_index=False)[start_col].min()
    first[start_col] = pd.to_datetime(first[start_col], errors='coerce')
    if first[start_col].isna().any():
        raise ValueError('course_start is missing or invalid')
    first = first.sort_values([start_col, group_col], kind='mergesort').reset_index(drop=True)
    count = len(first)
    train_count = int(round(fractions[0] * count))
    dev_count = int(round(fractions[1] * count))
    split = np.full(count, 'test', dtype=object)
    split[:train_count] = 'train'
    split[train_count:train_count + dev_count] = 'dev'
    return pd.Series(split, index=first[group_col].to_numpy(), name='split')

def assert_disjoint_groups(frame: pd.DataFrame, *, group_col: str='course_root_id', split_col: str='split') -> None:
    counts = frame.groupby(group_col)[split_col].nunique()
    bad = counts[counts > 1]
    if not bad.empty:
        raise ValueError(f'{len(bad)} course root occurs in multiple splits')

def temporal_overlap_report(courses: pd.DataFrame, split: pd.Series, *, group_col: str='course_root_id', start_col: str='course_start', end_col: str='course_end') -> dict[str, Any]:
    grouped = courses.groupby(group_col).agg({start_col: 'min', end_col: 'max'})
    grouped[start_col] = pd.to_datetime(grouped[start_col], errors='coerce')
    grouped[end_col] = pd.to_datetime(grouped[end_col], errors='coerce')
    if grouped[[start_col, end_col]].isna().any().any():
        raise ValueError('Course timestamps are missing or invalid')
    first_test_start = grouped.loc[split.index[split == 'test'], start_col].min()
    train_end = grouped.loc[split.index[split == 'train'], end_col]
    overlapping = train_end.index[train_end > first_test_start].tolist()
    return {'first_test_start': first_test_start.isoformat(), 'train_course_count': int(len(train_end)), 'overlap_count': int(len(overlapping)), 'overlap_rate': float(len(overlapping) / len(train_end)), 'overlapping_course_root_ids_private': overlapping}

def choose_split_strategy(diagnostics: dict[str, Any], thresholds: SplitDecisionThresholds) -> dict[str, Any]:
    thresholds.validate()
    class_counts = diagnostics['temporal_test_course_counts_by_class']
    reasons = {'timestamp_missing_rate_ok': float(diagnostics['timestamp_missing_rate']) <= thresholds.max_timestamp_missing_rate, 'timestamp_order_ok': bool(diagnostics['timestamp_order_consistent']), 'test_courses_per_class_ok': min((int(class_counts.get(label, 0)) for label in CLASSES)) >= thresholds.min_test_courses_per_class, 'dev_ci_half_width_ok': float(diagnostics['dev_ci_half_width']) <= thresholds.max_dev_ci_half_width}
    decision = 'TEMPORAL_70_10_20' if all(reasons.values()) else 'SGKF_5_FOLD_X_2'
    return {'schema_version': 1, 'decision': decision, 'reasons': reasons, 'thresholds': asdict(thresholds), 'diagnostics': diagnostics}

def validate_pool_b(snapshots: pd.DataFrame, *, learner_col: str='learner_id', course_col: str='course_id') -> dict[str, Any]:
    required = {learner_col, course_col, 'phase', 'split', 'q', 'y'}
    missing = sorted(required - set(snapshots.columns))
    if missing:
        raise KeyError(f'Training snapshot pool is missing columns: {missing}')
    if set(snapshots['split'].unique()) != {'train'}:
        raise ValueError('The training snapshot pool must contain only training-course enrollments')
    phases = snapshots.groupby([learner_col, course_col])['phase'].agg(lambda values: tuple(sorted(values)))
    expected = tuple(sorted(PHASES))
    invalid = phases[phases != expected]
    if not invalid.empty:
        raise ValueError(f'{len(invalid)} enrollment does not have exactly P1-P4')
    stable_labels = snapshots.groupby([learner_col, course_col])['y'].nunique()
    if (stable_labels != 1).any():
        raise ValueError('Enrollment labels must remain fixed across P1-P4')
    return {'schema_version': 1, 'enrollments': int(len(phases)), 'rows': int(len(snapshots)), 'phases': list(PHASES), 'strata': int(snapshots.groupby(['phase', 'y']).ngroups)}
