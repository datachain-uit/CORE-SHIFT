"""Methods adapted modern baselines for course-quality coreset evaluation."""
from __future__ import annotations
import importlib
import importlib.util
import json
import math
import time
from importlib import metadata
from pathlib import Path
from typing import Any
import numpy as np
from ..base import BaseSelector
from ..contracts import exact_budget_size, validate_exact_selection
from ..controls import allocate_largest_remainder
from ..native.common import prepend_sys_path, verify_locked_repo
from ..result import SelectionResult

def _stable_top(values: np.ndarray, size: int, *, largest: bool) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    primary = -values if largest else values
    return np.lexsort((np.arange(len(values), dtype=np.int64), primary))[:size]

def _verify_installed_goodpoints(expected_commit: str) -> dict[str, str]:
    try:
        distribution = metadata.distribution('goodpoints')
    except metadata.PackageNotFoundError as error:
        raise RuntimeError('The built GoodPoints package is not installed') from error
    direct_url_raw = distribution.read_text('direct_url.json')
    if not direct_url_raw:
        raise RuntimeError('GoodPoints lacks direct_url.json; its runtime source cannot be verified')
    try:
        direct_url = json.loads(direct_url_raw)
    except json.JSONDecodeError as error:
        raise RuntimeError('Invalid GoodPoints direct_url.json') from error
    source_url = str(direct_url.get('url', ''))
    vcs_info = direct_url.get('vcs_info') or {}
    runtime_commit = str(vcs_info.get('commit_id', ''))
    normalized_url = source_url.rstrip('/').removesuffix('.git').lower()
    expected_url = 'https://github.com/microsoft/goodpoints'
    if normalized_url != expected_url:
        raise RuntimeError(f'GoodPoints runtime comes from URL {source_url!r}, instead of {expected_url!r}')
    if runtime_commit != expected_commit:
        raise RuntimeError(f'GoodPoints runtime is at revision {runtime_commit!r}, requires {expected_commit!r}')
    return {'distribution': 'goodpoints', 'version': distribution.version, 'source_url': source_url, 'commit': runtime_commit}

class ModerateDSTabularSelector(BaseSelector):
    method_id = 'b_moderate_ds_adapted'

    def __init__(self, repo_root: Path, seed: int, options: dict[str, Any] | None=None):
        super().__init__(seed)
        self.repo = Path(repo_root) / 'moderate_ds'
        self.options = dict(options or {})

    def select(self, X_train, y_train, budget_ratio, **kwargs):
        del kwargs
        X = np.asarray(X_train, dtype=np.float64)
        y = np.asarray(y_train)
        self.validate_input(X, y, budget_ratio)
        requested = exact_budget_size(len(y), budget_ratio)
        try:
            upstream_commit = verify_locked_repo(self.repo)
        except RuntimeError as error:
            return SelectionResult.failure(self.method_id, 'blocked', requested, str(error))
        started = time.perf_counter()
        distances = np.empty(len(y), dtype=np.float64)
        for label in np.unique(y):
            positions = np.flatnonzero(y == label)
            center = np.median(X[positions], axis=0)
            distances[positions] = np.linalg.norm(X[positions] - center, axis=1)
        ordered = np.lexsort((np.arange(len(y), dtype=np.int64), distances))
        low = (len(y) - requested) // 2
        indices = validate_exact_selection(ordered[low:low + requested], len(y), requested)
        elapsed = time.perf_counter() - started
        return SelectionResult(indices=indices, weights=np.ones(requested, dtype=np.float64), requested_rows=requested, realized_rows=requested, budget_mode='exact_total', method_id=self.method_id, diagnostics={'adapted': True, 'native_equivalent': False, 'upstream_repo': 'https://github.com/tmllab/2023_ICLR_Moderate-DS.git', 'upstream_commit': upstream_commit, 'upstream_functions': ['get_median', 'get_distance', 'get_prune_idx'], 'declared_patches': ['Normalized tabular selector features replace deep image embeddings', 'Central-window rounding enforces the exact budget and breaks ties by row index'], 'score': 'euclidean_distance_to_class_coordinate_median'}, timings={'select': elapsed, 'total': elapsed})

class CCSOOFXGBSelector(BaseSelector):
    method_id = 'b_ccs_oof_xgb_adapted'

    def __init__(self, repo_root: Path, seed: int, options: dict[str, Any] | None=None):
        super().__init__(seed)
        self.repo = Path(repo_root) / 'ccs'
        self.options = dict(options or {})

    def select(self, X_train, y_train, budget_ratio, **kwargs):
        del kwargs
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train)
        self.validate_input(X, y, budget_ratio)
        requested = exact_budget_size(len(y), budget_ratio)
        try:
            upstream_commit = verify_locked_repo(self.repo)
        except RuntimeError as error:
            return SelectionResult.failure(self.method_id, 'blocked', requested, str(error))
        if importlib.util.find_spec('xgboost') is None:
            return SelectionResult.failure(self.method_id, 'blocked', requested, 'Adapted CCS requires OOF XGBoost; xgboost is missing')
        if importlib.util.find_spec('torch') is None:
            return SelectionResult.failure(self.method_id, 'blocked', requested, 'Upstream CCS stratified_sampling requires torch; NumPy is not substituted')
        started = time.perf_counter()
        try:
            scores, fold_count = self._oof_el2n(X, y)
            indices = self._upstream_stratified(scores, requested)
            indices = validate_exact_selection(indices, len(y), requested)
        except Exception as error:
            return SelectionResult.failure(self.method_id, 'failed', requested, f'Adapted CCS failed: {error!r}')
        elapsed = time.perf_counter() - started
        return SelectionResult(indices=indices, weights=np.ones(requested, dtype=np.float64), requested_rows=requested, realized_rows=requested, budget_mode='exact_total', method_id=self.method_id, diagnostics={'adapted': True, 'native_equivalent': False, 'upstream_repo': 'https://github.com/haizhongzheng/Coverage-centric-coreset-selection.git', 'upstream_commit': upstream_commit, 'upstream_function': 'CoresetSelection.stratified_sampling', 'declared_patches': ['OOF XGBoost probabilities replace image training dynamics', 'EL2N is computed on the multiclass training labels'], 'difficulty_score': 'OOF_XGBoost_EL2N', 'oof_folds': fold_count, 'device': str(self.options.get('device', 'cpu')), 'score_min': float(scores.min()), 'score_max': float(scores.max())}, timings={'select': elapsed, 'total': elapsed})

    def _oof_el2n(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
        encoded = LabelEncoder().fit_transform(y)
        class_counts = np.bincount(encoded)
        folds = min(int(self.options.get('oof_folds', 5)), int(class_counts.min()))
        if folds < 2:
            raise ValueError('Each class needs at least two rows for out-of-fold prediction')
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.seed)
        probabilities = np.empty((len(y), len(class_counts)), dtype=np.float64)
        params = {'n_estimators': int(self.options.get('n_estimators', 200)), 'max_depth': int(self.options.get('max_depth', 6)), 'learning_rate': float(self.options.get('learning_rate', 0.1)), 'subsample': float(self.options.get('subsample', 0.8)), 'colsample_bytree': float(self.options.get('colsample_bytree', 0.8)), 'tree_method': 'hist', 'device': str(self.options.get('device', 'cpu')), 'eval_metric': 'mlogloss', 'n_jobs': int(self.options.get('n_jobs', -1))}
        for fold, (fit_idx, hold_idx) in enumerate(splitter.split(X, encoded)):
            model = XGBClassifier(**params, random_state=self.seed + fold)
            model.fit(X[fit_idx], encoded[fit_idx])
            probabilities[hold_idx] = model.predict_proba(X[hold_idx])
        one_hot = np.eye(len(class_counts), dtype=np.float64)[encoded]
        return (np.linalg.norm(probabilities - one_hot, axis=1), folds)

    def _upstream_stratified(self, scores: np.ndarray, requested: int) -> np.ndarray:
        import torch
        source = self.repo / 'core' / 'data' / 'Coreset.py'
        spec = importlib.util.spec_from_file_location('ccs_upstream_coreset', source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f'Cannot load CCS source: {source}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(self.seed)
        selected, _ = module.CoresetSelection.stratified_sampling({'el2n': torch.as_tensor(scores, dtype=torch.float64)}, 'el2n', requested)
        return np.asarray(selected, dtype=np.int64)

class DataOOBOfficialSelector(BaseSelector):
    method_id = 'b_dataoob_official'

    def __init__(self, repo_root: Path, seed: int, options: dict[str, Any] | None=None):
        super().__init__(seed)
        self.repo = Path(repo_root) / 'dataoob'
        self.options = dict(options or {})

    def select(self, X_train, y_train, budget_ratio, **kwargs):
        del kwargs
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train)
        self.validate_input(X, y, budget_ratio)
        requested = exact_budget_size(len(y), budget_ratio)
        try:
            upstream_commit = verify_locked_repo(self.repo)
        except RuntimeError as error:
            return SelectionResult.failure(self.method_id, 'blocked', requested, str(error))
        started = time.perf_counter()
        try:
            cls = self._load_upstream_class()
            model = cls(n_estimators=int(self.options.get('n_trees', 200)), n_jobs=int(self.options.get('n_jobs', -1)), random_state=self.seed, max_depth=self.options.get('max_depth'))
            model.fit(X, y)
            values = model.evaluate_oob_accuracy(X, y).to_numpy(dtype=np.float64)
            if values.shape != (len(y),) or not np.all(np.isfinite(values)):
                raise RuntimeError('Data-OOB did not return finite values for every row')
            indices = validate_exact_selection(_stable_top(values, requested, largest=True), len(y), requested)
        except Exception as error:
            return SelectionResult.failure(self.method_id, 'failed', requested, f'Data-OOB upstream failed: {error!r}')
        elapsed = time.perf_counter() - started
        return SelectionResult(indices=indices, weights=np.ones(requested, dtype=np.float64), requested_rows=requested, realized_rows=requested, budget_mode='exact_total', method_id=self.method_id, diagnostics={'adapted': True, 'native_equivalent': False, 'value_estimator_equivalent': True, 'upstream_repo': 'https://github.com/ykwon0407/dataoob.git', 'upstream_commit': upstream_commit, 'upstream_class': 'RandomForestClassifierDV', 'compatibility_patch': 'temporary sklearn.utils.fixes.delayed=joblib.delayed for sklearn>=1.6', 'declared_adaptation': 'Upstream returns data values; stable top-k converts them to an exact-budget subset', 'selection_rule': 'highest_OOB_value', 'n_trees': int(self.options.get('n_trees', 200)), 'value_min': float(values.min()), 'value_max': float(values.max())}, timings={'select': elapsed, 'total': elapsed})

    def _load_upstream_class(self):
        from joblib import delayed
        import sklearn.utils.fixes as fixes
        source = self.repo / 'dataoob' / 'ensemble_DV_core.py'
        if not source.exists():
            raise FileNotFoundError(source)
        had_delayed = hasattr(fixes, 'delayed')
        old_delayed = getattr(fixes, 'delayed', None)
        try:
            fixes.delayed = delayed
            spec = importlib.util.spec_from_file_location('dataoob_upstream_ensemble', source)
            if spec is None or spec.loader is None:
                raise RuntimeError(f'Cannot load Data-OOB source: {source}')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.RandomForestClassifierDV
        finally:
            if had_delayed:
                fixes.delayed = old_delayed
            else:
                delattr(fixes, 'delayed')

class KernelThinningClasswiseSelector(BaseSelector):
    method_id = 'b_kernel_thinning_classwise'

    def __init__(self, repo_root: Path, seed: int, options: dict[str, Any] | None=None):
        super().__init__(seed)
        self.repo = Path(repo_root) / 'goodpoints'
        self.options = dict(options or {})

    def select(self, X_train, y_train, budget_ratio, **kwargs):
        del kwargs
        X = np.asarray(X_train, dtype=np.float64)
        y = np.asarray(y_train)
        self.validate_input(X, y, budget_ratio)
        requested = exact_budget_size(len(y), budget_ratio)
        try:
            upstream_commit = verify_locked_repo(self.repo)
            runtime_source = _verify_installed_goodpoints(upstream_commit)
        except RuntimeError as error:
            return SelectionResult.failure(self.method_id, 'blocked', requested, str(error))
        labels, counts = np.unique(y, return_counts=True)
        try:
            quotas = allocate_largest_remainder(counts, requested, ensure_one=True)
        except Exception as error:
            return SelectionResult.failure(self.method_id, 'budget_infeasible', requested, str(error))
        started = time.perf_counter()
        try:
            kt = importlib.import_module('goodpoints.kt')
            compress = importlib.import_module('goodpoints.compress')
            selected: list[np.ndarray] = []
            class_runs = []
            for position, (label, capacity, quota) in enumerate(zip(labels, counts, quotas)):
                quota = int(quota)
                capacity = int(capacity)
                class_indices = np.flatnonzero(y == label)
                class_rng = np.random.default_rng(self.seed + position)
                if quota == capacity:
                    selected.append(class_indices)
                    class_runs.append({'label': label.item() if isinstance(label, np.generic) else label, 'capacity': capacity, 'quota': quota, 'shards': 0, 'compresspp_candidate_rows': capacity, 'final_prepool_rows': capacity, 'halving_rounds': 0, 'rbf_bandwidth': None})
                    continue
                bandwidth = self._median_bandwidth(X[class_indices], self.seed + position)
                candidate_multiplier = float(self.options.get('candidate_multiplier', 2.0))
                if candidate_multiplier < 1.0:
                    raise ValueError('candidate_multiplier must be at least 1')
                shard_count = max(1, int(math.ceil(4.0 * (candidate_multiplier * quota) ** 2 / capacity)))
                shard_count = min(shard_count, capacity)
                permutation = class_rng.permutation(class_indices)
                candidate_parts: list[np.ndarray] = []
                for shard_index, shard in enumerate(np.array_split(permutation, shard_count)):
                    if len(shard) == 0:
                        continue
                    local = np.asarray(compress.compresspp_kt(X[shard], b'gaussian', k_params=np.asarray([2.0 * bandwidth ** 2], dtype=np.float64), g=int(self.options.get('compresspp_g', 0)), num_bins=1, delta=float(self.options.get('delta', 0.5)), skip_swap=bool(self.options.get('skip_swap', False)), seed=self.seed + position * 100003 + shard_index), dtype=np.int64)
                    if len(local) == 0 or np.any(local < 0) or np.any(local >= len(shard)):
                        raise RuntimeError(f'Class {label!r}: Compress++ returned invalid indices')
                    candidate_parts.append(shard[local])
                candidates = np.unique(np.concatenate(candidate_parts))
                if len(candidates) < quota:
                    raise RuntimeError(f'Class {label!r}: Compress++ returned only {len(candidates)} candidate, quota={quota}; increase candidate_multiplier')
                rounds = int(math.floor(math.log2(len(candidates) / quota)))
                pool_size = quota * 2 ** rounds
                prepool = np.sort(class_rng.choice(candidates, size=pool_size, replace=False))
                points = X[prepool]

                def kernel(left, right, scale=bandwidth):
                    left = np.asarray(left, dtype=np.float64)
                    right = np.asarray(right, dtype=np.float64)
                    return np.exp(-np.sum((left - right) ** 2, axis=-1) / (2 * scale ** 2))
                local = np.arange(quota, dtype=np.int64) if rounds == 0 else np.asarray(kt.thin(points, rounds, kernel, kernel, delta=float(self.options.get('delta', 0.5)), seed=self.seed + position, store_K=False, unique=True, verbose=bool(self.options.get('verbose', False))), dtype=np.int64)
                if len(local) != quota:
                    raise RuntimeError(f'Class {label!r}: GoodPoints returned {len(local)} rows, quota={quota}')
                selected.append(prepool[local])
                class_runs.append({'label': label.item() if isinstance(label, np.generic) else label, 'capacity': capacity, 'quota': quota, 'shards': shard_count, 'compresspp_candidate_rows': int(len(candidates)), 'final_prepool_rows': pool_size, 'halving_rounds': rounds, 'rbf_bandwidth': bandwidth})
            indices = validate_exact_selection(np.concatenate(selected), len(y), requested)
        except (ImportError, ModuleNotFoundError) as error:
            return SelectionResult.failure(self.method_id, 'blocked', requested, f'GoodPoints is not built at the specified revision: {error!r}')
        except Exception as error:
            return SelectionResult.failure(self.method_id, 'failed', requested, f'Upstream kernel thinning failed: {error!r}')
        elapsed = time.perf_counter() - started
        return SelectionResult(indices=indices, weights=np.ones(requested, dtype=np.float64), requested_rows=requested, realized_rows=requested, budget_mode='exact_classwise_compresspp', method_id=self.method_id, diagnostics={'adapted': True, 'native_equivalent': False, 'upstream_repo': 'https://github.com/microsoft/goodpoints.git', 'upstream_commit': upstream_commit, 'runtime_package_implementation_details': runtime_source, 'upstream_function': 'goodpoints.compress.compresspp_kt per class/shard + goodpoints.kt.thin exact final', 'declared_patches': ['Class quotas use largest remainders', 'Deterministic classwise sharding precedes Compress++', 'A candidate pool of quota times 2^m precedes final kernel thinning to obtain the exact budget', 'RBF median bandwidth heuristic on normalized selector features'], 'timeout_contract_seconds': int(self.options.get('timeout_seconds', 10800)), 'device': 'cpu', 'class_runs': class_runs}, timings={'select': elapsed, 'total': elapsed})

    @staticmethod
    def _median_bandwidth(points: np.ndarray, seed: int) -> float:
        rng = np.random.default_rng(seed)
        size = min(len(points), 2048)
        sample = points[rng.choice(len(points), size=size, replace=False)]
        pairs = min(4096, max(1, size * 2))
        left = sample[rng.integers(0, size, size=pairs)]
        right = sample[rng.integers(0, size, size=pairs)]
        distances = np.linalg.norm(left - right, axis=1)
        positive = distances[distances > 0]
        return float(np.median(positive)) if len(positive) else 1.0
