"""Construct the seventeen evaluated selectors and their component controls.

Upstream adapters require their specified dependency revisions. They report
missing dependencies instead of substituting a different selection algorithm.
"""
from pathlib import Path

from .controls import UniformRandomSelector, StratifiedRandomSelector, PhaseClassStratifiedRandomSelector
from .proposed.skq_pc import SKQPCSelector
from .proposed.component_controls import ClassOnlySKQPC, SqrtRandomSKQPC
from .adapted.coretab_ova import CoreTabXGBOVASelector
from .adapted.modern_baselines import ModerateDSTabularSelector, CCSOOFXGBSelector, DataOOBOfficialSelector, KernelThinningClasswiseSelector
from .native.bdis import BDISNativeSelector
from .benchmark.tabular_distillation import GonzalezBenchmarkSelector


def build_selector(method_id, seed, *, options=None, external_root='external/repos', n_components=256):
    """Build a selector using explicitly supplied scientific parameters."""
    options = dict(options or {})
    root = Path(external_root)
    if method_id == 'c01_uniform_random':
        return UniformRandomSelector(seed)
    if method_id == 'c02_stratified_random':
        return StratifiedRandomSelector(seed)
    if method_id == 'c03_phase_class_random':
        return PhaseClassStratifiedRandomSelector(seed,
            allocation_policy=options.get('allocation_policy', 'proportional'),
            allocation_floor=options.get('allocation_floor', 20))
    if method_id == 'a2_skq_pc_class_only':
        return ClassOnlySKQPC(seed, options)
    if method_id == 'a3_skq_pc_sqrt_random':
        return SqrtRandomSKQPC(seed, options)
    external = {
        'a_coretab_xgb_ova': CoreTabXGBOVASelector,
        'b_moderate_ds_adapted': ModerateDSTabularSelector,
        'b_ccs_oof_xgb_adapted': CCSOOFXGBSelector,
        'b_dataoob_official': DataOOBOfficialSelector,
        'b_kernel_thinning_classwise': KernelThinningClasswiseSelector,
        'n_bdis_native': BDISNativeSelector,
    }
    if method_id in external:
        return external[method_id](root, seed, options)
    if method_id == 'n_gcoreset_benchmark':
        return GonzalezBenchmarkSelector(root, seed)
    if method_id in {'skq_pc', 'skq_pc_sqrt', 'skq_pc_lrq_sq'}:
        return SKQPCSelector(method_id,
            variant='lrq_sq' if method_id == 'skq_pc_lrq_sq' else 'standard',
            seed=seed, n_components=options.get('n_components', n_components),
            max_cells_per_stratum=options.get('max_cells_per_stratum', 128),
            bandwidth_multiplier=options.get('bandwidth_multiplier', 1.),
            query_alpha=options.get('query_alpha', .5),
            allocation_policy=options.get('allocation_policy', 'sqrt_floor' if method_id == 'skq_pc_sqrt' else 'proportional'),
            allocation_floor=options.get('allocation_floor', 20))
    raise ValueError(f'Unknown direct selector: {method_id}')
