"""Select, train, evaluate and bootstrap using locally reconstructed inputs.

Input matrices use fixed training feature order. Scientific outputs in results/
are provided separately from the private files produced by these commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .data.encoding import lr_onehot_views
from .data.labels import quality_class
from .data.prior_correction import phase_source_priors, ul_a8_by_phase
from .methods.proposed.component_controls import A4, C03_MATCHED, derive_phase_class_selection
from .methods.proposed.query_losses import make_oof_query_losses
from .methods.registry import build_selector
from .methods.result import SelectionResult
from .statistics import family_bootstrap_delta
from .training.course_metrics import course_level_endpoints
from .training.evaluator import fit_selection_learner

PHASES = ('P1', 'P2', 'P3', 'P4')


def read_json(path):
    return json.loads(Path(path).read_text())


def destination(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Choose a new output path: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, value):
    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    destination(path).write_text(json.dumps(value, indent=2, default=encode, allow_nan=False) + '\n')


def read_data(path):
    """Read a numeric archive without enabling Python object deserialization."""
    with np.load(path, allow_pickle=False) as data:
        data = dict(data)
    required = {'X_learner', 'X_selector', 'y', 'phase', 'row_id', 'enrollment_id',
                'course_id', 'course_family_id', 'q', 'feature_contract'}
    if required - data.keys():
        raise ValueError(f'Missing input arrays: {sorted(required-data.keys())}')
    n = len(data['y'])
    if not n or data['y'].ndim != 1 or not np.isin(data['y'], [0,1,2]).all():
        raise ValueError('Expected nonempty integer E/G/A codes 0/1/2')
    for key in required - {'feature_contract'}:
        if len(data[key]) != n:
            raise ValueError(f'Unaligned array: {key}')
    for key in ['X_learner', 'X_selector']:
        if data[key].ndim != 2 or not np.isfinite(data[key]).all():
            raise ValueError(f'Expected a finite feature matrix: {key}')
    if len(np.unique(data['row_id'])) != n or set(data['phase']) != set(PHASES):
        raise ValueError('Expected unique rows and all four observation points')
    expected = np.searchsorted([.2,.4], data['q'], side='right')
    if not np.isfinite(data['q']).all() or np.any((data['q']<0)|(data['q']>1)) or not np.array_equal(expected,data['y']):
        raise ValueError('Quality scores and class labels disagree')
    frame = pd.DataFrame({k: data[k] for k in ['row_id','enrollment_id','course_id','course_family_id','q','y','phase']})
    grouped = frame.groupby('enrollment_id')
    if frame.duplicated(['enrollment_id','phase']).any() or not (grouped.size()==4).all():
        raise ValueError('Expected exactly one snapshot per enrollment and observation point')
    if (grouped[['course_id','course_family_id','q','y']].nunique()!=1).any().any():
        raise ValueError('Enrollment metadata or labels vary across observation points')
    data['feature_contract'] = json.loads(str(data['feature_contract'].item()))
    contract = data['feature_contract']
    if len(contract['learner_columns'])!=data['X_learner'].shape[1] or len(contract['selector_columns'])!=data['X_selector'].shape[1]:
        raise ValueError('Feature order does not match matrix width')
    return data


def read_selection(path, data):
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(str(archive['info'].item()))
        if not np.array_equal(archive['train_row_id'], data['row_id']):
            raise ValueError('Selection and training row order differ')
        return SelectionResult(archive['indices'], archive['weights'],
            info['requested_rows'], info['realized_rows'], info['budget_mode'],
            info['method_id'], diagnostics=info['diagnostics'], timings=info['timings'])


def select(args):
    data = read_data(args.train)
    config = read_json(args.config)
    method, options = config['method_id'], config.get('options', {})
    if args.seed not in config.get('selector_seeds', [args.seed]):
        raise ValueError('Selector seed is not listed in the configuration')
    ratio = args.rows / len(data['y']) if args.rows is not None else args.budget
    if ratio is None:
        raise ValueError('Supply --budget or --rows')
    if args.rows is None and ratio not in config.get('budget_ratios', [1.]):
        raise ValueError('Budget is not listed in the configuration')
    if method == 'c00_full_train':
        n = len(data['y'])
        if ratio != 1.:
            raise ValueError('FullTrain-B requires budget 1')
        result = SelectionResult(np.arange(n),np.ones(n),n,n,'full_train',method)
    elif method in {A4,C03_MATCHED}:
        if args.source_selection is None:
            raise ValueError('This control requires --source-selection')
        source = read_selection(args.source_selection,data)
        if source.method_id != options['source_method']:
            raise ValueError('Source method differs from the control configuration')
        result = derive_phase_class_selection(method,source,data['y'],data['phase'],ratio,seed=args.seed)
    else:
        selector = build_selector(method,args.seed,options=options,external_root=args.external_root)
        kwargs = {'phases':data['phase'],'row_ids':data['row_id']}
        query_seconds = 0.
        if method == 'skq_pc_lrq_sq':
            start = time.perf_counter()
            kwargs['query_features'],kwargs['query_metadata'] = make_oof_query_losses(
                data['X_learner'],data['y'],['lr'],seed=args.seed,max_threads=args.threads)
            query_seconds = time.perf_counter()-start
        result = selector.select(data['X_selector'],data['y'],ratio,**kwargs)
        if query_seconds:
            result.timings.update(query=query_seconds,skq_only=result.timings.get('total',0.),
                                  total=result.timings.get('total',0.)+query_seconds)
    if result.status != 'success':
        raise RuntimeError(f'Selection {result.status}: {result.diagnostics}')
    info = {k:getattr(result,k) for k in ['method_id','budget_mode','requested_rows','realized_rows','diagnostics','timings']}
    payload = json.dumps(info, default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist(),allow_nan=False)
    with destination(args.output).open('wb') as stream:
        np.savez_compressed(stream,indices=result.indices,weights=result.weights,
            train_row_id=data['row_id'],info=np.asarray(payload))
    print(f'Selected {result.realized_rows} rows')


def train(args):
    training, dev = read_data(args.train), read_data(args.dev)
    if set(training['course_family_id']) & set(dev['course_family_id']):
        raise ValueError('Training and dev course families overlap')
    if training['feature_contract'] != dev['feature_contract']:
        raise ValueError('Training and dev feature contracts differ')
    selection = read_selection(args.selection,training)
    protocol = read_json(args.protocol)
    X_train, X_dev = training['X_learner'], dev['X_learner']
    if args.learner == 'lr':
        encoded, _ = lr_onehot_views({'X_train':X_train,'X_dev':X_dev,
                                    'feature_contract':training['feature_contract']})
        X_train, X_dev = encoded['X_train'].astype('float64'), encoded['X_dev'].astype('float64')
    mask = dev['phase']=='P4'
    fitted = fit_selection_learner(selection,X_train,training['y'],learner_id=args.learner,
        model_seed=args.model_seed,learner_params=protocol['learners'][args.learner],
        X_inner_val=X_dev[mask],y_inner_val=dev['y'][mask],max_threads=args.threads,
        class_weight_policy=protocol['class_weight_policy'],early_stopping=protocol['early_stopping'])
    selected = selection.indices
    prior = phase_source_priors(training['y'][selected],training['phase'][selected],selection.weights)
    target = phase_source_priors(training['y'],training['phase'])['by_phase']
    unique = np.unique(training['enrollment_id'],return_index=True)[1]
    mu = {label:float(training['q'][unique][training['y'][unique]==i].mean())
          for i,label in enumerate(['E','G','A'])}
    joblib.dump({'fitted':fitted,'learner':args.learner,'source_prior':prior,'target_prior':target,
                 'mu':mu,'feature_contract':training['feature_contract'],
                 'training_families':np.unique(training['course_family_id']),
                 'train_gender':training['X_learner'][:,training['feature_contract']['learner_columns'].index('gender')]},
                destination(args.output))
    print(f'Trained {args.learner} on {selection.realized_rows} rows')


def evaluate(args):
    data = read_data(args.data)
    saved = joblib.load(args.model)
    if set(data['course_family_id']) & set(saved['training_families']):
        raise ValueError('Evaluation families overlap the training set')
    if data['feature_contract'] != saved['feature_contract']:
        raise ValueError('Evaluation feature order or preprocessing differs from training')
    X = data['X_learner']
    if saved['learner']=='lr':
        contract = saved['feature_contract']
        gender_index = contract['learner_columns'].index('gender')
        stub = np.zeros((len(saved['train_gender']),len(contract['learner_columns'])))
        stub[:,gender_index] = saved['train_gender']
        encoded,_ = lr_onehot_views({'X_train':stub,'X_eval':X,'feature_contract':contract})
        X = encoded['X_eval'].astype('float64')
    raw = saved['fitted'].model.predict_proba(X).astype('float64')
    raw /= raw.sum(axis=1,keepdims=True)
    y = {p:data['y'][data['phase']==p] for p in PHASES}
    probs = {p:raw[data['phase']==p] for p in PHASES}
    score = ul_a8_by_phase(probs,y,saved['source_prior'],saved['target_prior'])
    adjusted = raw.copy()
    if score['decision_basis']=='A8_global':
        for phase in PHASES:
            mask=data['phase']==phase
            adjusted[mask] *= saved['target_prior'][phase]/saved['source_prior']['global']
            adjusted[mask] /= adjusted[mask].sum(axis=1,keepdims=True)
    frame = pd.DataFrame({'run_id':'evaluation','course_id':data['course_id'],
        'course_root_id':data['course_family_id'],'learner_id':data['enrollment_id'],
        'phase':data['phase'],'q_true':data['q'],'y_true':data['y'],
        'y_pred':adjusted.argmax(axis=1),'p_E':adjusted[:,0],'p_G':adjusted[:,1],'p_A':adjusted[:,2]})
    score['course_error'] = course_level_endpoints(frame,saved['mu'],n_min=30)
    write_json(args.output,score)
    if args.losses:
        eps=np.finfo(np.float64).eps
        labels=data['y']
        loss=-np.log(np.clip(adjusted[np.arange(len(labels)),labels],eps,1-eps))
        with destination(args.losses).open('wb') as stream:
            np.savez_compressed(stream,loss=loss[None,:],family=data['course_family_id'],
                                phase=data['phase'],row_id=data['row_id'])
    print(f'Prior-corrected log loss: {score["ul_decision"]:.8f}')


def bootstrap(args):
    with np.load(args.a,allow_pickle=False) as a, np.load(args.b,allow_pickle=False) as b:
        for key in ['family','phase','row_id']:
            if not np.array_equal(a[key],b[key]):
                raise ValueError(f'Paired bootstrap requires identical {key} order')
        result=family_bootstrap_delta(a['loss'],b['loss'],a['family'],a['phase'],
            n_boot=args.draws,seed=args.seed,margin=args.margin)
    write_json(args.output,result)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('features')
    p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    def features_command(args):
        from .data.preparation import build_events
        build_events(args.inputs,args.output)
    p.set_defaults(run=features_command)
    p=commands.add_parser('prepare')
    for key in ['train','dev','test','output']:p.add_argument('--'+key,required=True)
    def prepare_command(args):
        from .data.preparation import prepare_views
        prepare_views(args.train,args.dev,args.test,args.output)
    p.set_defaults(run=prepare_command)
    p=commands.add_parser('select');p.set_defaults(run=select)
    p.add_argument('--train',required=True);p.add_argument('--config',required=True)
    p.add_argument('--seed',type=int,default=11)
    budgets=p.add_mutually_exclusive_group(required=True)
    budgets.add_argument('--budget',type=float);budgets.add_argument('--rows',type=int)
    p.add_argument('--source-selection');p.add_argument('--external-root',default='external/repos')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--output',required=True)
    p=commands.add_parser('train');p.set_defaults(run=train)
    for key in ['train','dev','selection','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--learner',choices=['xgb','lr'],required=True)
    p.add_argument('--protocol',default='configs/protocol.json')
    p.add_argument('--model-seed',type=int,default=42);p.add_argument('--threads',type=int,default=4)
    p=commands.add_parser('evaluate');p.set_defaults(run=evaluate)
    for key in ['data','model','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--losses')
    p=commands.add_parser('bootstrap');p.set_defaults(run=bootstrap)
    for key in ['a','b','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--draws',type=int,default=2000);p.add_argument('--seed',type=int,default=20261102)
    p.add_argument('--margin',type=float)
    args=parser.parse_args(argv);args.run(args)
