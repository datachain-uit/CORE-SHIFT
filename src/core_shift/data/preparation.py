"""Build event features and fit preprocessing on training snapshots only."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .features import EarlyFeatureViews, add_hour_cyclical, build_phase_features, feature_target_correlations, held_out_columns, raw_early_columns
from ..artifacts import stable_hash


def build_events(specification, output):
    """Build raw features from the event and mapping tables named in a JSON file.

    The specification maps function argument names to local Parquet files.
    Video/comment event_time and exercise submit_time must already use the
    timestamp convention described in DATA_CARD.md. Sentiment scores are inputs.
    """
    specification=Path(specification)
    mapping=json.loads(specification.read_text())
    names=('spine','video','problem','comment','enrollments','resources','catalog',
           'course_teacher','teachers','course_school','schools')
    if set(mapping)!=set(names):
        raise ValueError(f'Expected exactly these event inputs: {names}')
    inputs={name:pd.read_parquet(specification.parent/Path(mapping[name])) for name in names}
    result=build_phase_features(**inputs)
    path=Path(output)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    result.to_parquet(path,index=False)


def prepare_views(train,dev,test,output):
    """Fit screening, category maps and median/IQR on the complete training pool.

    Every evaluation split is transformed using the same fitted objects.
    Observation masks and targets are excluded from both model feature views.
    """
    frames={name:pd.read_parquet(path) for name,path in [('train',train),('dev',dev),('test',test)]}
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    training=frames['train']
    if set(training['phase'])!={'P1','P2','P3','P4'}:
        raise ValueError('Fit requires all four training observation points')
    for split,frame in frames.items():
        if set(frame['split'])!={split}:
            raise ValueError(f'Incorrect split assignment in {split}')
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        for key in ['course_family_id','course_id','enrollment_id']:
            if set(frames[a][key]) & set(frames[b][key]):
                raise ValueError(f'{a} and {b} overlap in {key}')
    numeric=raw_early_columns(add_hour_cyclical(training))['selector']
    screening=feature_target_correlations(add_hour_cyclical(training),'q_alpha_1',numeric)
    excluded=held_out_columns(screening)
    views=EarlyFeatureViews().fit(training,drop=excluded)
    parameters={'center':views.v1.center,'scale':views.v1.scale,
                'log_columns':views.v1.log_columns,'category_maps':views.maps,
                'excluded_features':excluded}
    contract={'feature_view':'core_shift','learner_columns':views.cols['learner'],
              'selector_columns':views.cols['selector'],
              'gender_missing_code':views.maps.get('gender',{}).get('<MISSING>'),
              'preprocessing_hash':stable_hash(parameters)}
    output.mkdir(parents=True)
    for name,frame in frames.items():
        matrices=views.transform(frame)
        arrays={'X_learner':matrices['learner'].to_numpy(),
                'X_selector':matrices['selector'].to_numpy(),
                'y':frame['y_alpha_1'].map({'E':0,'G':1,'A':2}).to_numpy(dtype='int64'),
                'q':frame['q_alpha_1'].to_numpy(dtype='float64'),
                'feature_contract':np.asarray(json.dumps(contract))}
        for key in ['phase','row_id','enrollment_id','course_id','course_family_id']:
            arrays[key]=frame[key].astype(str).to_numpy(dtype=str)
        np.savez_compressed(output/f'{name}.npz',**arrays)
    parameters.update(contract)
    (output/'preprocessing.json').write_text(json.dumps(parameters,indent=2,allow_nan=False)+'\n')


def chapter_quality(indices,alpha=1.):
    """Compute available-component chapter distance from COELO, AFELO and ACELO.

    Missing indices contribute to neither sum. A fully missing chapter has a
    missing score. Valid zero indices remain available observations.
    """
    x=np.asarray(indices,dtype='float64')
    if x.ndim!=2 or x.shape[1]!=3 or alpha<=0 or not np.isfinite(alpha):
        raise ValueError('Expected three component columns and positive finite alpha')
    if np.isinf(x).any() or np.any((x<0)|(x>1)):
        raise ValueError('Available indices must be finite and in [0,1]')
    weights=np.asarray([1.,alpha,1.])
    available=np.isfinite(x)
    numerator=np.where(available,weights*(1-x)**2,0.).sum(axis=1)
    denominator=(available*weights).sum(axis=1)
    return np.sqrt(np.divide(numerator,denominator,out=np.full(len(x),np.nan),where=denominator>0))
