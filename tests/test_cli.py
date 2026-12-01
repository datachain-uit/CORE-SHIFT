"""Run selection, fitting, evaluation and paired inference on artificial data."""
import json
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from core_shift.cli import main, read_data
from core_shift.data.preparation import chapter_quality
from core_shift.data.preparation import prepare_views
from core_shift.data.features import CANDIDATES, PHASE_FRACTION


def artificial_split(path,split,seed):
    rng=np.random.default_rng(seed)
    n=60
    enrollment=np.repeat(np.arange(n),4)
    y=np.repeat(np.arange(n)%3,4)
    X=rng.normal(size=(n*4,6))
    X[:,0]=np.repeat(np.arange(n)%2+1,4)
    X[:,1]+=y
    contract={'feature_view':'core_shift','learner_columns':['gender','a','b','c','d','e'],
              'selector_columns':['a','b','c','d','e'],'gender_missing_code':3}
    np.savez_compressed(path,X_learner=X,X_selector=X[:,1:],y=y,
        q=np.choose(y,[.1,.3,.7]),phase=np.tile(['P1','P2','P3','P4'],n),
        row_id=np.asarray([f'{split}-{i}' for i in range(n*4)]),
        enrollment_id=np.asarray([f'{split}-enroll-{i}' for i in enrollment]),
        course_id=np.asarray([f'{split}-course' for _ in enrollment]),
        course_family_id=np.asarray([f'{split}-family' for _ in enrollment]),
        feature_contract=np.asarray(json.dumps(contract)))


@pytest.mark.parametrize('learner',['lr','xgb'])
def test_select_train_evaluate_and_bootstrap(tmp_path,learner):
    paths={s:tmp_path/f'{s}.npz' for s in ['train','dev','test']}
    for i,(split,path) in enumerate(paths.items()):artificial_split(path,split,i+10)
    config=tmp_path/'uniform.json'
    config.write_text(json.dumps({'method_id':'c01_uniform_random','budget_ratios':[.5],
                                  'selector_seeds':[11]}))
    selection=tmp_path/'selection.npz'
    main(['select','--train',str(paths['train']),'--config',str(config),'--budget','.5',
          '--seed','11','--output',str(selection)])
    model=tmp_path/'model.joblib'
    main(['train','--train',str(paths['train']),'--dev',str(paths['dev']),
          '--selection',str(selection),'--learner',learner,'--output',str(model),'--threads','1'])
    losses=tmp_path/'losses.npz';metrics=tmp_path/'metrics.json'
    main(['evaluate','--data',str(paths['test']),'--model',str(model),
          '--output',str(metrics),'--losses',str(losses)])
    score=json.loads(metrics.read_text())
    assert np.isfinite(score['ul_decision'])
    assert score['course_error']['ec_mean_p1_p4'] is not None
    result=tmp_path/'bootstrap.json'
    main(['bootstrap','--a',str(losses),'--b',str(losses),'--draws','20','--output',str(result)])
    assert json.loads(result.read_text())['point']==0.
    with pytest.raises(FileExistsError):
        main(['bootstrap','--a',str(losses),'--b',str(losses),'--draws','20','--output',str(result)])


def test_input_rejects_inconsistent_observation_labels(tmp_path):
    source=tmp_path/'split.npz';artificial_split(source,'train',42)
    with np.load(source,allow_pickle=False) as f:arrays=dict(f)
    arrays['q'][0]=.3;arrays['y'][0]=1
    np.savez_compressed(source,**arrays)
    with pytest.raises(ValueError,match='vary'):
        read_data(source)


def test_chapter_quality_keeps_available_zeros_and_missingness():
    actual=chapter_quality([[1,1,1],[0,np.nan,1],[np.nan,np.nan,np.nan]],alpha=.1)
    np.testing.assert_allclose(actual[:2],[0,np.sqrt(.5)])
    assert np.isnan(actual[2])
    with pytest.raises(ValueError):chapter_quality([[1,2,1]])


def test_preparation_uses_training_statistics_for_shifted_evaluation(tmp_path):
    paths={}
    for split,value in [('train',7.),('dev',70.),('test',700.)]:
        n=36
        frame=pd.DataFrame({c:np.full(n,value) for c in CANDIDATES})
        frame['gender']=1 if split=='train' else 2
        frame['most_common_hour']=1.
        frame['phase']=np.tile(['P1','P2','P3','P4'],9)
        frame['phase_fraction']=frame['phase'].map(PHASE_FRACTION)
        frame['split']=split
        frame['row_id']=[f'{split}-{i}' for i in range(n)]
        frame['enrollment_id']=[f'{split}-enroll-{i//4}' for i in range(n)]
        frame['course_id']=split+'-course'
        frame['course_family_id']=split+'-family'
        frame['y_alpha_1']=np.repeat(['E','G','A']*3,4)
        frame['q_alpha_1']=frame['y_alpha_1'].map({'E':.1,'G':.3,'A':.7})
        paths[split]=tmp_path/f'{split}.parquet'
        frame.to_parquet(paths[split],index=False)
    output=tmp_path/'ready'
    prepare_views(paths['train'],paths['dev'],paths['test'],output)
    training=read_data(output/'train.npz');dev=read_data(output/'dev.npz')
    np.testing.assert_allclose(training['X_selector'],0.,atol=1e-12)
    assert np.max(np.abs(dev['X_selector']))>1.
    gender=training['feature_contract']['learner_columns'].index('gender')
    assert np.all(training['X_learner'][:,gender]==1)
    assert np.all(dev['X_learner'][:,gender]==0)
