import numpy as np
import pandas as pd
from pathlib import Path
from mpg.data import load_seer
from mpg.metadata import load_feature_types
from mpg.resampling import apply_strategy
from mpg.classifiers import build_classifier


def test_metadata_and_mixed_resampling(tmp_path):
    path = tmp_path / 'meta.csv'
    path.write_text('atributo,tipo\na,ordinal\nb,nominal\n')
    types = load_feature_types(path, ['a','b'], {'a':'a','b':'b'})
    rng = np.random.default_rng(4)
    X = pd.DataFrame({'a': rng.integers(0, 8, size=60), 'b': rng.integers(0, 3, 60)})
    y = pd.Series([0]*45 + [1]*15)
    for strategy in ['ros_100','smotenc']:
        xr, yr, info = apply_strategy(X,y,strategy,'misto',42,{},feature_types=types)
        assert len(xr) == len(yr) and len(xr)>len(X)
        assert set(xr.b).issubset(set(X.b))
        assert np.allclose(xr.a, np.rint(xr.a))
    params = dict(K=2,kmeans_n_init=2,kmeans_max_iter=50,gamma_V=1.1,gamma_A=1.2,
                  alpha=1,peso_verde=2,peso_amarelo=1,k_neighbors=3,rho=.3,beta=20,
                  percentil_p=75,tau_min=1.1,Sobreposicao=1)
    xr, yr, info = apply_strategy(X,y,'mpg_smotenc','misto',42,params,feature_types=types)
    assert len(xr)>len(X) and len(xr)==len(yr)
    assert set(xr.b).issubset(set(X.b))
    assert np.allclose(xr.a, np.rint(xr.a))
    model = build_classifier('LR','misto',42,2,types)
    model.fit(xr,yr)
    assert len(model.predict(X))==len(X)


def test_ros_exact_duplication():
    X=pd.DataFrame({'a':[1,2,3,4,5]}); y=pd.Series([0,0,0,1,1])
    xr,yr,info=apply_strategy(X,y,'ros_100','nominal',42,{})
    assert xr.a.tolist()==[1,2,3,4,5,4,5]
    assert yr.tolist()==[0,0,0,1,1,1,1]
