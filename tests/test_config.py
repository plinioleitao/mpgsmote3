from pathlib import Path
from mpg.config import load_config, validate_config


def test_configuracoes_unificadas_validas():
    root = Path(__file__).parents[1]
    paths = sorted((root / 'parametros').glob('*.py'))
    assert len(paths) == 3
    for path in paths:
        c = load_config(path)
        validate_config(c)
        assert c['scenarios'] == ['ordinal', 'nominal', 'misto']
        assert 'mpg_smotenc' in c['strategies']['misto']
        assert set(c['strategies']['ordinal']) == {'original', 'ros_100', 'smote', 'mpg_smote'}
