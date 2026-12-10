from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from semantic_retraining.causal_execution import planned_jobs, primary_conditions


def test_invalid_inventory_cannot_enter_training_manifest():
    entries=[dict(id='A0',program='A',family='A0',draw=-1,primary=True,valid=True,frozen_encoder='human350'),
        dict(id='A3_bad',program='A',family='A3',draw=0,primary=False,valid=False,frozen_encoder='human350'),
        dict(id='B1_good',program='B',family='B1',draw=0,primary=True,valid=True,frozen_encoder='v6277')]
    jobs=planned_jobs(entries)
    assert len({j['id'] for j in jobs})==len(jobs)
    assert not any(j['environment']=='A3_bad' for j in jobs)
    assert len([j for j in jobs if j['kind']=='ISC'])==4
    assert len([j for j in jobs if j['kind']=='CI'])==16
    assert {j['localization'] for j in jobs if j['environment']=='B1_good' and j['kind']=='CI'}=={'ISC','CI','BOTH'}


def test_primary_contrasts_are_prespecified_not_ranked_by_behavior():
    pairs=primary_conditions()
    assert ('A4','A5') in pairs and ('A0','A3') in pairs


def test_source_integrity_gate_rejects_changed_checkpoint(tmp_path):
    from semantic_retraining.causal_execution import _verify
    from leuven_expansion.stage1_collection import sha
    path=tmp_path/'checkpoint.pt';path.write_bytes(b'frozen weights');files={str(path):sha(path)}
    _verify(files);path.write_bytes(b'changed weights')
    with pytest.raises(ValueError):_verify(files)
