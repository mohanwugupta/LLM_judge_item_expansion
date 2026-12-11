import json
import pandas as pd
import pytest
from semantic_retraining import foundations_finish_reporting as r


def test_ten_figures_and_narratives_are_generated_from_numeric_sources(tmp_path,monkeypatch):
    output=tmp_path/'output';report=tmp_path/'report';parent=tmp_path/'parent';base=tmp_path/'base';doc=tmp_path/'doc'
    for p in [output/'representations',output/'behavior_summary',output/'novel',output/'information_interactions',output/'models/a/prototype_completion_v2',output/'context_metrics',report,parent,base/'localization/a',doc]:p.mkdir(parents=True,exist_ok=True)
    monkeypatch.setattr(r,'OUTPUT',output);monkeypatch.setattr(r,'REPORT',report);monkeypatch.setattr(r.study,'OUTPUT',base);monkeypatch.setattr(r.study,'REPORT',parent);monkeypatch.setattr(r.study,'DOC',doc);monkeypatch.setattr(r,'models',lambda:[dict(id='a')])
    pd.DataFrame([dict(environment='human350',representation='ISC64_seed0',scope='common228',effective_dimension=10,human_rdm_r=.5),dict(environment='human350',representation='PCA64',scope='common228',effective_dimension=12,human_rdm_r=.6)]).to_csv(parent/'representation_geometry.csv',index=False)
    pd.DataFrame([dict(environment='human350',representation='ISC64_seed0',pearson_r=.6),dict(environment='human350',representation='PCA64',pearson_r=.5)]).to_csv(parent/'accessibility_probes.csv',index=False)
    pd.DataFrame([dict(group='human350/ISC64_seed0',correct=True),dict(group='human350/PCA64',correct=False)]).to_csv(output/'representations/original_triplet_items.csv.gz',index=False)
    stats=[dict(condition='human_original_ISC64',mechanism=m,task=t,pearson_r=.5) for m in ['native','hybrid','exact','semantic_informed'] for t in ['similarity','induction']]
    pd.DataFrame(stats).to_csv(output/'behavior_summary/all_per_seed_statistics.csv',index=False)
    pd.DataFrame([dict(comparison='representation',replication_status='four_seed',holm_p=.5,difference=.01)]).to_csv(output/'behavior_summary/paired_contrasts.csv',index=False)
    pd.DataFrame([dict(status='defined',scope='training',mechanism=m,cross_category=False,brier_excess=.1) for m in ['native','hybrid']]).to_csv(base/'localization/a/probe_statistics.csv',index=False)
    pd.DataFrame([dict(model='a',scope='training',context_kl=.2)]).to_csv(output/'context_metrics/per_model_statistics.csv',index=False)
    pd.DataFrame([dict(family=f,metric='pearson',task=t,dataset='toy',interaction=-.05,ci_low=-.1,ci_high=.02) for f in ['B1','B2'] for t in ['similarity','induction']]).to_csv(parent/'four_cell_interactions.csv',index=False)
    for family in ['B1','B2']:pd.DataFrame([dict(native_mean=.1,hybrid_mean=-.1,robust_opposition=True)]).to_csv(output/'novel'/(family+'_candidates.csv'),index=False)
    (output/'models/a/prototype_completion_v2/prototype_validation.json').write_text(json.dumps(dict(validated=False)))
    pd.DataFrame([dict(mechanism='native_minus_semantic_informed',ci_low=-.2,ci_high=.1)]).to_csv(output/'information_interactions/matched_information_interactions.csv',index=False)
    for p in [parent/'PREVIOUS_RESULTS_SYNTHESIS.md',parent/'COMPUTATIONAL_MANIFEST.md',doc/'SCIENTIFIC_SPECIFICATION.md',doc/'COMPLETION_SPECIFICATION.md']:p.write_text('Fixture source\n')
    (base/'alternative_training_manifest.json').write_text(json.dumps(dict(jobs=[])))
    r.figures();r.reports()
    manifest=json.loads((report/'figure_manifest.json').read_text())
    assert len(manifest)==10 and len(list((report/'figures').glob('*_source.csv')))==10
    assert '108' not in (report/'LEARNING_STAGE_INTERACTIONS.md').read_text()
    assert (report/'EXPERIMENT_2_2_RESULTS.md').exists()
    original=(report/'figures/figure_01.pdf').read_bytes();r.figures();r.reports();assert (report/'figures/figure_01.pdf').read_bytes()==original
    (report/'EXPERIMENT_2_2_RESULTS.md').write_text('changed')
    with pytest.raises(ValueError):r.reports()
