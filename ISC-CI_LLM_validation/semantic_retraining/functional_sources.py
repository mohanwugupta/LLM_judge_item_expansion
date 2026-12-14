"""Capability/provenance inventories precede new functional evaluations."""
import json
from pathlib import Path
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study


def capability_inventory():
    folder = study.OUTPUT/'source_audits/ISC'; folder.mkdir(parents=True, exist_ok=True)
    report = study.REPORT/'ORIGINAL_ISC_CAPABILITY_INVENTORY.md'
    if (folder/'complete.json').exists():
        study.done(folder); return pd.read_csv(folder/'capabilities.csv')
    source = study.ROOT/'upstream/IntegratedSemanticsControl'
    rows = [
        ('Analysis1', 'Conceptual hierarchy', 'model demonstration', 'full semantic pretraining',
         'one-hot concept -> independent hub; Ward category recovery', 'manuscript; prior clean-room analysis', 'representation only'),
        ('Experiment1', 'Human triplet similarity', 'human aggregate judgments', 'full semantic pretraining',
         'three concepts -> correlation-distance triplet ranking', 'Simulations.ipynb cells3-4; leuven_triplets_meanagree.csv', 'verified aliases/subset; saved170/234 differs manuscript178/234'),
        ('Analysis2', 'Task-dependent semantic structure', 'model demonstration', 'full semantic + size/category/name pretraining',
         'object and semantic-task one-hots -> independent/dependent RDM; original RSA bootstrap', 'cells1,5-6; analysis.fast_rsa_bootstrap', 'native system; common heads require separate task-conditioned RDM'),
        ('Experiment2', 'Human kind-versus-size geometry', 'human derived embeddings', 'original size/kind task representations',
         'task-specific similarities -> supplied human2D axes; size correlation/domain AUC', 'cells7-8; rt_rotated_2D_embeddings_and_metadata.csv', 'release/paper object mappings differ; no invented substitute'),
        ('Analysis3', 'Category-conditioned size covariance', 'model and data demonstration', 'full pretraining; complement control',
         'small/large animals/instruments -> within/across angles', 'cells9-16; fast_correlation_splithalf; models.load_comparison_models', 'native representation; fresh complement null not quantitatively recovered'),
        ('Analysis4', 'Semantic similarity between tasks', 'model demonstration', 'task-conditioned pretraining',
         'task embeddings versus feature-task RDM similarities', 'cells17-19; calculate_task_similarity_matrix', 'native trained task embeddings only; no invented PCA task module'),
        ('Analysis5', 'Learning blocked/interleaved control', 'model adaptation', 'new2-task adaptation five epochs',
         'distractor mixtures/task cue -> size outputs; TPR and size angles', 'cells20-25; make_full_distractor_training_data', 'historical literal all-weight adaptation retained; freezing bug disclosed'),
        ('Experiment3', 'Human semantic interference and control learning', 'human trials plus noisy model simulation', 'new5-task adaptation to MAE.18',
         '1140 trials -> size error/choice; blocked/interleaved size-by-category interactions', 'cells26-39; make_behavioral_experiment_training_data; replication_data.csv', 'prior clean-room replay;71 noise evaluations of ONE checkpoint, not71 independent fits'),
        ('Experiment3_supplement', 'Response-set blocking control', 'human trials', 'same source task',
         'random response sets -> logRT/correctness; original exclusions and ANOVAs', 'cells40-46; data.load_behavioral_data', 'prior72 ANOVA-statistic parity checks retained'),
        ('New_control_battery', 'Matched frozen-representation retrieval/control', 'new synthetic diagnostic', 'new common downstream heads only',
         'known object/task -> relevant retrieval and irrelevant suppression; heldout task pairs', 'functional_control.py; preregistered specification', 'NOT a human behavioral replication; no genuinely new task or unseen concept claim')]
    frame = pd.DataFrame(rows, columns=['id','question','evidence_type','training','inputs_outputs_measure','source','availability_limits'])
    frame.to_csv(folder/'capabilities.csv', index=False)
    notebook = json.loads((source/'Simulations.ipynb').read_text())
    io.freeze(folder/'notebook_cells.json', [dict(index=i, type=c['cell_type'], source=''.join(c['source'])) for i,c in enumerate(notebook['cells'])])
    sources = [source/n for n in ['Simulations.ipynb','models.py','analysis.py','data.py']]
    sources += [study.ROOT/'upstream/ISC_original_paper.pdf', study.ROOT.parent/'ISCCI_2026Jan_ArXiv.pdf',
                study.ROOT.parent/'docs/iscci_semantic_retraining/ISC_CLEANROOM_AUDIT.md']
    io.freeze(folder/'sources.json', {str(p): io.sha(p) for p in sources})
    report.write_text('# Original ISC Capability Inventory\n\n'+frame.to_markdown(index=False)+
        '\n\nOriginal main trainer:350 objects,2541 semantic +355 auxiliary outputs,36 tasks, hub64/task16/dependent128. '
        'Literal main schedule30; current frozen reference40 is a named protocol, not exact original exposure. '
        'Original task IDs are numerical; no source-backed semantic name dictionary is invented. '
        'The public notebook DOES contain the noisy Experiment3 generator (cell29). '
        'The later clean-room audit supersedes stale omission claims. Fresh core RSA is close but not every '
        'complement/null or manuscript number is replicated. See ISC_CLEANROOM_AUDIT.md for evidence.\n')
    study.finish(folder, extra_files=[report], evaluated_new_controllers=False)
    return frame
