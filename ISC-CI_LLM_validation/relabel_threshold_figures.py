"""Re-export existing report figures with explicit thresholds, without recomputation."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy
import pandas as pd
import scipy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leuven_expansion import stage1_collection as io
from semantic_retraining import source_v4, luna_control_learning as controls
from semantic_retraining.threshold_labels import display_label,report_text


@contextmanager
def explicit_figure_labels():
    from matplotlib.text import Text
    setter=Text.set_text
    def labeled_text(text,value):
        return setter(text,display_label(value))
    # Only the rendering boundary is wrapped; frozen analysis and IDs are unchanged.
    with patch.object(Text,'set_text',labeled_text):yield


def export(source,kind):
    destination=source.with_name(source.name+'_threshold_labels_v2')
    if destination.exists():raise ValueError('Preserve existing labeled report: '+str(destination))
    manifest=json.loads((source/('manifest.json' if kind=='control' else 'figure_manifest.json')).read_text())
    files=manifest['output_hashes'] if kind=='control' else manifest['files']
    sources={str(source/name):h for name,h in files.items()}
    for p,h in sources.items():
        if io.sha(Path(p))!=h:raise ValueError('Changed scientific report: '+p)
    destination.mkdir()
    text=report_text((source/'RESULTS.md').read_text())
    text+='\n## Presentation Update\n\nThreshold labels are explicit; all numerical results are unchanged. Original data and provenance: ['+source.name+']('+str(source)+').\n'
    (destination/'RESULTS.md').write_text(text)
    with explicit_figure_labels():
        if kind=='control':
            for name in ['summary.csv','original_interference_effects.csv','human_interference_effects.csv']:
                shutil.copyfile(source/name,destination/name)
            controls._figures(destination)
            summary=pd.read_csv(source/'summary.csv')
        else:
            def frame(name):return pd.read_csv(source/'source_data'/name)
            summary=frame('condition_summary.csv')
            source_v4._plots(destination,summary,frame('geometry_summary.csv'),frame('raw_geometry.csv'),
                frame('triplet_summary.csv'),frame('pairwise_geometry.csv'),frame('training_metrics.csv'),frame('learning_curves.csv'))
    readable=summary.copy();readable['condition']=readable.condition.map(display_label)
    readable.to_csv(destination/'summary_readable.csv',index=False)
    for p,h in sources.items():
        if io.sha(Path(p))!=h:raise ValueError('Scientific report changed during relabeling')
    io.freeze(destination/'presentation_manifest.json',dict(presentation_only=True,numerical_reanalysis=False,
        sources=sources,script_sha256=io.sha(Path(__file__)),labels_sha256=io.sha(Path(__file__).parent/'semantic_retraining/threshold_labels.py'),
        files={str(p.relative_to(destination)):io.sha(p) for p in destination.rglob('*') if p.is_file()}))
    print(destination,flush=True)


if __name__=='__main__':
    dependency=Path(__file__).parent/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'
    sys.path.append(str(dependency))
    import matplotlib
    matplotlib.use('Agg')
    export(controls.REPORT,'control')
    export(source_v4.REPORT,'semantic')
