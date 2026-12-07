from semantic_retraining.threshold_labels import display_label


def test_labels_state_the_actual_threshold_without_changing_other_conditions():
    assert display_label('v4_source_v3_1_A_locked')=='V4 A - Original threshold (>0)'
    assert display_label('V4 B calibrated')=='V4 B - Stricter threshold (>=1)'
    assert display_label('v3_1_C')=='v3_1_C'
    assert display_label('human')=='human'


def test_rendered_tick_labels_survive_matplotlib_draw(tmp_path):
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).resolve().parents[1]/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from relabel_threshold_figures import explicit_figure_labels
    with explicit_figure_labels():
        fig,ax=plt.subplots()
        ax.set_yticks([0],['v4_source_v3_1_A_locked'])
        fig.canvas.draw()
        assert ax.get_yticklabels()[0].get_text()=='V4 A - Original threshold (>0)'
        plt.close(fig)
