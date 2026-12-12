from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import run_chromosome_pipeline
from panflat.local_sv_solver import run_shadow_comparison_on_graph
from panflat.models import BuildConfig
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq


def test_del_ambiguity_is_scoped_to_non_preserved_bases(tmp_path):
    b = SyntheticInputBuilder(tmp_path)
    shared = make_complex_seq(80, 987)
    for i, node in enumerate("LABXUR"):
        b.add_node(node, shared if node in "ABX" else make_complex_seq(80, 100 + i))

    def path(s):
        return [x + "+" for x in s]

    b.set_ref_path("Ref#1#Chr01", path("LABUUR"))
    b.add_path("Alt#1#Chr01", path("LXUUR"))
    b.add_path("Del#1#Chr01", path("LABR"))
    b.add_path("Overlap#1#Chr01", path("LUUR"))
    inputs = b.write()
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    prod = run_chromosome_pipeline(graph, cfg)
    shadow = run_shadow_comparison_on_graph(graph, cfg, prod_result=prod)
    for events in (prod.sv_events, shadow.shadow_del_events):
        dels = {
            (e.ref_start, e.ref_end): e
            for e in events
            if getattr(e, "event_type", "DEL") == "DEL"
        }
        assert dels[(240, 400)].genotypes["Ref#1"] == "0"
        assert dels[(240, 400)].genotypes["Alt#1"] == "0"
        assert dels[(240, 400)].genotypes["Del#1"] == "1"
        assert dels[(80, 240)].genotypes["Alt#1"] == "."
        assert dels[(80, 240)].genotypes["Overlap#1"] == "1"
