"""
tests/test_demo.py
Kiem thu tu dong ung dung Demo Streamlit (Stepper 3 buoc, luu trang thai giua cac buoc,
phien rong gamma_u = 0, che do 2-hop / SNA penalty, toan gian hang va cua so ma nguon).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "source_code"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import demo_ui  # noqa: E402

GATE_LABEL = "Cổng γ_u"
GATE_USER_4751 = 0.8351
RANK_1 = "#1/100"
NDCG_LABEL = "NDCG@10 (1-hop)"
NDCG_1HOP_INT8 = 0.4110
PLACES = 3
COMMA = ","
DOT = "."


def metric_map(at: AppTest) -> dict[str, str]:
    return {m.label: str(m.value) for m in at.metric}


def number(text: str) -> float:
    return float(text.replace(COMMA, DOT))



class CodeWalkthroughTests(unittest.TestCase):
    def test_all_code_scenes_parse_and_highlight_cleanly(self) -> None:
        self.assertEqual(set(demo_ui.STEP_CODE_SCENES.keys()), {1, 2, 3})
        for step_idx, scenes in demo_ui.STEP_CODE_SCENES.items():
            self.assertGreaterEqual(len(scenes), 3, f"Step {step_idx} should have >=3 code scenes")
            for sc in scenes:
                html_str = demo_ui.load_code_panel_html(str(SRC), step_idx, sc["id"])
                self.assertIn("cd-hl", html_str, f"No highlighted lines for {step_idx}/{sc['id']}")
                self.assertIn(sc["file"], html_str)

    def test_colorize_multiline_docstring_stays_string(self) -> None:
        line_open, q = demo_ui._colorize_line('    """', None)
        self.assertEqual(q, '"""')
        self.assertIn("vsc-str", line_open)
        line_mid, q2 = demo_ui._colorize_line("    for 1-hop and 2-hop", q)
        self.assertEqual(q2, '"""')
        self.assertNotIn("vsc-ctl", line_mid)
        self.assertNotIn("vsc-num", line_mid)
        line_close, q3 = demo_ui._colorize_line('    """', q2)
        self.assertIsNone(q3)
        self.assertIn("vsc-str", line_close)


class StreamlitDemoTests(unittest.TestCase):
    def test_end_to_end_flows_state_retention_and_empty_session(self) -> None:
        at = AppTest.from_file(str(SRC / "06_demo_streamlit.py"), default_timeout=30.0)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_uid"], 4751)
        self.assertFalse(at.session_state["show_code_qa"])

        metric_vals = [str(m.value) for m in at.metric]
        self.assertAlmostEqual(number(metric_map(at)[GATE_LABEL]), GATE_USER_4751, places=PLACES)
        self.assertTrue(any(RANK_1 in v for v in metric_vals), metric_vals)

        # Preset #3806 + add contrasting album + enable 2-hop + full catalog
        at.button(key="preset_rock_3806").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_uid"], 3806)

        at.button(key="btn_sim_contrast").click().run()
        at.checkbox(key="chk_use_2hop").check().run()
        at.checkbox(key="chk_sna_penalty").check().run()
        full_opt = [o for o in at.radio(key="rec_scope_mode").options if o.startswith("Khám phá Toàn Gian hàng")][0]
        at.radio(key="rec_scope_mode").set_value(full_opt).run()
        self.assertFalse(at.exception)
        saved_clicked = list(at.session_state["recent_clicked"])

        # Switch Step 1 -> Step 2 -> Step 3 -> Step 1 and verify widget state is preserved
        at.button(key="top_step_2").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["show_code_qa"])
        self.assertTrue(any("Nút Global Graph" in m.label for m in at.metric))

        at.button(key="footer_next_2").click().run()
        self.assertFalse(at.exception)
        self.assertAlmostEqual(number(metric_map(at)[NDCG_LABEL]), NDCG_1HOP_INT8, places=PLACES)

        at.button(key="top_step_1").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(list(at.multiselect(key="recent_multiselect").value), saved_clicked)
        self.assertEqual(at.number_input(key="manual_uid_num").value, 3806)
        self.assertTrue(at.checkbox(key="chk_use_2hop").value)
        self.assertTrue(at.checkbox(key="chk_sna_penalty").value)
        self.assertEqual(at.radio(key="rec_scope_mode").value, full_opt)

        # Empty device session must bypass TFLite: gamma_u = 0,0000 and Device-Cloud rank equals Cloud rank
        test_opt = [o for o in at.radio(key="rec_scope_mode").options if o.startswith("Kiểm chứng Tập Test")][0]
        at.radio(key="rec_scope_mode").set_value(test_opt).run()
        at.multiselect(key="recent_multiselect").set_value([]).run()
        self.assertFalse(at.exception)
        m_map = {m.label: m.value for m in at.metric}
        self.assertEqual(m_map["Cổng γ_u"], "0,0000")
        self.assertEqual(m_map["Device–Cloud"], m_map["Hạng Cloud"])
        self.assertEqual(len(at.warning), 0)

        # Close code drawer & reopen via header button
        at.button(key="close_code_popup").click().run()
        self.assertFalse(at.session_state["show_code_qa"])
        at.button(key="btn_toggle_code_hdr").click().run()
        self.assertTrue(at.session_state["show_code_qa"])


if __name__ == "__main__":
    unittest.main()
