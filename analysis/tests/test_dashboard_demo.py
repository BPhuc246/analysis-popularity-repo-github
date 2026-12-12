"""Regression checks for the demo dashboard, using the supplied project data.

Run from analysis: python -m unittest discover -s tests -p test_dashboard_demo.py -v
Requires the project requirements, including Streamlit. No pytest dependency.
"""
from pathlib import Path
import ast
import importlib.util
import sys
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "dashboard" / "app.py"
SPEC = importlib.util.spec_from_file_location("ie313_demo_under_test", APP_PATH)
app = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = app
SPEC.loader.exec_module(app)


class DataAndStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = app.read_bundle(ROOT)
        cls.df = cls.bundle["data"]

    def tearDown(self):
        plt.close("all")

    def test_supplied_ids_and_target_are_preserved(self):
        self.assertEqual(len(self.df), 11926)
        self.assertTrue(self.df.repo_id.is_unique)
        source = self.bundle["features"].set_index("repo_id")
        loaded = self.df.set_index("repo_id")
        pd.testing.assert_series_equal(loaded.popularity.sort_index(), source.popularity.sort_index())
        self.assertEqual((loaded.primary_language == "Unknown").sum(), 941)
        self.assertEqual((loaded.license_key == "none").sum(), 1635)

    def test_join_uses_repo_id_after_features_are_reordered(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "data" / "processed"
            processed.mkdir(parents=True)
            self.bundle["clean"].to_csv(processed / "github_clean.csv", index=False)
            reversed_features = self.bundle["features"].iloc[::-1]
            reversed_features.to_csv(processed / "github_features.csv", index=False)
            reordered = app.read_bundle(root)["data"].set_index("repo_id")
            expected = self.bundle["clean"].set_index("repo_id")
            pd.testing.assert_series_equal(
                reordered.star_count.sort_index(), expected.star_count.sort_index())
            pd.testing.assert_series_equal(
                reordered.topics.sort_index(), expected.topics.sort_index())

    def test_filter_does_not_rerank_target_or_hide_single_language(self):
        selected = app.apply_filters(self.df, languages=["Python"])
        self.assertEqual(len(selected), 3831)
        self.assertAlmostEqual(selected.popularity.mean(), 0.5137363651155501, places=10)
        self.assertAlmostEqual(selected.popularity.median(), 0.498134328358209, places=10)
        original = self.df.set_index("repo_id").loc[selected.repo_id, "popularity"]
        np.testing.assert_array_equal(original.to_numpy(), selected.popularity.to_numpy())
        chart = app.make_gallery_chart(selected, 11)
        self.assertIsNotNone(chart["fig"])
        self.assertEqual(len(chart["table"]), 1)
        self.assertEqual(len(chart["fig"].axes[0].patches), 1)
        self.assertIn("một nhóm", chart["why"])

    def test_topic_counts_are_repo_coverage_with_correct_denominator(self):
        summary = app.topic_summary(self.df).set_index("topic")
        self.assertEqual(summary.loc["ai", "repositories"], 1420)
        self.assertAlmostEqual(summary.loc["ai", "coverage_pct"], 1420 / 11926 * 100, places=10)
        self.assertEqual(len(summary), 18401)
        self.assertEqual(self.df._topics.map(bool).sum(), 11797)
        self.assertEqual(app.parse_topics('["ai", "ai", " llm "]'), ("ai", "llm"))
        selected = app.apply_filters(self.df, topic=" AI ")
        self.assertEqual(len(selected), 1420)
        self.assertTrue(selected._topics.map(lambda tags: "ai" in tags).all())
        self.assertFalse(app.apply_filters(self.df, topic="this-topic-is-not-in-the-data").shape[0])

    def test_descriptive_matches_supplied_statistics(self):
        calculated = app.describe_numeric(self.df, ["size_kb", "popularity"]).set_index("variable")
        supplied = pd.read_csv(ROOT / "outputs/tables/descriptive.csv", index_col=0)
        for col in ["size_kb", "popularity"]:
            for metric in ["mean", "std", "variance", "iqr", "skew"]:
                self.assertAlmostEqual(calculated.loc[col, metric], supplied.loc[col, metric],
                                       delta=max(abs(supplied.loc[col, metric]) * 1e-10, 1e-10))

    def test_correlations_respect_pairwise_missing_values(self):
        result = app.correlation_table(self.df, ["subscribers_count", "issue_close_ratio", "pr_merge_ratio"])
        result = result.set_index("variable")
        self.assertEqual(result.loc["issue_close_ratio", "n"], 11401)
        self.assertEqual(result.loc["pr_merge_ratio", "n"], 10937)
        self.assertAlmostEqual(result.loc["subscribers_count", "spearman"], 0.610663, places=5)
        singleton = app.correlation_table(self.df.iloc[:1], ["size_kb"])
        self.assertTrue(pd.isna(singleton.iloc[0].spearman))

    def test_anova_matches_notebook_and_welch_matches_scipy(self):
        result = app.compute_anova(self.df)
        supplied = pd.read_csv(ROOT / "outputs/tables/anova.csv").iloc[0]
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["n"], 8533)
        self.assertIn("Unknown", result["groups"].group.tolist())
        for key in ["F", "p", "Levene_p", "Kruskal_p", "eta_squared"]:
            self.assertAlmostEqual(result[key], supplied[key], delta=max(abs(supplied[key])*1e-8, 1e-20))
        # New SciPy supports equal_var=False; older supported versions may not.
        import inspect
        if "equal_var" in inspect.signature(stats.f_oneway).parameters:
            welch = stats.f_oneway(*result["samples"], equal_var=False)
            self.assertAlmostEqual(result["Welch_F"], welch.statistic, places=9)
            self.assertAlmostEqual(result["Welch_p"], welch.pvalue, delta=max(welch.pvalue*1e-9, 1e-25))

    def test_empty_and_small_samples_have_explicit_states(self):
        empty = app.apply_filters(self.df, popularity=(0.0, 0.0))
        self.assertTrue(empty.empty)
        self.assertTrue(app.topic_summary(empty).empty)
        self.assertEqual(app.compute_anova(empty)["status"], "insufficient")
        single_language = app.apply_filters(self.df, languages=["Python"])
        self.assertEqual(app.compute_anova(single_language)["status"], "insufficient")
        single = app.apply_filters(self.df, languages=["NSIS"])
        self.assertEqual(len(single), 1)
        self.assertEqual(app.compute_anova(single)["status"], "insufficient")
        self.assertEqual(app.compute_clustering(single)["status"], "insufficient")
        for i in range(1, 26):
            with self.subTest(chart=i):
                chart = app.make_gallery_chart(empty, i)
                self.assertIsNone(chart["fig"])
                self.assertTrue(chart["reading"])

    def test_all_25_charts_have_explanation_and_executable_syntax(self):
        self.assertEqual(len(app.GALLERY_SPECS), 25)
        for i in range(1, 26):
            with self.subTest(chart=i):
                chart = app.make_gallery_chart(self.df, i)
                self.assertIsNotNone(chart["fig"])
                for key in ["title", "purpose", "reading", "why", "syntax"]:
                    self.assertTrue(chart[key], f"Chart {i}: {key} is empty")
                compact = app.compact_plot_syntax(chart["syntax"])
                self.assertTrue(compact)
                ast.parse(compact)  # Excerpt remains valid Python syntax, even with a for block.
                self.assertTrue(any(name in compact for name in [".hist(", ".scatter(", ".bar(", ".barh(", ".pie(", ".plot("]))
                self.assertTrue(app.figure_annotation(chart["fig"]))
                context = {"df": self.df.copy()}
                exec(compile(chart["syntax"], f"chart_{i}_shown_syntax", "exec"), context)
                self.assertIn("fig", context)
                plt.close("all")

    def test_chart_denominators_and_cohort_counts(self):
        histogram = app.make_gallery_chart(self.df, 2)
        self.assertEqual(histogram["table"].repository_count.sum(), 11926)
        composition = app.make_gallery_chart(self.df, 16)
        self.assertEqual(composition["table"].repository_count.sum(), 11926)
        self.assertAlmostEqual(composition["table"].share_pct.sum(), 100, places=10)
        cohort = app.make_gallery_chart(self.df, 21)["table"].set_index("year")
        self.assertEqual(cohort["count"].to_dict(), {2023: 1000, 2024: 3984, 2025: 3986, 2026: 2956})
        log_chart = app.make_gallery_chart(self.df, 2, log_view=True)
        self.assertEqual(log_chart["table"].repository_count.sum(), 11926)
        self.assertIn("log1p", log_chart["fig"].axes[0].get_xlabel())


class StreamlitInteractionTests(unittest.TestCase):
    @staticmethod
    def visible_elements(node, element_type):
        """Exclude expandable content: it must not count as always-visible syntax."""
        if getattr(node, "type", "") == "expander":
            return []
        elements = [node] if getattr(node, "type", "") == element_type else []
        for child in getattr(node, "children", {}).values():
            elements.extend(StreamlitInteractionTests.visible_elements(child, element_type))
        return elements

    def make_app(self):
        test = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
        self.assertFalse(test.exception, [e.message for e in test.exception])
        return test

    def test_all_menu_sections_render_and_have_explanatory_content(self):
        test = self.make_app()
        for page in app.NAV_ITEMS:
            with self.subTest(page=page):
                test.radio(key="page").set_value(page).run()
                self.assertFalse(test.exception, [e.message for e in test.exception])
                if page != "Kết luận":
                    self.assertTrue(any("Đọc hình và số liệu" in m.value for m in test.markdown))
                    figures = self.visible_elements(test.main, "imgs")
                    visible_code = self.visible_elements(test.main, "code")
                    self.assertEqual(len(visible_code), len(figures), f"Missing visible syntax: {page}")
                    captions = self.visible_elements(test.main, "caption")
                    for label in ["Mục đích.", "Chú thích hình.", "Phạm vi và nguồn."]:
                        self.assertEqual(sum(label in c.value for c in captions), len(figures), f"Missing {label}: {page}")

    def test_all_gallery_families_show_visible_syntax_without_opening_expanders(self):
        test = self.make_app()
        test.radio(key="page").set_value("25 biểu đồ").run()
        test.checkbox(key="gallery_all").check().run()
        for family in app.G_FAMILIES:
            with self.subTest(family=family):
                test.radio(key="gallery_family").set_value(family).run()
                self.assertFalse(test.exception, [e.message for e in test.exception])
                self.assertEqual(len(self.visible_elements(test.main, "imgs")), 5)
                self.assertEqual(len(self.visible_elements(test.main, "code")), 5)
                labels = self.visible_elements(test.main, "markdown")
                self.assertEqual(sum("Cú pháp vẽ chính" in m.value for m in labels), 5)

    def test_word_download_appears_only_for_existing_relative_report(self):
        from docx import Document
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = (
                "import importlib.util\nfrom pathlib import Path\n"
                f"spec = importlib.util.spec_from_file_location('report_button_fixture', {str(APP_PATH)!r})\n"
                "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\n"
                f"module.render_report_download(Path({str(root)!r}))\n"
            )
            missing = AppTest.from_string(script, default_timeout=15).run()
            self.assertFalse(missing.exception)
            self.assertEqual(len(missing.get("download_button")), 0)
            report = root / "outputs" / "reports" / "eda.docx"
            report.parent.mkdir(parents=True)
            document = Document()
            document.add_paragraph("Report download test fixture")
            document.save(report)
            present = AppTest.from_string(script, default_timeout=15).run()
            self.assertFalse(present.exception, [e.message for e in present.exception])
            buttons = present.get("download_button")
            self.assertEqual(len(buttons), 1)
            self.assertEqual(buttons[0].proto.label, "Tải báo cáo EDA (.docx)")
            self.assertTrue(any("Báo cáo Word là kết quả toàn mẫu" in c.value for c in present.caption))

    def test_single_language_chart_empty_state_and_reset(self):
        test = self.make_app()
        test.multiselect(key="langs").set_value(["Python"]).run()
        self.assertFalse(test.exception, [e.message for e in test.exception])
        self.assertTrue(any("Ngôn ngữ chính trong mẫu đang xem" == s.value for s in test.subheader))
        self.assertTrue(any("một nhóm" in m.value for m in test.markdown))
        test.radio(key="page").set_value("25 biểu đồ").run()
        test.radio(key="gallery_family").set_value(app.G_FAMILIES[2]).run()
        test.selectbox(key="gallery_chart_2").set_value(11).run()
        self.assertFalse(test.exception, [e.message for e in test.exception])
        self.assertTrue(any("một nhóm" in m.value for m in test.markdown))
        test.slider(key="pop").set_range(0.0, 0.0).run()
        self.assertFalse(test.exception, [e.message for e in test.exception])
        self.assertTrue(any("Không có repository" in w.value for w in test.warning))
        button = next(b for b in test.button if b.label == "Đặt lại bộ lọc")
        button.click().run()
        self.assertFalse(test.exception, [e.message for e in test.exception])
        self.assertEqual(test.multiselect(key="langs").value, [])
        self.assertEqual(tuple(test.slider(key="pop").value), (0.0, 1.0))

    def test_empty_and_singleton_filters_do_not_break_other_pages(self):
        test = self.make_app()
        test.slider(key="pop").set_range(0.0, 0.0).run()
        for page in app.NAV_ITEMS:
            with self.subTest(scope="empty", page=page):
                test.radio(key="page").set_value(page).run()
                self.assertFalse(test.exception, [e.message for e in test.exception])
        next(b for b in test.button if b.label == "Đặt lại bộ lọc").click().run()
        test.multiselect(key="langs").set_value(["NSIS"]).run()
        for page in app.NAV_ITEMS:
            with self.subTest(scope="one repository", page=page):
                test.radio(key="page").set_value(page).run()
                self.assertFalse(test.exception, [e.message for e in test.exception])


if __name__ == "__main__":
    unittest.main(verbosity=2)
