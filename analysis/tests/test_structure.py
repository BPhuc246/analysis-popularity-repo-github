"""Kiểm tra cấu trúc theo đặc tả: tên file, thư mục, 25 biểu đồ, không đường dẫn cá nhân."""
import importlib
from pathlib import Path

import pytest

ANALYSIS = Path(__file__).resolve().parents[1]
REQUIRED_FILES = ["README.md", "requirements.txt", "config.py", "00_run_all.py", "01_load_validate.py",
                  "02_data_quality.py", "03_descriptive_eda.py", "04_correlation.py",
                  "05_visualization_25_charts.py", "06_group_analysis.py", "07_anova.py", "08_dashboard.py"]
CODE_FILES = REQUIRED_FILES[1:] + ["utils/logger.py", "utils/parsing.py", "utils/stats_tests.py",
                                    "utils/data_io.py", "utils/plotting.py", "utils/clustering.py"]


@pytest.mark.parametrize("name", REQUIRED_FILES)
def test_required_file_exists(name):
    assert (ANALYSIS / name).is_file(), name


def test_utils_is_a_package_folder():
    assert (ANALYSIS / "utils" / "__init__.py").is_file()


def test_output_folders_exist():
    for d in ["outputs/figures", "outputs/tables", "outputs/reports"]:
        assert (ANALYSIS / d).is_dir(), d


@pytest.mark.parametrize("name", CODE_FILES)
def test_no_personal_absolute_paths(name):
    text = (ANALYSIS / name).read_text(encoding="utf-8")
    for bad in ["/home/", "/mnt/", "C:\\", "/Users/"]:
        assert bad not in text, f"{name} chứa đường dẫn cá nhân {bad}"


def test_twenty_five_charts_five_per_family():
    mod = importlib.import_module("05_visualization_25_charts")
    charts = mod.CHARTS
    assert len(charts) == 25
    assert sorted(c["n"] for c in charts) == list(range(1, 26))
    families = {}
    for c in charts:
        families[c["family"]] = families.get(c["family"], 0) + 1
    assert set(families.values()) == {5} and len(families) == 5


def test_every_chart_has_required_notes():
    mod = importlib.import_module("05_visualization_25_charts")
    for c in mod.CHARTS:
        for key in ["question", "data", "why", "reading", "limits", "syntax", "file"]:
            assert c.get(key), (c["n"], key)


def test_config_paths_inside_analysis():
    cfg = importlib.import_module("config")
    for p in [cfg.RAW_FILE, cfg.FIG_DIR, cfg.TABLE_DIR, cfg.REPORT_DIR, *cfg.PROCESSED_FILES.values()]:
        assert Path(p).is_relative_to(ANALYSIS), p
