"""Chạy toàn bộ pipeline theo thứ tự 01 → 08 và ghi tổng kết.

    python analysis/00_run_all.py        (từ thư mục chứa analysis/, hoặc từ bên trong analysis/)

Dừng ngay khi một bước lỗi. Dashboard Streamlit: `streamlit run analysis/08_dashboard.py`.
"""
import subprocess
import sys
import time
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS_DIR))

import config as cfg  # noqa: E402

STEPS = [
    "01_load_validate.py",
    "02_data_quality.py",
    "03_descriptive_eda.py",
    "04_correlation.py",
    "05_visualization_25_charts.py",
    "06_group_analysis.py",
    "07_anova.py",
    "08_dashboard.py",
    "09_report.py",
]


def main() -> None:
    summary = []
    for step in STEPS:
        t0 = time.time()
        print(f"\n===== {step} =====", flush=True)
        res = subprocess.run([sys.executable, str(ANALYSIS_DIR / step)], cwd=ANALYSIS_DIR)
        dt = time.time() - t0
        summary.append(f"{step}: {'OK' if res.returncode == 0 else 'LỖI (mã ' + str(res.returncode) + ')'} ({dt:.1f}s)")
        if res.returncode != 0:
            print(f"LỖI ở {step}. Dừng pipeline.")
            (cfg.REPORT_DIR / "run_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
            sys.exit(res.returncode)
    (cfg.REPORT_DIR / "run_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\nHoàn tất toàn bộ pipeline. Xem analysis/outputs/.")


if __name__ == "__main__":
    main()
