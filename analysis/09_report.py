
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
import pandas as pd
import config as cfg


def validate_inputs():
    """Kiểm tra các file cần thiết trước khi xuất báo cáo."""

    required_files = [
        cfg.REPORT_DIR / "rq_answers.md",
        cfg.REPORT_DIR / "chart_notes.md",
        cfg.TABLE_DIR / "chart_catalog.csv",
        cfg.FIG_DIR / "dashboard_static.png",
    ]

    missing_files = [
        path for path in required_files
        if not path.is_file()
    ]

    if missing_files:
        missing_text = "\n".join(
            str(path) for path in missing_files
        )
        raise FileNotFoundError(
            f"Thiếu các file đầu vào:\n{missing_text}"
        )

    print("[OK] Các file đầu vào tồn tại.")


def main():
    print("===== XUẤT BÁO CÁO EDA =====")

    # 1. Kiểm tra dữ liệu đầu vào
    validate_inputs()

    # 2. Đọc nội dung báo cáo bằng UTF-8
    rq_text = (
        cfg.REPORT_DIR / "rq_answers.md"
    ).read_text(encoding="utf-8")

    chart_text = (
        cfg.REPORT_DIR / "chart_notes.md"
    ).read_text(encoding="utf-8")

    notes = chart_text.split("\n## ")[1:]

    catalog = pd.read_csv(
        cfg.TABLE_DIR / "chart_catalog.csv",
        encoding="utf-8-sig"
    )

    # 3. Kiểm tra cấu trúc danh mục biểu đồ
    required_columns = {
        "n", "chart", "family", "file"
    }

    missing_columns = (
        required_columns - set(catalog.columns)
    )

    if missing_columns:
        raise ValueError(
            f"chart_catalog.csv thiếu cột: "
            f"{sorted(missing_columns)}"
        )

    if len(catalog) != 25:
        raise ValueError(
            f"Cần 25 biểu đồ, hiện có {len(catalog)}."
        )

    if len(notes) != len(catalog):
        raise ValueError(
            f"Số nhận xét ({len(notes)}) không khớp "
            f"số biểu đồ ({len(catalog)})."
        )

    # Kiểm tra ảnh của từng biểu đồ
    for filename in catalog["file"]:
        image_path = cfg.FIG_DIR / filename

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy biểu đồ: {image_path}"
            )

    print(f"[OK] Danh mục: {len(catalog)} biểu đồ.")
    print(f"[OK] Nhận xét: {len(notes)} phần.")
    print("[OK] Tất cả ảnh biểu đồ tồn tại.")

    # 4. Khởi tạo tài liệu Word
    d = Document()
    sec = d.sections[0]

    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.8)
    sec.right_margin = Inches(0.8)

    d.styles["Normal"].font.name = "Calibri"
    d.styles["Normal"].font.size = Pt(10)

    # 5. Tiêu đề báo cáo
    d.add_heading(
        "Phân tích mức độ phổ biến của GitHub Repository",
        0
    )

    d.add_paragraph(
        "IE313 | Báo cáo EDA và trực quan hóa | "
        "Bộ dữ liệu mới"
    )

    # 6. Dữ liệu và phương pháp
    d.add_heading("Dữ liệu và phương pháp", 1)

    d.add_paragraph(
        "11.926 repository, 40 cột gốc. "
        "Stars là chỉ tiêu chính; forks là chỉ tiêu bổ sung. "
        "Popularity có sẵn nhưng chưa xác minh công thức. "
        "Mẫu có ít nhất 612 stars, không đại diện toàn GitHub. "
        "Năm tạo chỉ mô tả cohort, không đo tăng trưởng stars. "
        "Các bảng numeric được kiểm tra bằng tái tạo log1p "
        "sau điền median và ba scaler. "
        "Ma trận sparse thiếu khóa dòng, chỉ phân tích "
        "tần suất và trọng số đặc trưng toàn mẫu. "
        "Không suy diễn nhân quả; độc lập giữa các repo "
        "cùng owner chưa được xác minh."
    )

    d.add_paragraph(
        "Quy trình Bài 4: câu hỏi, hiểu dữ liệu, "
        "thông điệp, chọn họa đồ, thiết kế. "
        "Bài 3: năm nhóm trực quan. "
        "Bài 5: hướng trung tâm, độ phân tán, "
        "hình dạng, tương quan, gom nhóm và ANOVA."
    )

    # 7. Câu hỏi nghiên cứu và kết quả
    for line in rq_text.splitlines():

        if line.startswith("## "):
            d.add_heading(line[3:], 2)

        elif line.strip() and not line.startswith("#"):
            d.add_paragraph(
                line.replace("**", "")
            )

    # 8. Xuất 25 biểu đồ và phần nhận xét
    for block, (_, row) in zip(
        notes, catalog.iterrows()
    ):
        chart_number = int(row["n"])
        chart_name = row["chart"]
        image_path = cfg.FIG_DIR / row["file"]

        d.add_page_break()

        d.add_heading(
            f"{chart_number:02d}. {chart_name}",
            1
        )

        d.add_paragraph(str(row["family"]))

        d.add_picture(
            str(image_path),
            width=Inches(6.3)
        )

        for line in block.splitlines()[1:]:

            if line.strip() and not line.startswith("*Họ"):
                d.add_paragraph(
                    line.strip()
                    .replace("**", "")
                    .replace("`", "")
                )

        print(
            f"[OK] Đã chèn biểu đồ "
            f"{chart_number:02d}: {chart_name}"
        )

    # 9. Dashboard và hướng dẫn tái lập
    d.add_page_break()
    d.add_heading("Dashboard và tái lập", 1)

    d.add_picture(
        str(cfg.FIG_DIR / "dashboard_static.png"),
        width=Inches(6.3)
    )

    d.add_paragraph(
        "Chạy python 00_run_all.py để tạo kết quả. "
        "Chạy python -m streamlit run 08_dashboard.py "
        "để mở localhost:8501. "
        "Bảng ANOVA và cụm trên dashboard là kết quả toàn mẫu. "
        "Các biểu đồ có bộ lọc; bản chuẩn hóa được trình bày "
        "riêng để giữ đúng đơn vị stars."
    )

    # 10. Lưu báo cáo Word
    cfg.REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        cfg.REPORT_DIR / "Bao_cao_EDA.docx"
    )

    try:
        d.save(str(output_path))

    except PermissionError as exc:
        raise PermissionError(
            "Không thể lưu báo cáo. "
            "Hãy đóng file Bao_cao_EDA.docx nếu đang mở."
        ) from exc

    print("=" * 60)
    print("[SUCCESS] Xuất báo cáo Word thành công.")
    print(f"Đường dẫn: {output_path.resolve()}")
    print(f"Số biểu đồ: {len(catalog)}")
    print("=" * 60)


if __name__ == "__main__":
    main()