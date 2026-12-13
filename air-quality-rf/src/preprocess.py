"""Đọc, làm sạch và chia tập dữ liệu Air Quality (UCI #360).

Cách dùng:
    python src/preprocess.py          # in thống kê khuyết thiếu và kích thước các tập
    from preprocess import get_train_test
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "AirQualityUCI.csv"

# Ánh xạ tên cột gốc -> tên biến không dấu dùng trong code
COT_DOI_TEN = {
    "PT08.S1(CO)": "cb_s1_co",
    "PT08.S2(NMHC)": "cb_s2_nmhc",
    "PT08.S3(NOx)": "cb_s3_nox",
    "PT08.S4(NO2)": "cb_s4_no2",
    "PT08.S5(O3)": "cb_s5_o3",
    "T": "nhiet_do",
    "RH": "do_am_tuong_doi",
    "AH": "do_am_tuyet_doi",
    "CO(GT)": "nong_do_co",
    "C6H6(GT)": "nong_do_benzen",
}

DAC_TRUNG = [
    "cb_s1_co",
    "cb_s2_nmhc",
    "cb_s3_nox",
    "cb_s4_no2",
    "cb_s5_o3",
    "nhiet_do",
    "do_am_tuong_doi",
    "do_am_tuyet_doi",
    "gio",
    "thang",
]
MUC_TIEU = ["nong_do_co", "nong_do_benzen"]

GIA_TRI_KHUYET = -200  # UCI dùng -200 để đánh dấu giá trị khuyết thiếu


def load_clean(path=DATA_PATH):
    """Đọc CSV, bỏ cột/dòng trống, đổi -200 thành NaN, đổi tên cột, tạo đặc trưng thời gian."""
    # File gốc dùng dấu ';' phân tách cột và dấu ',' cho số thập phân
    df = pd.read_csv(path, sep=";", decimal=",")
    df = df.dropna(how="all").dropna(axis=1, how="all")

    df = df.replace(GIA_TRI_KHUYET, np.nan)

    thoi_gian = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H.%M.%S",
    )
    df = df.rename(columns=COT_DOI_TEN)
    df["thoi_gian"] = thoi_gian
    df["gio"] = thoi_gian.dt.hour
    df["thang"] = thoi_gian.dt.month

    cot_giu = ["thoi_gian"] + DAC_TRUNG + MUC_TIEU
    df = df[cot_giu].sort_values("thoi_gian").reset_index(drop=True)
    return df


def get_train_test(muc_tieu, test_size=0.2, path=DATA_PATH):
    """Chia Train/Test theo thứ tự thời gian (không xáo trộn) cho một biến mục tiêu.

    Trả về: X_train, X_test, y_train, y_test
    """
    if muc_tieu not in MUC_TIEU:
        raise ValueError(f"muc_tieu phải là một trong {MUC_TIEU}")

    df = load_clean(path)
    df = df.dropna(subset=DAC_TRUNG + [muc_tieu]).reset_index(drop=True)

    moc_cat = int(len(df) * (1 - test_size))
    train, test = df.iloc[:moc_cat], df.iloc[moc_cat:]
    return (
        train[DAC_TRUNG],
        test[DAC_TRUNG],
        train[muc_tieu],
        test[muc_tieu],
    )


if __name__ == "__main__":
    df = load_clean()
    print(f"Kích thước sau khi đọc: {df.shape}")
    print(f"Khoảng thời gian: {df['thoi_gian'].min()} -> {df['thoi_gian'].max()}")
    print("\nTỷ lệ khuyết thiếu theo cột (%):")
    print((df.isna().mean() * 100).round(1).to_string())

    for mt in MUC_TIEU:
        X_tr, X_te, y_tr, y_te = get_train_test(mt)
        print(f"\n[{mt}] Train: {X_tr.shape[0]} mẫu | Test: {X_te.shape[0]} mẫu")