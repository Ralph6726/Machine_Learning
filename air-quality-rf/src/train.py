"""Huấn luyện 3 mô hình (Linear Regression, CART, Random Forest) và khảo sát siêu tham số.

Chạy từ thư mục gốc dự án:
    python src/train.py

Kết quả được lưu vào thư mục results/:
    04_baseline_metrics.csv       Chỉ số của 3 mô hình mặc định (Train + Test)
    05_tuning_n_estimators.csv    Khảo sát số lượng cây (CV theo thời gian)
    06_tuning_max_depth.csv       Khảo sát độ sâu tối đa (CV theo thời gian)
    07_final_metrics.csv          Bảng so sánh cuối cùng (dùng cho mục 6 của README)
    08_feature_importance.csv     Độ quan trọng đặc trưng của Random Forest tối ưu
    best_params.json              Siêu tham số tối ưu cho từng biến mục tiêu
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.tree import DecisionTreeRegressor

from preprocess import DAC_TRUNG, MUC_TIEU, get_train_test

RANDOM_STATE = 42
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

N_ESTIMATORS_GRID = [10, 50, 100, 200, 300, 500]
MAX_DEPTH_GRID = list(range(2, 21)) + [None]
N_ESTIMATORS_MAC_DINH = 100  # dùng khi khảo sát max_depth
N_SPLITS_CV = 5


def tinh_chi_so(y_that, y_du_doan):
    """Trả về MAE, RMSE, R2."""
    return {
        "MAE": mean_absolute_error(y_that, y_du_doan),
        "RMSE": float(np.sqrt(mean_squared_error(y_that, y_du_doan))),
        "R2": r2_score(y_that, y_du_doan),
    }


def tao_mo_hinh_co_so():
    """3 mô hình cơ sở với cấu hình mặc định (CART không giới hạn độ sâu)."""
    return {
        "Linear Regression": LinearRegression(),
        "CART Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=N_ESTIMATORS_MAC_DINH, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def danh_gia_train_test(mo_hinh, X_tr, X_te, y_tr, y_te):
    """Huấn luyện và trả về chỉ số trên cả tập Train và Test."""
    mo_hinh.fit(X_tr, y_tr)
    kq = {}
    for ten_tap, X, y in [("Train", X_tr, y_tr), ("Test", X_te, y_te)]:
        for ten_chi_so, gia_tri in tinh_chi_so(y, mo_hinh.predict(X)).items():
            kq[f"{ten_chi_so} ({ten_tap})"] = gia_tri
    return kq


def khao_sat(X_tr, y_tr, gia_tri_khao_sat, ten_tham_so, tham_so_co_dinh):
    """Khảo sát một siêu tham số của Random Forest bằng TimeSeriesSplit trên tập Train.

    Trả về DataFrame gồm RMSE trung bình trên các fold (train và validation).
    """
    cv = TimeSeriesSplit(n_splits=N_SPLITS_CV)
    hang = []
    for gia_tri in gia_tri_khao_sat:
        tham_so = {**tham_so_co_dinh, ten_tham_so: gia_tri}
        rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **tham_so)
        kq = cross_validate(
            rf,
            X_tr,
            y_tr,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            return_train_score=True,
        )
        hang.append(
            {
                ten_tham_so: "None" if gia_tri is None else gia_tri,
                "RMSE_train_cv": -kq["train_score"].mean(),
                "RMSE_val_cv": -kq["test_score"].mean(),
                "RMSE_val_cv_std": kq["test_score"].std(),
            }
        )
    return pd.DataFrame(hang)


def chon_tot_nhat(bang, ten_tham_so):
    """Chọn giá trị có RMSE validation (CV) thấp nhất. Quyết định chỉ dựa trên CV, không dùng tập Test."""
    gia_tri = bang.loc[bang["RMSE_val_cv"].idxmin(), ten_tham_so]
    return None if gia_tri == "None" else int(gia_tri)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    baseline_rows, final_rows, tuning_n, tuning_d = [], [], [], []
    importance_rows, best_params = [], {}

    for muc_tieu in MUC_TIEU:
        print(f"\n===== Biến mục tiêu: {muc_tieu} =====")
        X_tr, X_te, y_tr, y_te = get_train_test(muc_tieu)
        print(f"Train: {len(X_tr)} mẫu | Test: {len(X_te)} mẫu")

        # 1) Mô hình cơ sở
        ket_qua_co_so = {}
        for ten, mo_hinh in tao_mo_hinh_co_so().items():
            chi_so = danh_gia_train_test(mo_hinh, X_tr, X_te, y_tr, y_te)
            ket_qua_co_so[ten] = chi_so
            baseline_rows.append({"Biến mục tiêu": muc_tieu, "Mô hình": ten, **chi_so})
            print(
                f"[Baseline] {ten:<24} "
                f"Test RMSE={chi_so['RMSE (Test)']:.3f}  R2={chi_so['R2 (Test)']:.3f}  "
                f"(Train R2={chi_so['R2 (Train)']:.3f})"
            )

        # 2) Khảo sát n_estimators (max_depth=None)
        print("Khảo sát n_estimators ...")
        bang_n = khao_sat(X_tr, y_tr, N_ESTIMATORS_GRID, "n_estimators", {"max_depth": None})
        bang_n.insert(0, "Biến mục tiêu", muc_tieu)
        tuning_n.append(bang_n)
        n_tot_nhat = chon_tot_nhat(bang_n, "n_estimators")

        # 3) Khảo sát max_depth (n_estimators=100)
        print("Khảo sát max_depth ...")
        bang_d = khao_sat(
            X_tr, y_tr, MAX_DEPTH_GRID, "max_depth", {"n_estimators": N_ESTIMATORS_MAC_DINH}
        )
        bang_d.insert(0, "Biến mục tiêu", muc_tieu)
        tuning_d.append(bang_d)
        d_tot_nhat = chon_tot_nhat(bang_d, "max_depth")

        best_params[muc_tieu] = {"n_estimators": n_tot_nhat, "max_depth": d_tot_nhat}
        print(f"Siêu tham số tối ưu (theo CV): n_estimators={n_tot_nhat}, max_depth={d_tot_nhat}")

        # 4) Random Forest tối ưu, đánh giá trên Test
        rf_tot = RandomForestRegressor(
            n_estimators=n_tot_nhat,
            max_depth=d_tot_nhat,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        chi_so_rf = danh_gia_train_test(rf_tot, X_tr, X_te, y_tr, y_te)
        print(
            f"[Tối ưu ] Random Forest            "
            f"Test RMSE={chi_so_rf['RMSE (Test)']:.3f}  R2={chi_so_rf['R2 (Test)']:.3f}"
        )

        for ten in ["Linear Regression", "CART Regressor"]:
            final_rows.append({"Biến mục tiêu": muc_tieu, "Mô hình": ten, **ket_qua_co_so[ten]})
        final_rows.append(
            {"Biến mục tiêu": muc_tieu, "Mô hình": "Random Forest Regressor (Tối ưu)", **chi_so_rf}
        )

        for ten_dac_trung, do_quan_trong in zip(DAC_TRUNG, rf_tot.feature_importances_):
            importance_rows.append(
                {"Biến mục tiêu": muc_tieu, "Đặc trưng": ten_dac_trung, "Độ quan trọng": do_quan_trong}
            )

    # Lưu kết quả
    pd.DataFrame(baseline_rows).to_csv(RESULTS_DIR / "04_baseline_metrics.csv", index=False)
    pd.concat(tuning_n).to_csv(RESULTS_DIR / "05_tuning_n_estimators.csv", index=False)
    pd.concat(tuning_d).to_csv(RESULTS_DIR / "06_tuning_max_depth.csv", index=False)
    pd.DataFrame(final_rows).to_csv(RESULTS_DIR / "07_final_metrics.csv", index=False)
    (
        pd.DataFrame(importance_rows)
        .sort_values(["Biến mục tiêu", "Độ quan trọng"], ascending=[True, False])
        .to_csv(RESULTS_DIR / "08_feature_importance.csv", index=False)
    )
    with open(RESULTS_DIR / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, ensure_ascii=False, indent=2)

    print(f"\nĐã lưu kết quả vào: {RESULTS_DIR}")


if __name__ == "__main__":
    main()