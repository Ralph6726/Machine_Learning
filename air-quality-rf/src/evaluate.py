"""Tổng hợp kết quả và vẽ biểu đồ đánh giá (chạy SAU train.py).

Chạy từ thư mục gốc dự án:
    python src/evaluate.py

Đầu vào  (do train.py tạo ra trong results/): 05, 06, 07, 08 và best_params.json
Đầu ra   (results/):
    09_tuning_curves.png       Đường cong khảo sát n_estimators và max_depth
    10_feature_importance.png  Độ quan trọng đặc trưng của Random Forest tối ưu
    11_pred_vs_actual.png      Dự đoán so với thực tế trên tập Test
    12_model_comparison.png    So sánh RMSE và R2 (Test) giữa 3 mô hình
    readme_table.md            Bảng Markdown để dán vào mục 6 của README
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # vẽ ra file, không cần cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from preprocess import MUC_TIEU, get_train_test
from train import RANDOM_STATE, tinh_chi_so

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

TEN_HIEN_THI = {
    "nong_do_co": "Nồng độ CO (mg/m³)",
    "nong_do_benzen": "Nồng độ Benzen (µg/m³)",
}
# Màu theo thứ tự cố định cho từng mô hình, dùng nhất quán ở mọi biểu đồ
MAU_MO_HINH = {
    "Linear Regression": "#4C78A8",
    "CART Regressor": "#F58518",
    "Random Forest Regressor (Tối ưu)": "#54A24B",
}
MAU_TRAIN, MAU_VAL = "#4C78A8", "#E45756"
MAU_TRUC = "#555555"


def thiet_lap_kieu():
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#999999",
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def doc_ket_qua():
    can_co = [
        "05_tuning_n_estimators.csv",
        "06_tuning_max_depth.csv",
        "07_final_metrics.csv",
        "08_feature_importance.csv",
        "best_params.json",
    ]
    thieu = [f for f in can_co if not (RESULTS_DIR / f).exists()]
    if thieu:
        raise FileNotFoundError(f"Thiếu {thieu} trong {RESULTS_DIR}. Hãy chạy `python src/train.py` trước.")
    with open(RESULTS_DIR / "best_params.json", encoding="utf-8") as f:
        best = json.load(f)
    return (
        # keep_default_na=False để chữ "None" của max_depth không bị đọc thành NaN
        pd.read_csv(RESULTS_DIR / "05_tuning_n_estimators.csv", keep_default_na=False),
        pd.read_csv(RESULTS_DIR / "06_tuning_max_depth.csv", keep_default_na=False),
        pd.read_csv(RESULTS_DIR / "07_final_metrics.csv"),
        pd.read_csv(RESULTS_DIR / "08_feature_importance.csv"),
        best,
    )


def ve_duong_cong_tham_so(bang_n, bang_d, best):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for hang, mt in enumerate(MUC_TIEU):
        for cot, (bang, ten_tham_so, nhan_x) in enumerate(
            [(bang_n, "n_estimators", "Số lượng cây (n_estimators)"), (bang_d, "max_depth", "Độ sâu tối đa (max_depth)")]
        ):
            ax = axes[hang, cot]
            b = bang[bang["Biến mục tiêu"] == mt].reset_index(drop=True)
            x = np.arange(len(b))
            ax.plot(x, b["RMSE_train_cv"], color=MAU_TRAIN, lw=2, marker="o", ms=5, label="Train (CV)")
            ax.plot(x, b["RMSE_val_cv"], color=MAU_VAL, lw=2, marker="o", ms=5, label="Validation (CV)")
            ax.fill_between(
                x,
                b["RMSE_val_cv"] - b["RMSE_val_cv_std"],
                b["RMSE_val_cv"] + b["RMSE_val_cv_std"],
                color=MAU_VAL,
                alpha=0.12,
                lw=0,
            )
            gia_tri_tot = best[mt][ten_tham_so]
            nhan_tot = "None" if gia_tri_tot is None else str(gia_tri_tot)
            vi_tri = b.index[b[ten_tham_so].astype(str) == nhan_tot]
            if len(vi_tri):
                ax.axvline(vi_tri[0], color=MAU_TRUC, ls="--", lw=1)
                ax.annotate(
                    f"tối ưu = {nhan_tot}",
                    (vi_tri[0], ax.get_ylim()[1]),
                    xytext=(4, -12),
                    textcoords="offset points",
                    fontsize=9,
                    color=MAU_TRUC,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(
                b[ten_tham_so].astype(str),
                fontsize=8,
                rotation=45 if ten_tham_so == "max_depth" else 0,
            )
            ax.set_xlabel(nhan_x)
            ax.set_ylabel("RMSE")
            ax.set_title(f"{TEN_HIEN_THI[mt]} - {ten_tham_so}")
            if hang == 0 and cot == 0:
                ax.legend(loc="center right")
    fig.suptitle("Khảo sát siêu tham số Random Forest (TimeSeriesSplit, 5 fold)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "09_tuning_curves.png")
    plt.close(fig)


def ve_do_quan_trong(importance):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mt in zip(axes, MUC_TIEU):
        b = importance[importance["Biến mục tiêu"] == mt].sort_values("Độ quan trọng")
        ax.barh(b["Đặc trưng"], b["Độ quan trọng"], color="#54A24B", height=0.6)
        for y, v in enumerate(b["Độ quan trọng"]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color="#333333")
        ax.set_title(TEN_HIEN_THI[mt])
        ax.set_xlabel("Độ quan trọng (feature_importances_)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, b["Độ quan trọng"].max() * 1.15)
    fig.suptitle("Độ quan trọng đặc trưng - Random Forest tối ưu", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "10_feature_importance.png")
    plt.close(fig)


def ve_du_doan_vs_thuc_te(best):
    """Huấn luyện lại Random Forest với tham số tối ưu để lấy dự đoán trên tập Test."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), gridspec_kw={"width_ratios": [1, 1.6]})
    for hang, mt in enumerate(MUC_TIEU):
        X_tr, X_te, y_tr, y_te = get_train_test(mt)
        rf = RandomForestRegressor(
            n_estimators=best[mt]["n_estimators"],
            max_depth=best[mt]["max_depth"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ).fit(X_tr, y_tr)
        du_doan = rf.predict(X_te)
        cs = tinh_chi_so(y_te, du_doan)

        ax = axes[hang, 0]
        ax.scatter(y_te, du_doan, s=8, alpha=0.35, color="#54A24B", linewidths=0)
        gioi_han = [min(y_te.min(), du_doan.min()), max(y_te.max(), du_doan.max())]
        ax.plot(gioi_han, gioi_han, color=MAU_TRUC, ls="--", lw=1.2, label="Dự đoán = Thực tế")
        ax.set_xlabel("Giá trị thực")
        ax.set_ylabel("Giá trị dự đoán")
        ax.set_title(f"{TEN_HIEN_THI[mt]}\nR² = {cs['R2']:.3f} | RMSE = {cs['RMSE']:.3f}")
        ax.legend(loc="upper left")

        ax = axes[hang, 1]
        n_hien_thi = min(300, len(y_te))
        x = np.arange(n_hien_thi)
        ax.plot(x, y_te.to_numpy()[:n_hien_thi], color=MAU_TRUC, lw=1.4, label="Thực tế")
        ax.plot(x, du_doan[:n_hien_thi], color="#54A24B", lw=1.4, label="Dự đoán (RF)")
        ax.set_xlabel(f"Thứ tự giờ trong tập Test ({n_hien_thi} giờ đầu)")
        ax.set_ylabel(TEN_HIEN_THI[mt])
        ax.set_title("Chuỗi thời gian trên tập Test", loc="left")
        # Chú thích đặt phía trên khung vẽ để không đè lên đường dữ liệu
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "11_pred_vs_actual.png")
    plt.close(fig)


def ve_so_sanh_mo_hinh(final):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for cot, mt in enumerate(MUC_TIEU):
        b = final[final["Biến mục tiêu"] == mt]
        for hang, (chi_so, nhan) in enumerate([("RMSE (Test)", "RMSE (thấp hơn là tốt hơn)"), ("R2 (Test)", "R² (cao hơn là tốt hơn)")]):
            ax = axes[hang, cot]
            ten = b["Mô hình"].tolist()
            gia_tri = b[chi_so].tolist()
            vi_tri = np.arange(len(ten))
            ax.bar(vi_tri, gia_tri, color=[MAU_MO_HINH[t] for t in ten], width=0.55)
            for i, v in enumerate(gia_tri):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(vi_tri)
            ax.set_xticklabels([t.replace(" (Tối ưu)", "\n(Tối ưu)").replace(" Regressor", "\nRegressor").replace("Linear Regression", "Linear\nRegression") for t in ten], fontsize=9)
            ax.set_ylabel(nhan)
            ax.set_title(TEN_HIEN_THI[mt] if hang == 0 else "")
            ax.grid(axis="x", visible=False)
            ax.set_ylim(min(0, min(gia_tri) * 1.1), max(gia_tri) * 1.15)
    fig.suptitle("So sánh mô hình trên tập Test", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "12_model_comparison.png")
    plt.close(fig)


def tao_bang_readme(final):
    """Sinh bảng Markdown đúng định dạng mục 6 của README."""
    dong = [
        "| Biến mục tiêu | Mô hình | MAE (Test) | RMSE (Test) | $R^2$ (Test) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for mt in MUC_TIEU:
        b = final[final["Biến mục tiêu"] == mt].reset_index(drop=True)
        for i, r in b.iterrows():
            ten_mt = f"**{TEN_HIEN_THI[mt].split(' (')[0]} (`{mt}`)**" if i == 0 else ""
            ten_mo_hinh = f"**{r['Mô hình']}**" if "Tối ưu" in r["Mô hình"] else r["Mô hình"]
            dong.append(
                f"| {ten_mt} | {ten_mo_hinh} | {r['MAE (Test)']:.3f} | {r['RMSE (Test)']:.3f} | {r['R2 (Test)']:.3f} |"
            )
    bang = "\n".join(dong)
    (RESULTS_DIR / "readme_table.md").write_text(bang + "\n", encoding="utf-8")
    return bang


def main():
    thiet_lap_kieu()
    bang_n, bang_d, final, importance, best = doc_ket_qua()

    ve_duong_cong_tham_so(bang_n, bang_d, best)
    ve_do_quan_trong(importance)
    ve_du_doan_vs_thuc_te(best)
    ve_so_sanh_mo_hinh(final)

    print("Bảng kết quả (dán vào mục 6 của README):\n")
    print(tao_bang_readme(final))

    print("\nSiêu tham số tối ưu:")
    for mt, tham_so in best.items():
        print(f"  {mt}: {tham_so}")

    print("\nTop 3 đặc trưng quan trọng nhất:")
    for mt in MUC_TIEU:
        top = importance[importance["Biến mục tiêu"] == mt].nlargest(3, "Độ quan trọng")
        print(f"  {mt}: " + ", ".join(f"{r['Đặc trưng']} ({r['Độ quan trọng']:.3f})" for _, r in top.iterrows()))

    print(f"\nĐã lưu biểu đồ và bảng vào: {RESULTS_DIR}")


if __name__ == "__main__":
    main()