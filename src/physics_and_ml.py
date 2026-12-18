import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Klasör yapısını garantile
os.makedirs("data", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)
os.makedirs("outputs/synthetic_moon", exist_ok=True)

SYNODIC_MONTH = 29.53059  # Sinodik ay süresi (gün)

# 1. FİZİKSEL / TRİGONOMETRİK MODEL (First-Principles)
def theoretical_illumination(day_index):
    """
    Güneş-Dünya-Ay faz açısına (alpha) bağlı teorik aydınlanma yüzdesini hesaplar.
    """
    phase_angle = (2 * np.pi * np.asarray(day_index)) / SYNODIC_MONTH
    k = (1 - np.cos(phase_angle)) / 2.0
    return k * 100.0

# 2. FİZİK TABANLI ÖZELLİK ÇIKARICI (Trigonometrik ML için)
def trig_features(days):
    omega = (2 * np.pi) / SYNODIC_MONTH
    days_arr = np.asarray(days).reshape(-1, 1)
    return np.hstack([np.sin(omega * days_arr), np.cos(omega * days_arr)])

# 3. SENTETİK AY GÖRÜNTÜSÜ ÜRETİCİ
def generate_synthetic_moon(illumination_pct, waxing=1, size=400, save_path="outputs/synthetic_moon/predicted_moon.png"):
    """
    Tahmin edilen aydınlanma yüzdesi ve evre yönüne (1: büyüyen, -1: küçülen)
    göre sentetik Ay görüntüsü oluşturur.
    """
    img = np.zeros((size, size), dtype=np.uint8)
    center = size // 2
    radius = int(size * 0.4)
    k = np.clip(illumination_pct / 100.0, 0.0, 1.0)

    y, x = np.ogrid[:size, :size]
    dx = (x - center) / radius
    dy = (y - center) / radius
    inside_disk = (dx**2 + dy**2) <= 1.0

    # Terminator elips sınırı
    terminator_x = np.cos(np.arccos(2 * k - 1)) * np.sqrt(np.maximum(0, 1 - dy**2))

    if waxing == 1:  # Büyüyen Ay (Sağ taraf aydınlık)
        lit_mask = inside_disk & (dx >= -terminator_x)
    else:             # Küçülen Ay (Sol taraf aydınlık)
        lit_mask = inside_disk & (dx <= terminator_x)

    img[lit_mask] = 245  # Aydınlık yüzey
    img[inside_disk & (~lit_mask)] = 20  # Karanlık yüzey (Earthshine efekti)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    cv2.imwrite(save_path, img)

# 4. ANA ANALİZ, MODEL YARIŞI VE RAPORLAMA
def run_full_pipeline(target_day=None):
    csv_path = "data/lunar_empirical_data.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"'{csv_path}' bulunamadı! Önce 'python3 src/image_processing.py' komutunu çalıştır."
        )

    df = pd.read_csv(csv_path)
    df = df.sort_values("day_index").reset_index(drop=True)

    X = df[["day_index"]].values
    y = df["illumination_pct"].values
    days_flat = df["day_index"].values

    # ---------------------------------------------------------
    # A) TÜM VERİ ÜZERİNDE EĞİTİM (In-Sample Fit)
    # ---------------------------------------------------------
    y_theo = theoretical_illumination(days_flat)

    poly = PolynomialFeatures(degree=3)
    poly_model = LinearRegression().fit(poly.fit_transform(X), y)
    y_pred_poly = np.clip(poly_model.predict(poly.fit_transform(X)), 0, 100)

    trig_model = LinearRegression().fit(trig_features(X), y)
    y_pred_trig = np.clip(trig_model.predict(trig_features(X)), 0, 100)

    # ---------------------------------------------------------
    # B) GELECEK TAHMİN TESTİ (İlk 24 günle eğit, son 7 günü tahmin et)
    # ---------------------------------------------------------
    split_idx = min(24, len(df) - 3)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    poly_val = LinearRegression().fit(poly.fit_transform(X_train), y_train)
    test_pred_poly = np.clip(poly_val.predict(poly.fit_transform(X_test)), 0, 100)

    trig_val = LinearRegression().fit(trig_features(X_train), y_train)
    test_pred_trig = np.clip(trig_val.predict(trig_features(X_test)), 0, 100)

    # ---------------------------------------------------------
    # C) KARŞILAŞTIRMALI METRİK TABLOSU (MAE & RMSE)
    # ---------------------------------------------------------
    metrics_df = pd.DataFrame({
        "Model": [
            "1. Teorik Fiziksel Model (First-Principles)",
            "2. Saf Polynomial Regression (Deg=3)",
            "3. Physics-Informed Trigonometrik ML"
        ],
        "Tüm Veri MAE (%)": [
            mean_absolute_error(y, y_theo),
            mean_absolute_error(y, y_pred_poly),
            mean_absolute_error(y, y_pred_trig)
        ],
        "Tüm Veri RMSE (%)": [
            root_mean_squared_error(y, y_theo),
            root_mean_squared_error(y, y_pred_poly),
            root_mean_squared_error(y, y_pred_trig)
        ],
        "Gelecek 7 Gün Tahmin MAE (%)": [
            mean_absolute_error(y_test, theoretical_illumination(X_test.flatten())),
            mean_absolute_error(y_test, test_pred_poly),
            mean_absolute_error(y_test, test_pred_trig)
        ],
        "Gelecek 7 Gün Tahmin RMSE (%)": [
            root_mean_squared_error(y_test, theoretical_illumination(X_test.flatten())),
            root_mean_squared_error(y_test, test_pred_poly),
            root_mean_squared_error(y_test, test_pred_trig)
        ]
    })

    print("\n" + "="*82)
    print("AY EVRESİ MODEL PERFORMANS VE HATA ANALİZİ TABLOSU")
    print("="*82)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("="*82)

    # ---------------------------------------------------------
    # D) İSTENİLEN GÜN İÇİN TAHMİN VE SENTETİK GÖRÜNTÜ
    # ---------------------------------------------------------
    if target_day is None:
        target_day = int(days_flat.max()) + 1

    pred_trig_target = np.clip(trig_model.predict(trig_features([target_day]))[0], 0, 100)
    pred_poly_target = np.clip(poly_model.predict(poly.transform([[target_day]]))[0], 0, 100)
    theo_target = theoretical_illumination(target_day)

    cycle_pos = target_day % SYNODIC_MONTH
    waxing_target = 1 if cycle_pos <= (SYNODIC_MONTH / 2.0) else -1

    print(f"\n--- HEDEF GÜN ({target_day}. GÜN) TAHMİN SONUÇLARI ---")
    print(f"Teorik Fiziksel Beklenti       : %{theo_target:.2f}")
    print(f"Physics-Informed (Trig) Tahmini: %{pred_trig_target:.2f}")
    print(f"Saf Polinom (Deg=3) Tahmini    : %{pred_poly_target:.2f}")

    trig_img_path = f"outputs/synthetic_moon/day_{target_day}_physics_pred.png"
    poly_img_path = f"outputs/synthetic_moon/day_{target_day}_poly_pred.png"
    generate_synthetic_moon(pred_trig_target, waxing=waxing_target, save_path=trig_img_path)
    generate_synthetic_moon(pred_poly_target, waxing=waxing_target, save_path=poly_img_path)
    print(f"Sentetik Ay görselleri kaydedildi:\n  - {trig_img_path}\n  - {poly_img_path}")

    # ---------------------------------------------------------
    # E) FİNAL KARŞILAŞTIRMA GRAFİĞİ
    # ---------------------------------------------------------
    max_plot = max(int(days_flat.max()) + 2, target_day + 1)
    plot_days = np.arange(0, max_plot + 1)

    plt.figure(figsize=(11, 5.5))
    plt.plot(plot_days, theoretical_illumination(plot_days), label="Teorik Fiziksel Model (Cosine)", color="navy", linewidth=2)
    plt.scatter(days_flat, y, label="NASA / OpenCV Gözlemsel Veri", color="darkorange", zorder=5, s=45)
    plt.plot(plot_days, np.clip(trig_model.predict(trig_features(plot_days)), 0, 100),
             "-.", label="Physics-Informed (Trigonometrik ML)", color="teal", linewidth=2)
    plt.plot(plot_days, np.clip(poly_model.predict(poly.transform(plot_days.reshape(-1, 1))), 0, 100),
             "--", label="Saf Polynomial Regression (Deg=3)", color="gray", alpha=0.8)

    plt.scatter([target_day], [pred_trig_target], color="crimson", s=110, zorder=6,
                label=f"Hedef Gün ({target_day}) Fizik-ML Tahmini: %{pred_trig_target:.1f}")

    plt.title("Ay Evresi Aydınlanma Analizi: Fiziksel Model vs. Regresyon Modelleri (31 Günlük Döngü)")
    plt.xlabel("Gün İndeksi (0 = 9 Kasım 2026)")
    plt.ylabel("Aydınlanma Yüzdesi (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    graph_path = f"outputs/graphs/final_comparison_day_{target_day}.png"
    plt.savefig(graph_path, dpi=300)
    print(f"Final grafik kaydedildi: {graph_path}")

if __name__ == "__main__":
    raw = input("Tahmin yapmak istediğiniz gün indeksini girin (Boş bırakıp Enter'a basarsanız 31. gün hesaplanır): ").strip()
    target = int(raw) if raw else None
    run_full_pipeline(target)
