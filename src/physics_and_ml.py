import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Klasörlerin var olduğundan emin ol
os.makedirs("data", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)
os.makedirs("outputs/synthetic_moon", exist_ok=True)

SYNODIC_MONTH = 29.53059  # Sinodik ay süresi (gün)

# 1. FİZİKSEL / TRİGONOMETRİK MODEL (First-Principles)
def theoretical_illumination(day_index):
    """
    t=0 (Yeni Ay) kabul edilerek faz açısı ve teorik aydınlanma yüzdesini hesaplar.
    """
    phase_angle = (2 * np.pi * day_index) / SYNODIC_MONTH
    k = (1 - np.cos(phase_angle)) / 2.0
    return k * 100.0  # Yüzde cinsinden (0 - 100)

# 2. ARKADAŞIN CSV VERENE KADAR GEÇİCİ TEST VERİSİ ÜRETİCİ
def create_dummy_csv(filepath="data/lunar_empirical_data.csv"):
    days = np.arange(0, 24)  # 9 Kasım - 2 Aralık (24 gün)
    np.random.seed(42)
    # Gerçekçi olması için teorik değerin üzerine hafif ölçüm gürültüsü ekliyoruz
    noise = np.random.normal(0, 1.2, size=len(days))
    illum = np.clip(theoretical_illumination(days) + noise, 0, 100)
    waxing = [1 if d <= 14 else -1 for d in days]
    
    df = pd.DataFrame({
        "day_index": days,
        "source": ["NASA"] * len(days),
        "illumination_pct": np.round(illum, 2),
        "waxing": waxing
    })
    df.to_csv(filepath, index=False)
    print(f"Geçici veri oluşturuldu: {filepath}")

# 3. SENTETİK AY GÖRÜNTÜSÜ ÜRETİCİ (EK ÖZELLİK)
def generate_synthetic_moon(illumination_pct, waxing=1, size=400, save_path="outputs/synthetic_moon/predicted_moon.png"):
    """
    Tahmin edilen aydınlanma yüzdesine (0-100) ve evre yönüne (1: büyüyen, -1: küçülen)
    göre ertesi günün tahmini Ay görüntüsünü çizer.
    """
    img = np.zeros((size, size), dtype=np.uint8)
    center = size // 2
    radius = int(size * 0.4)
    k = np.clip(illumination_pct / 100.0, 0.0, 1.0)

    # Ay diskini (tam daire) piksel piksel tarayarak aydınlık bölgeyi oluştur
    y, x = np.ogrid[:size, :size]
    dx = (x - center) / radius
    dy = (y - center) / radius
    inside_disk = (dx**2 + dy**2) <= 1.0

    # Terminator (aydınlık-karanlık sınır elipsi) yarı ekseni
    terminator_x = np.cos(np.arccos(2 * k - 1)) * np.sqrt(np.maximum(0, 1 - dy**2))

    if waxing == 1:  # Büyüyen Ay (Sağ taraf aydınlık)
        lit_mask = inside_disk & (dx >= -terminator_x)
    else:             # Küçülen Ay (Sol taraf aydınlık)
        lit_mask = inside_disk & (dx <= terminator_x)

    img[lit_mask] = 245  # Aydınlık yüzey parlaklığı
    img[inside_disk & (~lit_mask)] = 20  # Karanlık yüzey (hafif Dünya ışığı efekti)
    
    # Hafif yumuşatma (gerçekçi kenar geçişi için)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    cv2.imwrite(save_path, img)
    print(f"Sentetik Ay görüntüsü kaydedildi: {save_path}")

# 4. ANA ÇALIŞMA AKIŞI: MODELLEME, TAHMİN VE GRAFİK
def run_analysis():
    csv_path = "data/lunar_empirical_data.csv"
    if not os.path.exists(csv_path):
        create_dummy_csv(csv_path)  # Arkadaşın CSV'yi attığında burası otomatik gerçek veriyi okur

    df = pd.read_csv(csv_path)
    X = df[["day_index"]].values
    y = df["illumination_pct"].values

    # Teorik eğri (0'dan 30. güne tüm döngü)
    all_days = np.arange(0, 31)
    y_theoretical = theoretical_illumination(all_days)

    # Polynomial Regression (Derece 3 - S eğrisini yakalamak için)
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)

    # Tüm günler ve bir sonraki gün tahmini
    next_day = int(df["day_index"].max()) + 1
    next_day_pred = np.clip(model.predict(poly.transform([[next_day]]))[0], 0, 100)
    next_day_theo = theoretical_illumination(next_day)

    # Hata Analizi (Mevcut veriler üzerinde Teorik vs. Gözlemsel)
    y_theo_current = theoretical_illumination(df["day_index"].values)
    mae = mean_absolute_error(y, y_theo_current)
    rmse = root_mean_squared_error(y, y_theo_current)

    print(f"\n--- ANALİZ SONUÇLARI ---")
    print(f"Teorik vs. Gözlemsel MAE : %{mae:.2f}")
    print(f"Teorik vs. Gözlemsel RMSE: %{rmse:.2f}")
    print(f"{next_day}. Gün İçin ML Tahmini      : %{next_day_pred:.2f}")
    print(f"{next_day}. Gün İçin Teorik Beklenti : %{next_day_theo:.2f}")

    # Ertesi günün sentetik Ay görüntüsünü üret
    waxing_next = 1 if next_day <= 14 else -1
    generate_synthetic_moon(next_day_pred, waxing=waxing_next, save_path=f"outputs/synthetic_moon/day_{next_day}_pred.png")

    # Karşılaştırma Grafiği Çiz
    plt.figure(figsize=(10, 5))
    plt.plot(all_days, y_theoretical, label="Teorik Fiziksel Model (First-Principles)", color="navy", linewidth=2)
    plt.scatter(df["day_index"], y, label="OpenCV Gözlemsel Veri (NASA/Local)", color="darkorange", zorder=5)
    plt.plot(all_days, np.clip(model.predict(poly.transform(all_days.reshape(-1, 1))), 0, 100),
             "--", label="Polynomial Regression (Deg=3)", color="green")
    plt.scatter([next_day], [next_day_pred], color="red", s=100, label=f"Ertesi Gün Tahmini (Gün {next_day}: %{next_day_pred:.1f})", zorder=6)

    plt.title("Ay Evresi Aydınlanma Oranı: Teorik Model vs. Gözlemsel Veri ve Tahmin")
    plt.xlabel("Gün İndeksi (0 = 9 Kasım 2026 Yeni Ay)")
    plt.ylabel("Aydınlanma Yüzdesi (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/graphs/illumination_comparison.png", dpi=300)
    print("Grafik kaydedildi: outputs/graphs/illumination_comparison.png")

if __name__ == "__main__":
    run_analysis()