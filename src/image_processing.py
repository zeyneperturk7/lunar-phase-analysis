# ============================================================
# NASA MOON PHASE ANALYSIS PROJECT (NO-JSON DIRECT PIXEL VERSION)
# NOVEMBER 9 - DECEMBER 9, 2026
# NASA SVS REAL FRAMES + OPENCV DIRECT ILLUMINATION + CSV + MP4 + GIF
# ============================================================

import os
import cv2
import requests
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from datetime import datetime, timedelta

# ------------------------------------------------------------
# 1. PROJECT SETTINGS
# ------------------------------------------------------------
START_DATE = datetime(2026, 11, 9)
END_DATE   = datetime(2026, 12, 9)
SYNODIC_MONTH = 29.53059

BASE_DIR = os.path.join("outputs", "nasa_pipeline")
IMAGE_DIR = os.path.join(BASE_DIR, "daily_images")
DATA_DIR = "data"

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

NASA_BASE = "https://svs.gsfc.nasa.gov/vis/a000000/a005500/a005587/"
FRAME_BASE = NASA_BASE + "frames/730x730_1x1_30p/"

def nasa_frame_number(date, hour=12):
    day_of_year = date.timetuple().tm_yday
    return (day_of_year - 1) * 24 + hour + 1

def run_image_pipeline():
    dates = []
    current = START_DATE
    while current <= END_DATE:
        dates.append(current)
        current += timedelta(days=1)

    records = []
    video_frames = []

    for day_index, date in enumerate(dates):
        print(f"Processing {date:%Y-%m-%d} ({day_index+1}/{len(dates)})")

        frame_no = nasa_frame_number(date, 12)
        frame_name = f"moon.{frame_no:04d}.jpg"
        frame_url = FRAME_BASE + frame_name
        img_path = os.path.join(IMAGE_DIR, date.strftime("%Y-%m-%d") + ".jpg")

        # Download NASA image
        r = requests.get(frame_url, timeout=60)
        r.raise_for_status()
        with open(img_path, "wb") as f:
            f.write(r.content)

        # OpenCV Disk Detection
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError("NASA image could not be read: " + img_path)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=100,
            param1=100,
            param2=30,
            minRadius=150,
            maxRadius=360
        )

        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            cx, cy, radius_px = max(circles, key=lambda c: c[2])
        else:
            _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise RuntimeError("Moon disk not detected in " + img_path)
            largest = max(contours, key=cv2.contourArea)
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            radius_px = int(radius)
            cx, cy = int(cx), int(cy)

        # Circular disk mask (Ay diskinin toplam alanı)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), radius_px, 255, -1)
        disk_pixels = mask > 0
        total_area_px = int(np.sum(disk_pixels))

        # Doğrudan OpenCV ile aydınlık piksel sayımı (Otsu Thresholding)
        disk_only = cv2.bitwise_and(gray, gray, mask=mask)
        # Sabit parlaklık eşiği (45): Karanlık yüzeyi aydınlık sanmayı engeller
        _, lit_thresh = cv2.threshold(disk_only, 45, 255, cv2.THRESH_BINARY)
        lit_area_px = int(np.sum((lit_thresh > 0) & disk_pixels))

        illumination_pct = (lit_area_px / total_area_px) * 100.0 if total_area_px > 0 else 0.0

        # Waxing: Sinodik döngü pozisyonuna göre (ilk 14.765 gün büyüyen, sonrası küçülen)
        cycle_pos = day_index % SYNODIC_MONTH
        waxing = 1 if cycle_pos < (SYNODIC_MONTH / 2.0) else -1

        # Add date label to image
        labeled = img.copy()
        cv2.putText(
            labeled,
            f"{date:%Y-%m-%d} ({illumination_pct:.1f}%)",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
        cv2.imwrite(img_path, labeled)
        video_frames.append(cv2.cvtColor(labeled, cv2.COLOR_BGR2RGB))

        records.append({
            "date": date.strftime("%Y-%m-%d"),
            "day_index": day_index,
            "source": "NASA_SVS_5587_OPENCV",
            "radius_px": int(radius_px),
            "total_area_px": total_area_px,
            "lit_area_px": lit_area_px,
            "illumination_pct": round(illumination_pct, 4),
            "waxing": waxing
        })

    # Export CSV directly for physics_and_ml.py
    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "lunar_empirical_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nCSV saved to: {csv_path}")

    # Illumination Graph
    plt.figure(figsize=(14, 5))
    plt.plot(df["date"], df["illumination_pct"], marker="o")
    plt.title("NASA Moon Illumination (OpenCV Direct Measurement): Nov 9 - Dec 9, 2026")
    plt.xlabel("Date")
    plt.ylabel("Illumination (%)")
    plt.xticks(rotation=90)
    plt.grid(True)
    plt.tight_layout()
    graph_path = os.path.join(BASE_DIR, "illumination_graph.png")
    plt.savefig(graph_path, dpi=200)
    plt.close()

    # Create MP4 and GIF
    video_path = os.path.join(BASE_DIR, "moon_phases_2026.mp4")
    imageio.mimsave(video_path, video_frames, fps=2)

    gif_path = os.path.join(BASE_DIR, "moon_phases_2026.gif")
    imageio.mimsave(gif_path, video_frames, duration=0.5, loop=0)

    # Create ZIP Archive
    zip_path = os.path.join(BASE_DIR, "moon_project_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for root, _, filenames in os.walk(BASE_DIR):
            for filename in filenames:
                if filename.endswith(".zip"):
                    continue
                filepath = os.path.join(root, filename)
                archive.write(filepath, os.path.relpath(filepath, BASE_DIR))

    print("IMAGE PROCESSING PIPELINE COMPLETE!")

if __name__ == "__main__":
    run_image_pipeline()
