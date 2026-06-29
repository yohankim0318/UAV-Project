import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

cap2 = cv2.VideoCapture("test_video.mp4")
ret, frame = cap2.read()
print(f"영상 해상도: {frame.shape[1]} x {frame.shape[0]}")
cap2.release()

# 1. 영상 로드
cap = cv2.VideoCapture("test_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"FPS: {fps}")

# 2. 첫 프레임에서 추적할 물체 선택
ret, frame = cap.read()
print("추적할 물체를 마우스로 드래그해서 선택하고 Enter 또는 Space 누르세요")
bbox = cv2.selectROI("Select Object", frame, False)
cv2.destroyAllWindows()

tracker = cv2.TrackerCSRT_create()
tracker.init(frame, bbox)

positions = []
frame_idx = 0

# 3. 추적 루프
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    success, bbox = tracker.update(frame)
    if success:
        x = bbox[0] + bbox[2]//2
        y = bbox[1] + bbox[3]//2
        positions.append({
            "frame": frame_idx,
            "time_s": frame_idx/fps,
            "x_px": x,
            "y_px": y
        })
    
    frame_idx += 1

cap.release()

# 4. pixel → meter 변환
# 맥북에어 13인치 가로 = 0.304m
# 영상에서 맥북 가로가 몇 픽셀인지 측정 필요 → 일단 임시값
MACBOOK_WIDTH_PX = 800   # ← 나중에 실측으로 바꿀 것
MACBOOK_WIDTH_M = 0.304

SCALE = MACBOOK_WIDTH_PX / MACBOOK_WIDTH_M  # px per meter

df = pd.DataFrame(positions)
df["x_m"] = df["x_px"] / SCALE
df["y_m"] = df["y_px"] / SCALE

# 5. 속도 계산
df["vx"] = df["x_m"].diff() * fps
df["vy"] = df["y_m"].diff() * fps
df["speed"] = np.sqrt(df["vx"]**2 + df["vy"]**2)

df.to_csv("tracking_output.csv", index=False)
print("tracking_output.csv 저장 완료")
print(df[["time_s", "x_m", "y_m", "speed"]].head(10))

# 6. 플롯
fig, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].plot(df["time_s"], df["x_m"], label="x position")
axes[0].plot(df["time_s"], df["y_m"], label="y position")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Position (m)")
axes[0].legend()
axes[0].set_title("Position over time")

axes[1].plot(df["time_s"], df["speed"], color="red")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Speed (m/s)")
axes[1].set_title("Speed over time")

plt.tight_layout()
plt.savefig("tracking_plot.png")
plt.show()
print("tracking_plot.png 저장 완료")