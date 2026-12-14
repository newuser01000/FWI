import torch
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. 加载数据
# =========================

data = torch.load(
    "2D_Time_FWI.pt",
    map_location="cpu",
    weights_only=True
)

record = data["record"].numpy()
velocity = data["velocity"].numpy()
wavelet = data["wavelet"].numpy()

dx = data["dx"]
dz = data["dz"]
dt = data["dt"]
nt = data["nt"]

sx = data["sx"]
sz = data["sz"]

rx = data["rx"].numpy()
rz = data["rz"].numpy()


# =========================
# 2. 创建画布
# =========================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)


# =========================
# 3. 速度模型
# =========================

nz, nx = velocity.shape

im0 = axes[0].imshow(
    velocity,
    cmap="jet",
    aspect="auto",
    origin="upper",
    extent=[
        0, (nx-1)*dx,
        (nz-1)*dz, 0
    ]
)

# 绘制震源位置
axes[0].scatter(
    sx*dx, sz*dz,
    marker="*",
    s=150,
    c="white",
    edgecolors="black",
    label="Source"
)

# 绘制检波点位置
axes[0].scatter(
    rx*dx, rz*dz,
    marker="v",
    s=20,
    c="black",
    label="Receivers"
)

axes[0].set_title("Velocity Model")
axes[0].set_xlabel("X (m)")
axes[0].set_ylabel("Z (m)")
axes[0].legend()

plt.colorbar(
    im0,
    ax=axes[0],
    label="Velocity (m/s)"
)


# =========================
# 4. 地震记录
# =========================

vmax = np.percentile(
    np.abs(record), 99
)

im1 = axes[1].imshow(
    record,
    cmap="seismic",
    aspect="auto",
    origin="upper",
    extent=[
        0, record.shape[1]-1,
        nt*dt, 0
    ],
    vmin=-vmax,
    vmax=vmax
)

axes[1].set_title("Seismic Record")
axes[1].set_xlabel("Receiver Index")
axes[1].set_ylabel("Time (s)")

plt.colorbar(
    im1,
    ax=axes[1],
    label="Amplitude"
)


# =========================
# 5. 震源子波
# =========================

time = np.arange(nt)*dt

axes[2].plot(
    time,
    wavelet,
    linewidth=1
)

axes[2].set_title("Source Wavelet")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Amplitude")
axes[2].grid(True)


# =========================
# 6. 显示
# =========================

plt.tight_layout()
plt.show()