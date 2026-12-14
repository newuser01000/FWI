import time
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 检查是否可用GPU
# print("PyTorch版本:", torch.__version__)
# print("CUDA是否可用:", torch.cuda.is_available())
# print("PyTorch CUDA版本:", torch.version.cuda)
#
# if torch.cuda.is_available():
#     print("GPU型号:", torch.cuda.get_device_name(0))
#
#     memory = torch.cuda.get_device_properties(0).total_memory
#     print("GPU显存:", memory / 1024**3, "GiB")

# 二维拉普拉斯算子
def laplacian(p):
    lap = torch.zeros_like(p)
    lap[1:-1, 1:-1] = ((p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dx**2
                       + (p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / dz**2)
    return lap

# 正演函数
@torch.no_grad()
# 是 PyTorch 中的一个装饰器（decorator），作用是在该函数执行期间禁用梯度计算（autograd）
def forward(v_model, save_wavefield=False):
    # 初始化波场
    p_prev = torch.zeros_like(v_model)
    p_curr = torch.zeros_like(v_model)
    # 固定系数
    coef = v_model**2 * dt**2
    sigma_local = sigma.to(v_model)
    damp_a = 1 + sigma_local * dt
    damp_b = 1 - sigma_local * dt
    source = wavelet.to(v_model)

    # 地震记录
    data = v_model.new_zeros((nt, nr))
    # 是否保存完整正传波场
    if save_wavefield:
        history = v_model.new_empty((nt, nz, nx))
    else:
        history = None
    # 时间推进
    for it in range(nt):
        # 保存当前时刻波场 p^n
        if save_wavefield:
            history[it] = p_curr
        # 空间差分
        lap = laplacian(p_curr)
        # 震源注入
        lap[sz, sx] += source[it] / (dx * dz)
        # 波场更新
        p_next = (2 * p_curr - damp_b * p_prev + coef * lap) / damp_a
        # 提取检波点数据
        data[it, :] = p_next[rz, rx]
        # 更新时间层
        p_prev, p_curr = p_curr, p_next

    return data, history

# 目标函数
def objective(d_cal, d_obs):
    residual = d_cal - d_obs
    loss = 0.5 * torch.sum(residual ** 2)
    return loss, residual

# 离散伴随
@torch.no_grad()
def adjoint_gradient(v_model, residual, history):

    # 正演使用的固定系数
    vdt = v_model**2 * dt**2
    sigma_local = sigma.to(v_model)
    damp_a = 1 + sigma_local * dt
    damp_b = 1 - sigma_local * dt

    source = wavelet.to(v_model)
    # 初始化伴随变量
    adj_next = torch.zeros_like(v_model)
    adj_curr = torch.zeros_like(v_model)
    # 初始化速度梯度
    grad = torch.zeros_like(v_model)

    # 从最后一个时间步开始反传
    for it in range(nt - 1, -1, -1):

        # 注入检波点残差
        q = adj_next
        q[rz, rx] += residual[it, :]
        # 计算伴随辅助变量
        w = q / damp_a
        # 提取对应时刻的正传波场
        p = history[it]
        lap = laplacian(p)
        lap[sz, sx] += source[it] / (dx * dz)
        # 计算当前时间步的梯度贡献
        grad += (2 * v_model * dt**2 * w * lap)
        # 离散伴随反传
        adj_curr += (2 * w + laplacian(vdt * w))
        adj_prev = -damp_b * w
        # 滚动更新伴随变量
        adj_next, adj_curr = adj_curr, adj_prev

    return grad

# 步长搜索
@torch.no_grad()
def line_search(v_model, grad, d_obs, loss_current, beta=100.0, max_search=8):

    # 归一化梯度
    gmax = grad.abs().max().item()

    if gmax == 0:
        return v_model, loss_current, 0.0
    grad_norm = grad / gmax
    for i in range(max_search):
        # 尝试更新模型
        v_trial = v_model - beta * grad_norm
        # 限制速度范围
        v_trial = torch.clamp(v_trial, min=1500.0, max=3500.0)

        # 新模型正演
        d_trial, _ = forward(v_trial)
        # 计算新目标函数
        loss_trial, _ = objective(d_trial, d_obs)
        loss_trial = loss_trial.item()
        # 如果目标函数下降，接受模型
        if loss_trial < loss_current:
            return v_trial, loss_trial, beta
        # 否则步长减半
        beta *= 0.5

    # 搜索失败，不更新模型
    return v_model, loss_current, 0.0

if __name__ == "__main__":
    # 设置计算设备
    device = torch.device("cuda:0")
    # 设置数据类型
    dtype = torch.float32

    # 设置空间网格数量
    nx = 201  # 水平
    nz = 151  # 垂直
    # 设置网格间距，单位：m
    dx = 10.0
    dz = 10.0
    # 时间参数
    dt = 0.001  # 时间步长，s
    nt = 1200  # 时间推进步数
    # 空间坐标
    x = torch.arange(nx, device=device, dtype=dtype) * dx
    z = torch.arange(nz, device=device, dtype=dtype) * dz
    # 时间坐标
    t = torch.arange(nt, device=device, dtype=dtype) * dt
    print("---------------------------")
    print("模型长度:", (nx - 1) * dx, "m")
    print("模型深度:", (nz - 1) * dz, "m")
    print("模拟时长:", nt * dt, "s")
    print("---------------------------")
    # 创建均匀速度模型，单位：m/s
    v = torch.full((nz, nx), 2000.0, dtype=dtype, device=device)
    # 设置下层速度
    v[75:, :] = 2500.0

    # 检查CFL稳定性条件
    vmax = v.max().item()
    cfl = vmax * dt * np.sqrt(1 / dx ** 2 + 1 / dz ** 2) # CFL数
    dt_max = 1 / (vmax * np.sqrt(1 / dx ** 2 + 1 / dz ** 2)) # 理论最大时间步长
    print("最大速度:", vmax, "m/s")
    print("CFL数:", cfl)
    print("最大允许时间步长:", dt_max, "s")
    print("---------------------------")
    assert cfl < 1.0, "不满足CFL稳定性条件"

    # 构建震源子波
    f0 = 10.0     # 震源主频
    t0 = 1.5 / f0 # 延迟时间
    a = (torch.pi * f0 * (t - t0)) ** 2 # Ricker子波
    wavelet = (1 - 2 * a) * torch.exp(-a)

    # 炮点网格坐标
    sx = nx // 2  # 水平网格坐标
    sz = 25     # 垂直网格坐标
    # 检波点网格坐标
    rx = torch.arange(25, nx - 25, 2, device=device)
    rz = torch.full_like(rx, 25)
    # 检波点数量
    nr = rx.numel()
    print("炮点水平位置:", sx * dx, "m")
    print("炮点深度:", sz * dz, "m")
    print("检波点数量:", nr)
    print("---------------------------")

    # 设置边界条件
    nbl = 20 # 吸收边界厚度
    sigma_max = 100.0 # 最大阻尼系数，单位 s^-1
    # 网格下标
    iz = torch.arange(nz, device=device)
    ix = torch.arange(nx, device=device)
    # 计算网格点到上下边界的最短距离
    dist_z = torch.minimum(iz, nz - 1 - iz)
    # 计算网格点到左右边界的最短距离
    dist_x = torch.minimum(ix, nx - 1 - ix)
    # 计算每个网格点到最近边界的距离
    dist = torch.minimum(dist_z[:, None], dist_x[None, :])

    # 构建二次型阻尼系数
    sigma = sigma_max * torch.clamp((nbl - dist) / nbl, min=0.0) ** 2
    sigma = sigma.to(dtype)

    # 真实速度模型
    v_true = v.clone().detach()
    # 初始速度模型：均匀介质
    v_init = torch.full_like(v_true, 2000.0)
    # 当前待反演速度模型
    v_model = v_init.clone()

    # GPU同步，准确统计计算时间
    torch.cuda.synchronize()
    start = time.perf_counter()
    # 真实模型正演，生成观测数据
    d_obs, _ = forward(v_true, save_wavefield=False)
    # 等待GPU计算完成
    torch.cuda.synchronize()
    end = time.perf_counter()
    print("正演计算完成")
    print("计算时间:", end - start, "s")
    print("地震记录形状:", d_obs.shape)

    # 绘制地震记录
    record_cpu = d_obs.cpu().numpy() # 将地震记录从GPU传回CPU
    receiver_x = rx.cpu().numpy() * dx # 检波点实际位置
    clip = np.percentile(np.abs(record_cpu), 99) # 显示振幅范围
    clip = max(clip, 1e-12)
    dr = 2 * dx # 检波点间距
    extent = [-dx / 2, (nx - 0.5) * dx, (nz - 0.5) * dz, -dz / 2]

    plt.figure(figsize=(10, 7))
    plt.imshow(record_cpu, cmap="gray", aspect="auto", vmin=-clip, vmax=clip,
               extent=[receiver_x[0] - dr / 2, receiver_x[-1] + dr / 2, (nt + 0.5) * dt, 0.5 * dt])
    plt.xlabel("Receiver Position (m)")
    plt.ylabel("Time (s)")
    plt.title("Synthetic Shot Gather")
    plt.colorbar(label="Amplitude")
    plt.show()
    # 保存地震记录
    # 保存合成地震记录及观测系统
    torch.save({
        "record": d_obs.cpu(),
        "velocity": v.cpu(),
        "wavelet": wavelet.cpu(),
        "dx": dx,
        "dz": dz,
        "dt": dt,
        "nt": nt,
        "sx": sx,
        "sz": sz,
        "rx": rx.cpu(),
        "rz": rz.cpu()},
        "2D_Time_FWI.pt"
    )
    print("-------------------")
    print("开始反演...")
    print("-------------------")

    # 创建反演区域掩膜
    mask = torch.zeros_like(v_model)
    mask[nbl:-nbl, nbl:-nbl] = 1.0

    # 初始化反演参数
    niter = 30
    v_model = v_init.clone()
    loss_history = []
    model_history = []
    beta_history = []

    # 检查速度上限对应的 CFL 条件
    cfl_max = 3500.0 * dt * np.sqrt(1 / dx ** 2 + 1 / dz ** 2)

    assert cfl_max < 1.0

    # 保存初始模型
    model_history.append((0, v_model.cpu().numpy().copy()))
    torch.cuda.synchronize()
    start = time.perf_counter()

    # 开始 FWI 迭代

    for k in range(niter):
        # 波场正演
        d_cal, history = forward(v_model, save_wavefield=True)
        # 目标函数和残差
        loss, residual = objective(d_cal, d_obs)
        loss_current = loss.item()
        if k == 0:
            loss_history.append(loss_current)
        # 伴随反传和梯度计算
        grad = adjoint_gradient(v_model, residual, history)

        # 释放正传波场，降低显存占用
        del history

        # 梯度预处理
        grad = grad * mask
        assert torch.isfinite(grad).all().item()

        # 步长搜索
        v_new, loss_new, beta = line_search(v_model, grad, d_obs, loss_current)

        # 如果找不到有效步长，则停止
        if beta == 0:
            print("步长搜索失败或梯度为零，停止反演")
            break

        # 更新速度模型
        v_model = v_new
        # 保存反演结果
        loss_history.append(loss_new)
        beta_history.append(beta)

        # 每5次迭代保存一个模型
        if (k + 1) % 5 == 0:
            model_history.append((k + 1, v_model.cpu().numpy().copy()))

        # 打印反演信息
        print(
            f"Iteration {k + 1:3d}/{niter} | "
            f"Loss = {loss_new:.6e} | "
            f"Relative Loss = "
            f"{loss_new / max(loss_history[0], 1e-30):.6f} | "
            f"Step = {beta:.4f}"
        )
    # 确保保存最终模型
    if model_history[-1][0] != len(beta_history):
        model_history.append((len(beta_history), v_model.cpu().numpy().copy()))

    # 反演结束
    torch.cuda.synchronize()
    end = time.perf_counter()

    print("FWI反演结束")
    print("成功更新次数:", len(beta_history))
    print("总计算时间:", end - start, "s")

    # 保存最终反演模型
    v_inv = v_model.clone()

    # 绘制目标函数和收敛曲线
    loss_array = np.array(loss_history)
    relative_loss = loss_array / max(loss_array[0], 1e-30)

    plt.figure(figsize=(9, 4))

    plt.plot(np.arange(len(relative_loss)), relative_loss, marker="o", markersize=3)

    plt.xlabel("Iteration")
    plt.ylabel("Normalized Objective Function")
    plt.title("FWI Convergence Curve")
    plt.grid()
    plt.show()

    # 绘制反演结果
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    models = [v_true, v_init, v_inv]
    titles = ["True Model", "Initial Model", "Inverted Model"]
    for ax, model, title in zip(axes, models, titles):
        im = ax.imshow(model.cpu().numpy(), cmap="jet", vmin=1800, vmax=2700, extent=extent)
        ax.set_title(title)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Depth (m)")

    fig.colorbar(im, ax=axes, label="Velocity (m/s)")
    plt.show()

    # 反演前后地震记录对比
    # 初始模型正演
    d_init, _ = forward(v_init)
    # 最终模型正演
    d_inv, _ = forward(v_inv)
    # 反演前后残差
    r_init = d_init - d_obs
    r_inv = d_inv - d_obs

    # 检波点间距
    dr = 2 * dx
    # 地震记录坐标范围
    data_extent = [rx[0].item() * dx - dr / 2, rx[-1].item() * dx + dr / 2, (nt + 0.5) * dt, 0.5 * dt]
    # 创建画布
    fig, axes = plt.subplots(1, 5, figsize=(22, 6))
    datasets = [d_obs, d_init, d_inv, r_init, r_inv]
    titles = ["Observed", "Initial Calculated", "Final Calculated", "Initial Residual", "Final Residual"]
    # 统一振幅显示范围
    clip = max(np.percentile(np.abs(d_obs.cpu().numpy()), 99), 1e-12)

    # 绘制地震记录
    for ax, data, title in zip(axes, datasets, titles):
        ax.imshow(data.cpu().numpy(), cmap="gray", aspect="auto", vmin=-clip, vmax=clip, extent=data_extent)
        ax.set_title(title)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Time (s)")

    plt.tight_layout()
    plt.show()

    # 定量评价
    # 反演前后的数据误差
    error_data_init = torch.norm(d_init - d_obs) / torch.norm(d_obs)
    error_data_inv = torch.norm(d_inv - d_obs) / torch.norm(d_obs)

    # 只评价物理反演区域
    error_model_init = torch.norm(mask * (v_init - v_true)) / torch.norm(mask * v_true)
    error_model_inv = torch.norm(mask * (v_inv - v_true)) / torch.norm(mask * v_true)

    print("初始数据相对误差:", error_data_init.item())
    print("最终数据相对误差:", error_data_inv.item())
    print("初始模型相对误差:", error_model_init.item())
    print("最终模型相对误差:", error_model_inv.item())