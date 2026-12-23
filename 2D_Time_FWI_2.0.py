import time
import torch
import numpy as np
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# 定义速度模型扩展函数
def pad_velocity(model):
    padded = F.pad(model[None, None, :, :], (nbl, nbl, nbl, nbl), mode="replicate")
    return padded[0, 0]

# 二维拉普拉斯算子
def laplacian(p):
    lap = torch.zeros_like(p)
    lap[1:-1, 1:-1] = ((p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dx**2
                       + (p[2:, 1:-1] - 2 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / dz**2)
    return lap

# 目标函数
def objective(d_cal, d_obs):
    residual = d_cal - d_obs
    loss = 0.5 * torch.sum(residual**2)
    return loss, residual

# 正演函数
@torch.no_grad()
def forward(v_model, sx, save_wavefield=False):

    # 扩展速度模型
    vp = pad_velocity(v_model)

    # 将炮点转换为扩展网格坐标
    sxp = sx + nbl
    szp = sz + nbl

    # 初始化波场
    p_prev = torch.zeros_like(vp)
    p_curr = torch.zeros_like(vp)

    # 计算固定系数
    coef = vp**2 * dt**2
    damp_a = 1 + sigma.to(vp) * dt
    damp_b = 1 - sigma.to(vp) * dt
    source = wavelet.to(vp)

    # 初始化单炮地震记录
    data = vp.new_zeros((nt, nr))

    # 是否保存完整波场
    history = None

    if save_wavefield:
        history = vp.new_empty((nt, nz_pad, nx_pad))

    # 时间推进
    for it in range(nt):
        if save_wavefield:
            history[it] = p_curr
        # 拉普拉斯算子
        lap = laplacian(p_curr)

        # 注入震源
        lap[szp, sxp] += (source[it] / (dx * dz))
        # 更新波场
        p_next = (2 * p_curr - damp_b * p_prev + coef * lap) / damp_a
        # 提取地震记录
        data[it] = p_next[rz_pad, rx_pad]
        # 滚动更新时间层
        p_prev, p_curr = p_curr, p_next

    return data, history

# 伴随梯度函数
def unpad_gradient(g_pad):

    # 将上下吸收层的梯度累加到物理模型上下边缘
    gz = g_pad[nbl:-nbl, :].clone()

    gz[0, :] += g_pad[:nbl, :].sum(dim=0)
    gz[-1, :] += g_pad[-nbl:, :].sum(dim=0)

    # 将左右吸收层的梯度累加到物理模型左右边缘
    g = gz[:, nbl:-nbl].clone()
    g[:, 0] += gz[:, :nbl].sum(dim=1)
    g[:, -1] += gz[:, -nbl:].sum(dim=1)

    return g

# 单炮伴随
@torch.no_grad()
def adjoint_gradient(model, sx, residual, history):

    # 扩展速度模型
    vp = pad_velocity(model)
    sxp = sx + nbl
    szp = sz + nbl
    # 固定系数
    coef = vp**2 * dt**2
    damp_a = 1 + sigma.to(vp) * dt
    damp_b = 1 - sigma.to(vp) * dt
    source = wavelet.to(vp)
    # 初始化伴随波场
    adj_next = torch.zeros_like(vp)
    adj_curr = torch.zeros_like(vp)
    # 初始化扩展区域梯度
    grad_pad = torch.zeros_like(vp)
    # 逆时间传播
    for it in range(nt - 1, -1, -1):

        # 注入数据残差
        q = adj_next
        q[rz_pad, rx_pad] += residual[it]
        # 计算伴随辅助变量
        w = q / damp_a
        # 提取正传波场
        p = history[it]
        lap = laplacian(p)
        lap[szp, sxp] += (source[it] / (dx * dz))
        # 累加速度梯度
        grad_pad += (2 * vp * dt**2 * w * lap)
        # 离散伴随传播
        adj_curr += (2 * w + laplacian(coef * w))
        adj_prev = -damp_b * w
        # 更新时间层
        adj_next, adj_curr = (adj_curr, adj_prev)

    # 将梯度映射回物理模型
    grad = unpad_gradient(grad_pad)

    return grad

# 多炮联合反演
@torch.no_grad()
def multi_shot_objective(model, calculate_gradient=True):

    total_loss = model.new_zeros(())
    total_grad = None
    if calculate_gradient:
        total_grad = torch.zeros_like(model)

    # 逐炮进行计算
    for i, ix in enumerate(sx):
        # 单炮正演
        d_cal, history = forward(model, ix, save_wavefield=calculate_gradient)
        # 单炮目标函数
        loss, residual = objective(d_cal, d_obs[i])
        # 累加目标函数
        total_loss += loss

        if calculate_gradient:
            # 单炮伴随梯度
            grad = adjoint_gradient(model, ix, residual, history)
            # 累加所有炮的梯度
            total_grad += grad
            # 释放当前炮的完整波场
            del history

    return total_loss, total_grad

# 梯度预处理
def smooth_gradient(grad, sigma_g=2.0):

    if sigma_g <= 0:
        return grad.clone()
    # 高斯核半径
    radius = int(np.ceil(3 * sigma_g))

    coords = torch.arange(-radius, radius + 1, device=grad.device, dtype=grad.dtype)

    # 创建二维坐标
    ZZ, XX = torch.meshgrid(coords, coords, indexing="ij")
    # 二维高斯核
    kernel = torch.exp(-(XX**2 + ZZ**2) / (2 * sigma_g**2))
    # 归一化
    kernel = kernel / kernel.sum()
    # 转换为卷积所需维度
    kernel = kernel[None, None, :, :]
    grad4d = grad[None, None, :, :]
    # 延拓梯度边缘
    grad4d = F.pad(grad4d, (radius, radius, radius, radius), mode="replicate")
    # GPU二维卷积
    grad_smooth = F.conv2d(grad4d, kernel)

    return grad_smooth[0, 0]

# 步长搜索
@torch.no_grad()
def line_search2(model, raw_grad, search_grad, loss_current, beta=40.0, max_search=8):

    # 检查搜索方向
    if torch.sum(raw_grad * search_grad).item() <= 0:
        search_grad = raw_grad
    gmax = search_grad.abs().max().item()
    if gmax == 0:
        return model, loss_current, 0.0

    # 搜索方向归一化
    direction = search_grad / gmax
    for i in range(max_search):

        # 更新速度模型
        v_trial = model - beta * direction
        # 速度范围约束
        v_trial = torch.clamp(v_trial, vmin, vmax)

        # 计算多炮目标函数
        loss_trial, _ = multi_shot_objective(v_trial, calculate_gradient=False)

        loss_trial = loss_trial.item()
        # 接受能够降低目标函数的模型
        if loss_trial < loss_current:
            return v_trial, loss_trial, beta
        # 步长减半
        beta *= 0.5

    return model, loss_current, 0.0

if __name__ == "__main__":
    # 设置计算设备
    device = torch.device("cuda:0")
    # 设置数据类型
    dtype = torch.float32

    # 设置空间网格数量
    nx = 201             # 水平
    nz = 151             # 垂直
    # 设置网格间距，单位：m
    dx = 10.0
    dz = 10.0

    # 创建坐标
    x = torch.arange(nx, device=device, dtype=dtype) * dx
    z = torch.arange(nz, device=device, dtype=dtype) * dz
    # 创建二维坐标网格
    # 矩阵/数组索引顺序：第一个输入→行，第二个输入→列
    Z, X = torch.meshgrid(z, x, indexing="ij")

    # 第一层
    v_true = torch.full((nz, nx), 2000.0, device=device, dtype=dtype)
    # 第二层
    v_true[Z >= 500] = 2300.0
    # 第三层
    v_true[Z >= 1000] = 2600.0
    # 椭圆形高速异常体
    anomaly = (((X - 1150) / 250)**2 + ((Z - 700) / 180)**2) <= 1
    v_true[anomaly] = 2900.0
    extent = [-dx / 2, (nx - 0.5) * dx, (nz - 0.5) * dz, -dz / 2]

    # 平滑速度模型
    # 平滑特征长度
    smooth_length = 150.0
    # 构建平滑背景速度模型
    v_init = (2000.0 + 150.0 * ( 1 + torch.tanh( (Z - 500) / smooth_length)) + 150.0 * ( 1 + torch.tanh((Z - 1000) / smooth_length)))
    v_model = v_init.clone()

    # 扩展计算区域
    # 吸收边界厚度
    nbl = 20
    # 扩展后的计算网格
    nx_pad = nx + 2 * nbl
    nz_pad = nz + 2 * nbl
    v_pad = pad_velocity(v_true)
    print("-------------------------")
    print("物理模型形状:", v_true.shape)
    print("扩展模型形状:", v_pad.shape)

    # 构建扩展区域的阻尼系数
    sigma_max = 100.0
    iz = torch.arange(nz_pad, device=device)
    ix = torch.arange(nx_pad, device=device)
    dist_z = torch.minimum(iz, nz_pad - 1 - iz)
    dist_x = torch.minimum(ix, nx_pad - 1 - ix)
    dist = torch.minimum(dist_z[:, None], dist_x[None, :])
    sigma = sigma_max * torch.clamp((nbl - dist) / nbl, min=0.0) ** 2
    sigma = sigma.to(dtype)

    # 多炮观测系统
    # 炮点水平网格坐标
    sx = [20, 47, 73, 100, 127, 153, 180]
    # 所有炮点位于100m深度
    sz = 10
    # 检波点
    rx = torch.arange(5, nx - 5, 2, device=device)
    rz = torch.full_like(rx, 10)
    # 转换为扩展网格坐标
    rx_pad = rx + nbl
    rz_pad = rz + nbl
    # 数量
    ns = len(sx)
    nr = rx.numel()
    print("-------------------------")
    print("炮点数量:", ns)
    print("检波点数量:", nr)

    # 时间参数
    dt = 0.001  # 时间步长，s
    nt = 1200  # 时间推进步数
    t = torch.arange(nt, device=device, dtype=dtype) * dt
    # 震源
    f0 = 8.0
    t0 = 1.5 / f0
    a = (torch.pi * f0 * (t - t0)) ** 2
    wavelet = (1 - 2 * a) * torch.exp(-a)
    # 最大速度
    # 反演速度约束
    vmin = 1800.0
    vmax = 3200.0
    cfl = vmax * dt * np.sqrt(1 / dx ** 2 + 1 / dz ** 2)
    # 理论最大时间步长
    dt_max = 1 / (vmax * np.sqrt(1 / dx ** 2 + 1 / dz ** 2))
    print("-------------------------")
    print("最大速度:", vmax, "m/s")
    print("CFL数:", cfl)
    print("最大允许时间步长:", dt_max, "s")
    assert cfl < 1.0, "不满足CFL稳定性条件"

    # 生成多炮观测数据
    observed_list = []

    for i, ix in enumerate(sx):
        # 真实速度模型正演
        data, _ = forward(v_true, ix, save_wavefield=False)
        observed_list.append(data)
        print(f"Shot {i + 1}/{ns} completed")

    # 将所有炮集组合为三维张量
    d_obs = torch.stack(observed_list, dim=0)
    print("-------------------------")
    print("多炮观测数据形状:", d_obs.shape)

    del observed_list

    print("---------开始反演迭代---------")

    # 初始化反演参数
    niter = 10
    v_model = v_init.clone()
    loss_history = []
    beta_history = []
    error_history = []
    model_history = [(0, v_model.cpu().numpy().copy())]
    # 初始模型误差
    error0 = (torch.norm(v_model - v_true) / torch.norm(v_true)).item()
    error_history.append(error0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    # 开始迭代反演
    for k in range(niter):

        # 多炮正演和伴随梯度

        loss, grad = multi_shot_objective(v_model, calculate_gradient=True)

        loss_current = loss.item()
        if k == 0:
            loss_history.append(loss_current)

        assert torch.isfinite(loss).item()
        assert torch.isfinite(grad).all().item()

        # 梯度平滑

        grad_smooth = smooth_gradient(grad, sigma_g=2.0)

        # 步长搜索

        v_new, loss_new, beta = line_search2(v_model, grad, grad_smooth, loss_current, beta=40.0)
        # 如果步长搜索失败，停止反演
        if beta == 0:
            print("步长搜索失败或梯度为零")
            break

        # 更新速度模型

        v_model = v_new
        # 保存迭代信息

        loss_history.append(loss_new)
        beta_history.append(beta)

        # 真实模型相对误差
        model_error = (torch.norm(v_model - v_true) / torch.norm(v_true)).item()
        error_history.append(model_error)

        # 每10次迭代保存模型
        if (k + 1) % 10 == 0:
            model_history.append((k + 1, v_model.cpu().numpy().copy()))

        # 输出迭代信息

        print(
            f"Iter {k + 1:3d}/{niter} | "
            f"Loss={loss_new:.6e} | "
            f"Relative Loss="
            f"{loss_new / max(loss_history[0], 1e-30):.6f} | "
            f"Model Error={model_error:.6f} | "
            f"Step={beta:.3f}"
        )

    # 反演结束

    torch.cuda.synchronize()
    end = time.perf_counter()

    v_inv = v_model.clone()
    # 保存最终模型（包括提前停止的情况）
    if model_history[-1][0] != len(beta_history):
        model_history.append((len(beta_history), v_inv.cpu().numpy().copy()))
    print("-------------------------")
    print("多炮FWI结束")
    print("成功更新次数:", len(beta_history))
    print("总计算时间:", end - start, "s")

    # 结果可视化
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    models = [v_true, v_init, v_inv]
    titles = ["True Model", "Initial Model", "Inverted Model"]
    for ax, model, title in zip(axes, models, titles):
        im = ax.imshow(model.cpu().numpy(), cmap="jet", extent=extent, vmin=1800, vmax=3000)
        ax.set_title(title)
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Depth (m)")
    fig.colorbar(im, ax=axes, label="Velocity (m/s)")
    plt.show()

    # 绘制曲线
    loss_array = np.array(loss_history)
    relative_loss = (loss_array / max(loss_array[0], 1e-30))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    # 数据目标函数
    axes[0].plot(relative_loss, marker=".")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Normalized Loss")
    axes[0].set_title("Objective Function")
    axes[0].grid()

    # 模型相对误差
    axes[1].plot(np.array(error_history) * 100, marker=".")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Model Error (%)")
    axes[1].set_title("Model Error")
    axes[1].grid()
    plt.tight_layout()
    plt.show()