# drones_nav_genesis

[English](README.md) · [安装与评估](INSTALL_zh.md)

用 PPO 训练四旋翼穿过障碍区，飞到指定目标。策略根据雷达、机体状态和相对目标位置决定三轴速度。底层速度控制器和 PID 混控器将指令换算成四个电机的转速，由 Genesis 模拟 [drone_ex1](assets/drone_ex1/drone_ex1.urdf) 的飞行。控制器看不到障碍物和路线。

## 训练和回放

按[安装说明](INSTALL_zh.md)准备好环境后，在项目根目录执行以下命令。

~~~bash
conda activate drones_nav_genesis
python drones_train.py
~~~

默认使用 1024 个并行环境，训练 600 轮，每轮每个环境采集 32 个策略步。训练种子为 42，地图种子为 0。模型和配置保存在 `logs/` 下。将下方的 `RUN` 换成训练输出的目录名，即可在另一张地图上看一次飞行。

~~~bash
python drones_eval.py logs/RUN/model_600.pt --terrain-seed 57 --count 1 --batches 1 --view
~~~

## 策略如何控制无人机

[雷达](envs/lidar/)每秒扫描 10 次，每次生成 2 万条射线，最近 5 次扫描重投影成 80 × 40 的距离图。策略读取 21 维状态、当前距离图和 5 帧间隔 100 毫秒的历史观测。Actor 和 Critic 共享雷达编码器，各自用 GRU 处理历史。

每个回合开始时，水平坐标系的前方对准目标，之后方向保持固定。策略每秒给出 50 次三轴速度指令，单轴范围为 ±4 米/秒。Genesis 每秒推进 500 个物理步。

## 地图和任务

每张 [40 × 40 米的静态地图](envs/scenario/terrain.py)有 280 根高柱、32 根横梁、35 个球和 35 个圆锥。各环境共享地图，每次重置时独立从 16384 对连通的起终点中抽样并加入扰动。起终点之间的直线有高柱阻挡。连通性检查只用于生成任务，策略拿不到路线或航点。

每个物理步都用半径 0.2 米的机体包围球检查碰撞。距离目标小于 0.5 米即到达，35.2 秒超时。更换地图种子可以检查泛化能力。参数见[环境配置](config/envs/navigation.yaml)和 [PPO 配置](config/train/navigation.yaml)。

v3 策略使用三维速度动作，旧版四维动作模型需要重新训练。这里的验证仅覆盖仿真飞行。

## 许可证

原创代码与文档采用 [MIT 许可证](LICENSE)。[TensorDict](point_rl/vendor/tensordict/LICENSE)、[TorchRL](point_rl/vendor/rl/LICENSE) 等第三方代码和资产遵循各自的许可。无人机模型的来源、修改与许可见[模型说明](assets/drone_ex1/NOTICE.md)。项目使用 [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world)、[Warp](https://github.com/NVIDIA/warp) 和 [PyTorch](https://pytorch.org/)。
