# 安装与训练

[中文首页](README_zh.md) · [English](INSTALL.md)

## 快速开始

在 Linux 上准备 Git、Bash、Conda 和 C++ 编译器。安装脚本会创建独立环境，安装 Genesis 和本地 LidarSensor，并编译 point_rl 使用的 TensorDict 与 TorchRL 扩展。使用 GPU 时请确认驱动、PyTorch 和 CUDA 工具链兼容。

~~~bash
git clone https://github.com/EmberLuo/drones_nav_genesis.git
cd drones_nav_genesis
bash scripts/start_env.sh
conda activate drones_nav_genesis
python -m pip check
~~~

后续命令均在仓库根目录执行。已有同名环境时，安装脚本默认退出。可用 `bash scripts/start_env.sh -n drone_nav_test` 另建环境，再用 `conda activate drone_nav_test` 激活。

已测试的版本组合为 Python 3.11.14、Genesis 1.4.5、PyTorch 2.10.0 和 Warp 1.11.1。安装脚本未锁定所有依赖，实际版本可能不同。

### CPU 验证

依次检查地图连通性、仿真与重置、历史编码与梯度，然后运行一次短训练。

~~~bash
python tests/navigation_maps.py
PYTHONPATH=. python tests/navigation_cpu.py
PYTHONPATH=. python tests/network_history.py
python drones_train.py --device cpu -e smoke -B 4 --max_iterations 5 --seed 42
python drones_eval.py --device cpu -e smoke --ckpt 5 --headless --num_episodes 2
~~~

短训练会写入 `logs/smoke_<时间戳>/`。评估时请保留同一目录下的 `cfgs.pkl` 和 `model_5.pt`。只加载可信来源的配置和权重。

## 训练与评估

[环境配置](config/envs/navigation.yaml) 定义地图、传感器和奖励，[训练配置](config/train/navigation.yaml) 定义 PPO 参数。用 `-B` 调整并行环境数，显存不足时先降低该值。

~~~bash
python drones_train.py --device cuda:0 -e navigation3d -B 64 --max_iterations 3000 --seed 42
~~~

将下方 `RUN` 替换为 `logs/` 下的实际目录名。评估默认选择该目录中迭代数最大的权重，并使用保存的课程难度。用 `--ckpt 100` 指定第 100 轮，用 `--final_stage` 测试最高难度。

~~~bash
RUN=navigation3d_YYYY-MM-DD_HH-MM-SS-ffffff
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100 --final_stage
~~~

每回合重新采样障碍位置，障碍尺寸在场景创建时确定。输出 JSON 中的 `crash` 已包含 `static_collision` 等原因，请勿重复相加。有图形显示时可去掉 `--headless` 查看场景，添加 `--record` 录制视频。相机画面不参与决策。

### 恢复训练

以下示例从第 3000 轮继续到第 4000 轮。`--max_iterations` 表示目标总迭代数。恢复时会加载模型、优化器、迭代数、课程阶段和成功率窗口，并生成新地图。当前 CNN + GRU 策略为 v5，旧 MLP 权重不兼容。

~~~bash
python drones_train.py --device cuda:0 -B 64 --resume_ckpt "logs/$RUN/model_3000.pt" --max_iterations 4000
~~~

## 参与开发

报告问题时请附上运行命令、随机种子、依赖版本、设备型号和报错信息。修改观测或网络时，请同步更新 [观测构建](envs/scenario/observations.py)、[PPO 编码器](point_rl/point_rl/algorithms/ppo.py) 和 [历史观测测试](tests/network_history.py)，并运行上面的 CPU 验证。
