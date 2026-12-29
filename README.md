# drones_nav_genesis

在 [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) 中用 PPO 训练四旋翼无人机，根据局部 Mid360 雷达观测、机体状态和相对目标位置，在三维障碍物之间导航。每回合只有一个固定终点，策略直接输出总推力和三个机体系角速度指令。训练和评估均不使用 A*、全局地图输入或中间航点。

**项目状态**　当前版本为实验性仿真代码。仓库未附预训练权重。CPU 短训练可验证训练和加载流程，尚无收敛或真实飞行性能结论。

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

## 时序策略

每个决策时刻取当前扇区图与状态，另取过去 500、400、300、200、100 ms 的五组观测。每组为 17 维状态、3200 维扇区图和 1 个有效标记。各扇区图本身已融合多次扫描，相邻图有重叠。重置只清空对应实例的历史，空帧跳过 GRU 更新。每条 PPO 样本都保留完整窗口，打乱批次时仍在窗口内部按时序反向传播。每次从零隐状态重算窗口，计算与显存开销随窗口增长。

Actor 和 Critic 各有独立 CNN、GRU 和融合层。同一分支各时刻共享 CNN，方位轴环形填充。历史图特征加状态投影后经 GRUCell 输出 128 维记忆，与当前图特征 128 维和状态 17 维拼为 273 维。Actor 输出四维 Beta 动作分布，Critic 输出标量价值。

## 地图和课程

并行实例共享 40 × 10 × 4.5 米的三维地图与雷达网格，起终点各自随机。方箱、有限高圆柱、球和圆锥混合排列，每批候选位置中四分之一贴地，其余随机悬空。物理接触关闭，500 Hz 检测半径 0.2 米的机体球与实体的三维相交，安全奖励使用相同的表面距离。控制 50 Hz，15 秒超时，目标阈值 0.5 米。

1. 保持 4 个障碍，沿 x 方向的目标带上沿相对 -19.1 米依次推进 3、6、12、22、30、38.5 米。目标带宽 0.5 米，目标高度范围从 0.8～1.2 米逐步扩展到 0.8～3.6 米。
2. 维持最远目标，将障碍数量依次增至 12、24、40、64、88。总数包含横跨全宽的两类障碍。12 个起加入顶高 2.15 米的低墙，24 个起再加入下沿 1.85 米的悬空横梁。机体中心须先升至 2.35 米以上，再降到 1.65 米以下。
3. 每轮训练结束检查最近 512 个完成回合，成功率至少 80% 晋级并清空窗口。晋级或每 100 轮更换地图并重置所有实例。手动重置和被换图中断的回合不计入窗口。

生成器保护完整起终点横带以及连接两带的随机折线。以膨胀的三维轴对齐包围盒覆盖每个障碍，逐段检查路线，沿线为半径 0.2 米的机体留出额外 0.2 米净空。放置失败会报错。策略看不到这条折线。保证范围限于默认静态地图的几何连通性，飞行时限、控制能力和策略成功率需通过独立评测确认。

地图测试使用独立的分离轴判断，覆盖 11 档课程各 100 个种子。CPU 仿真测试核对实体尺寸、越墙与下穿的碰撞和奖励。

## 传感器扩展

Mid360 每帧 20,000 条射线，历史 10 Hz、5 帧，聚合到 80 × 40 扇区。环境重置时立即产生首帧。可在 envs/scenario/observations.py 的 ObsSpec 与 _build_obs_tensordict 中接入双目或深度观测，同时更新策略编码器和 drones_train.py 中的输入检查。当前未启用相机导航。

## 参与开发

报告问题时请附上运行命令、随机种子、依赖版本、设备型号和报错信息。修改观测或网络时，请同步更新 [观测构建](envs/scenario/observations.py)、[PPO 编码器](point_rl/point_rl/algorithms/ppo.py) 和 [历史观测测试](tests/network_history.py)，并运行上面的 CPU 验证。

## 许可与第三方代码

本项目的原创代码和文档采用 [MIT 许可证](LICENSE)。第三方代码与资源保留各自的许可条款。

仓库内附的 [TorchRL](point_rl/vendor/rl/LICENSE) 和 [TensorDict](point_rl/vendor/tensordict/LICENSE) 各自采用 MIT 许可证，授权范围限于对应组件。使用或再分发其他第三方代码和模型资源前，请核对各自的授权条款。
