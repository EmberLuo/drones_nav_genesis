# drones_nav_genesis

每回合只有一个固定三维终点。策略根据 17 维状态和 Mid360 历史点云扇区，输出总推力和机体系角速度。地图生成时的安全通道不输入策略。当前 CNN + GRU 模型为 v5，旧 MLP 权重不能直接续训。

## 时序策略

每个决策时刻取当前扇区图与状态，另取过去 500、400、300、200、100 ms 的五组观测。每组为 17 维状态、3200 维扇区图和 1 个有效标记。各扇区图本身已融合多次扫描，相邻图有重叠。重置只清空对应实例的历史，空帧跳过 GRU 更新。每条 PPO 样本都保留完整窗口，打乱批次时仍在窗口内部按时序反向传播。每次从零隐状态重算窗口，计算与显存开销随窗口增长。

Actor 和 Critic 各有独立 CNN、GRU 和融合层。同一分支各时刻共享 CNN，方位轴环形填充。历史图特征加状态投影后经 GRUCell 输出 128 维记忆，与当前图特征 128 维和状态 17 维拼为 273 维。Actor 输出四维 Beta 动作分布，Critic 输出标量价值。

## 本机使用

在仓库根目录运行。当前环境使用 Python 3.11.14、[Genesis 1.4.5](https://github.com/Genesis-Embodied-AI/genesis-world/releases/tag/v1.4.5)、PyTorch 2.10.0 和 Warp 1.11.1。scripts/start_env.sh 供新建环境使用。

~~~bash
conda activate drones_nav_genesis
python -m pip check
python tests/navigation_maps.py
PYTHONPATH=. python tests/navigation_cpu.py
PYTHONPATH=. python tests/network_history.py
python drones_train.py --device cpu -B 4 --max_iterations 10
~~~

显卡空闲时可运行下列训练。-B 为并行数，按显存调节。-e 指定日志名称，默认为 navigation3d。所有运行共用 config/envs/navigation.yaml 和 config/train/navigation.yaml 的任务定义。

~~~bash
python drones_train.py --device cuda:0 -B 64 --max_iterations 3000 --seed 42
~~~

将 RUN 改成实际训练目录名。只加载自己信任的配置和权重。恢复会读取模型、优化器、迭代数、课程阶段和成功窗口，并生成新地图。max_iterations 为目标总迭代数。旧场景的权重没有按新动作标定和新观测训练，应重新训练。

~~~bash
RUN=navigation3d_YYYY-MM-DD_HH-MM-SS-ffffff
python drones_train.py --resume_ckpt logs/$RUN/model_100.pt --max_iterations 3000
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100
python drones_eval.py -e "$RUN" --headless --seed 10042 --num_episodes 100 --final_stage
~~~

每回合重采样地图位置，障碍尺寸在创建场景时随机确定。默认使用断点难度，--final_stage 强制最难地图。输出 JSON 中 crash 包含 static_collision 等原因，不能相加。去掉 --headless 可显示场景，--record 启用录像。画面录制相机不参与策略决策。

## 地图和课程

并行实例共享 40 × 10 × 4.5 米的三维地图与雷达网格，起终点各自随机。方箱、有限高圆柱、球和圆锥混合排列，每批候选位置中四分之一贴地，其余随机悬空。物理接触关闭，500 Hz 检测半径 0.2 米的机体球与实体的三维相交，安全奖励使用相同的表面距离。控制 50 Hz，15 秒超时，目标阈值 0.5 米。

1. 保持 4 个障碍，沿 x 方向的目标带上沿相对 -19.1 米依次推进 3、6、12、22、30、38.5 米。目标带宽 0.5 米，目标高度范围从 0.8～1.2 米逐步扩展到 0.8～3.6 米。
2. 维持最远目标，将障碍数量依次增至 12、24、40、64、88。总数包含横跨全宽的两类障碍。12 个起加入顶高 2.15 米的低墙，24 个起再加入下沿 1.85 米的悬空横梁。机体中心须先升至 2.35 米以上，再降到 1.65 米以下。
3. 每轮训练结束检查最近 512 个完成回合，成功率至少 80% 晋级并清空窗口。晋级或每 100 轮更换地图并重置所有实例。手动重置和被换图中断的回合不计入窗口。

生成器保护完整起终点横带以及连接两带的随机折线。以膨胀的三维轴对齐包围盒覆盖每个障碍，逐段检查路线，沿线为半径 0.2 米的机体留出额外 0.2 米净空。放置失败会报错。策略看不到这条折线。保证范围限于默认静态地图的几何连通性，飞行时限、控制能力和策略成功率需通过独立评测确认。

地图测试使用独立的分离轴判断，覆盖 11 档课程各 100 个种子。CPU 仿真测试核对实体尺寸、越墙与下穿的碰撞和奖励。

## 传感器扩展

Mid360 每帧 20,000 条射线，历史 10 Hz、5 帧，聚合到 80 × 40 扇区。环境重置时立即产生首帧。可在 envs/scenario/observations.py 的 ObsSpec 与 _build_obs_tensordict 中接入双目或深度观测，同时更新策略编码器和 drones_train.py 中的输入检查。当前未启用相机导航。
