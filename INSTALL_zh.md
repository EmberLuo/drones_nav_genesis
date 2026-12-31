# 安装与训练

[项目首页](README_zh.md) · [English](INSTALL.md)

在 Linux 下准备好 Conda 和 C++ 编译器，从项目根目录运行。安装脚本会新建独立环境，并编译项目附带的 TensorDict 和 TorchRL 扩展。已有环境可以跳过第一条命令。本机验证使用 Python 3.11、Genesis 1.4.5、PyTorch 2.10.0 和 Warp 1.11.1。

~~~bash
bash scripts/start_env.sh
conda activate drones_nav_genesis
python tests/run.py
~~~

CPU 测试会在临时目录完成一轮训练。首次运行需要编译物理引擎和雷达内核。GPU 训练还需要兼容的 NVIDIA 驱动和 CUDA 版 PyTorch。

## 训练

~~~bash
python drones_train.py --device cuda:0 -B 1024 --max_iterations 600 --seed 42 --terrain-seed 0
~~~

想看训练过程，可以把 `-B 1024` 改成 `-B 16 --vis`，镜头跟随第 0 架无人机。每次训练都会在 `logs/` 下新建目录，写入 `config.yaml` 并每 10 轮保存一次模型。配置文件和模型放在同一目录。将下方的 `RUN` 换成实际目录名。

~~~bash
python drones_train.py --resume_ckpt logs/RUN/model_300.pt --max_iterations 600 --terrain-seed 0
~~~

续训会恢复权重、优化器和计数器，从新回合开始，结果写入新目录。请沿用原训练参数。只支持网络架构相符的 v3 三维速度模型。

## 评估

~~~bash
python drones_eval.py logs/RUN/model_600.pt --view --count 1 --batches 1 --terrain-seed 57
for map in 57 101 202 303; do
  python drones_eval.py logs/RUN/model_600.pt --terrain-seed "$map" --seed 9100 --count 256 --batches 1 --output "logs/RUN/map_$map.json"
done
~~~

评估采用确定性动作，每批只统计各环境的首个回合。地图种子决定障碍物布局，任务种子决定起终点采样。JSON 记录直线受阻、到达及各类失败次数，碰撞已计入坠毁统计。
