# Hierarchical-GNS
A hierarchical-GNS method designed by Lin and Gu

## 结合多尺度时空图和 Hamiltonian 动力学的 GNS 方法

图机器学习课程项目　林汉鹏、顾宇辽

程序按任务独立训练。第一阶段在隐空间推进动力学，生成初步模拟场。第二阶段从细网格、区域图和初步模拟场估计增量，再通过相容重构得到最终场。项目基于 [iGNS](https://thobotics.github.io/neural_pde_matching/) 修改，保留上游 LICENSE。

## 1. 代码导航

| 文件（相对 src/pde_matching） | 功能 |
|---|---|
| models/networks/igns_ph_ports.py | 隐状态推进，分离几何恢复、耗散与驱动 |
| data/plate_equilibrium.py、sphere_equilibrium.py、wave_equilibrium.py、coarse_mass.py | 各任务的约化物理修正 |
| models/networks/trajectory_refiner.py | _mesh_clusters 以分箱内的连通分量定义区域 |
| models/networks/direct_graph_field.py | 方向聚合、区域广播、跨尺度融合以及四路读出 |
| data/trajectory_projection.py | 状态与速率的相容重构、静态位置与位移约束 |

main.py 和 lightning_example/ 负责第一阶段训练。configs/ 是 Hydra 运行配置。scripts/ 包含冻结模型缓存、第二阶段训练、测试和兼容性检查。训练入口沿用上游的数据接口，基线与共享模块按原导入结构保留。

## 2. 安装与数据

建议使用 Python 3.10。以下 PowerShell 命令在解压后的项目根目录执行。先按设备安装与 PyTorch 2.1.2 匹配的 CUDA 或 CPU 版本，再安装项目依赖。

    python -m pip install -e .
    $env:PYTHONPATH = "$PWD/src;$PWD;$PWD/scripts"
    $env:WANDB_MODE = "offline"
    python scripts/train_direct_graph_field.py --help
    python scripts/evaluate.py --help

按 iGNS 项目说明获取并预处理 [Plate、Sphere、Wave](https://zenodo.org/records/18480131) 和 [Cylinder](https://github.com/google-deepmind/deepmind-research/tree/master/meshgraphnets)。数据、权重、缓存与实验输出需单独准备。各划分必须按轨迹隔离。

| 任务参数 | dataset_public 下的数据目录 | Hydra 实验名 |
|---|---|---|
| plate | plate_deformation | abaqus_plate_deformation_matching |
| sphere | sphere_cloth | sphere_cloth_matching |
| wave | wave_balls | wave_balls_matching |
| cylinder | cylinder_flow | cylinder_flow_matching |

## 3. 运行示例

以下为 Wave 小规模流程，用于说明接口。报告采用多轮继承权重训练，示例从头训练，不能直接重现报告数值。

    python main.py --config-name experiment/wave_balls_matching model=pde_matching_igns_ph_ports +skip_plots=true
    $ph = "path/to/your/model.ckpt"

将 $ph 换成第一阶段实际生成的可信检查点。使用新的输出路径，按相同协议建立三个缓存。

    foreach ($split in "train","val","test") {
        python scripts/cache_refinement_predictions.py wave $split $ph "cache/wave/$split" --count 16 --keep-readout --device cuda
    }

第二阶段使用固定的初步模拟场，以验证集 MSE 选择 best.pt。测试时使用同一份训练缓存确定归一化尺度。

    python scripts/train_direct_graph_field.py cache/wave runs/wave --device cuda --mode multiscale --reference-mode conditioned --joint-kinematic --spectral-closure --spacetime-closure --port-response --epochs 10 --samples-per-epoch 48 --learning-rate 0.0004 --seed 42
    python scripts/evaluate.py cache/wave runs/wave/best.pt --device cuda

## 4. 评价口径

evaluate.py 面向上面训练的四路读出模型。对评分节点的每个物理通道取误差平方，通道求和，节点、时间、窗口取均值。只用训练数据估计尺度，测试标签用于确定张量形状和最终评分。Cylinder 的验证和测试缓存需加 --matching-windows 6，训练缓存不加。每条轨迹六个窗口分别初始化，每窗 30 帧，起点速度与其前向差分等价于给定两帧速度。
