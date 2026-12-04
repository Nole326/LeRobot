# Dependency inventory

期末 Pick & Place 使用 Isaac Sim 4.5.0、Isaac Lab 2.1.1 与课程版 LeIsaac 0.1.2。镜像获取和容器内启动命令见[环境与数据](../course/pick_place/README.md#环境与数据)。

Choose the task using the [runtime/interface comparison](TASKS.md). LiftCube and PickOrange are current development tracks, not interchangeable installations.

## PickOrange ACT

训练和推理使用 LeRobot 0.4.2、PyTorch 2.7、torchvision 0.22、NumPy 和 safetensors。PyAV 解码原始双相机视频，OpenCV 将 EE 姿态转换为旋转向量。请按 PyTorch 的平台选项安装匹配的 torch/torchvision，再在同一环境中安装 `lerobot==0.4.2`。ACT 训练默认离线记录曲线，需在训练环境安装 `swanlab==0.10.3`。仅保留本地 `loss.jsonl` 时可设置 `LEROBOT_SWANLAB_MODE=disabled`。仿真端使用 LeIsaac 的 SO-101 关节标定。命令和接口见[学习策略指南](../course/pickorange/act/README.md)。

Training and inference run in the LeRobot policy environment. PyAV reads the camera streams, and OpenCV decodes the EE orientation. Install `swanlab==0.10.3` for offline or online training curves. Set `LEROBOT_SWANLAB_MODE=disabled` to keep only the local loss log. The simulator provides robot kinematics and motor calibration.

## Current LiftCube runtime

LiftCube uses the separately distributed `isaac-lab:4.5.0-v2.1.1-leisaac-v0.1.2-src` image: Isaac Sim 4.5.0, Isaac Lab v2.1.1 and LeIsaac v0.1.2. Obtain it through the [image guide](../course/liftcube/README.md#运行环境--runtime), which includes the SJTU share link and image acquisition instructions. Preserve its bundled Torch/CUDA and source paths; the historical snapshots below are not a replacement for this runtime. PyArrow/PyAV are optional dataset-reading dependencies that may need a compatible install inside the application environment.

The optional [LiftCube generalization environment](LIFTCUBE_GENERALIZATION.md) uses OpenUSD, NumPy and Pillow to generate object scenes from the course assets. Its RGB controller also uses SciPy.

## PickOrange runtime

Follow the [PickOrange guide](PICK_ORANGE.md). Its diagnostic launchers expect a separate Isaac Sim/IsaacLab runtime with Python3.11 `venv_sim`/`venv_bc` overlays. The public task source is pinned LeIsaac0.4.0 with IsaacLab2.3.0; the repository does not supply an equally locked matching image/installation. Verify the actual simulator version and imports instead of deriving them from a constraint filename or installing over the LiftCube image.

Kitchen/SO101 assets are external and listed below. `course/constraints-isaac51.txt` records a conflicting historical dependency experiment, not a supported unified installation recipe. Complete model backends need their own compatible environments and task adapters.

## Scripted controllers and planar control

The [LiftCube visual control script](SCRIPTED_LIFTCUBE.md) supports NumPy/SciPy with a verified fixed SO-101 joint chain, or LeRobot `RobotKinematics` with Placo and a matching URDF. The offline chain exporter additionally requires the runtime's USD Python API.

The [PickOrange visual control script evaluator](../course/pickorange/visual/README.md) uses the PickOrange simulation environment, SO-101 USD, scene assets, NumPy, SciPy, OpenCV and SwanLab 0.10.3. Install Pillow to save optional debug images. Its CPU tests use the pinned OpenCV headless package in the [source-check workflow](../.github/workflows/source-check.yml). The evaluator's `--check` and `--help` use only the Python standard library.

The optional [planar EE layer](PLANAR_EE_DEVELOPMENT.md) uses NumPy/SciPy and a matching fixed joint chain, without Placo. Use the existing compatible application environment; neither controller requires demonstration data or trained weights. The [LiftCube simulation profiles](../course/liftcube/configs/scripted) include the matching joint chain, TCP and workspace calibration. Recalibrate these values when changing the robot or scene. The simulator-pose camera provider is an explicitly opted-in development path, not the unreleased formal calibration SDK.

## Optional VLA backends

Training and policy evaluation use [SwanLab](SWANLAB.md), pinned to `swanlab==0.10.3` by the LiftCube `logging` extra and CPU CI. Install it in the actual training/evaluator environment without replacing bundled simulator Torch/CUDA. Offline mode needs no login; online mode requires the user's own private destination and safe authentication. No credentials or maintainer-specific project bindings are shipped.

The four inference wrappers live under `course/liftcube/src/starter/models/`. Their CPU boundary tests require NumPy, CPU Torch and PyYAML only; they do not import native model libraries or fetch weights. See [VLA interfaces](VLA_INTERFACES.md#cpu检查--cpu-checks) for an isolated test environment and fixed backend revisions.

Full loading uses separate optional environments: pinned LeRobot v0.4.2 for SmolVLA, author-matched VLASH for SO101 PI05, GR00T N1.5, or the pinned SO101 OpenVLA-OFT implementation. These are not interchangeable installations and are not vendored together. Preserve the simulator's existing dependencies; use a validated inference-service boundary when they cannot coexist. Model, tokenizer, processor, statistics and trained head files must be provisioned locally under their own licenses before loading.

Concrete checkpoint/dataset URLs and revisions are listed in [resources](RESOURCES.md). The PickOrange GR00T service and full-episode source port live in [course/pickorange](../course/pickorange/README.md); its audit requires NumPy and h5py, while the simulator and model processes retain separate dependencies. CPU CI installs h5py 3.12.1 and SciPy 1.14.1 for trajectory and controller fixtures.

Native imports can require more than the policy class: VLASH's package initialization imports its declared Reachy SDK dependencies, while OFT imports its RLDS utilities even for inference. OFT uses its own Transformers fork, TensorFlow 2.15/TFDS and `dlimp`; the plain OpenVLA environment is insufficient. A CPU-only dependency check may use TensorFlow CPU 2.15 with NumPy 1.26 in a separate environment. Resolve and pin those dependencies before real loading rather than editing shared dependencies or stubbing missing modules. The loader uses pinned processor classes instead of enabling arbitrary checkpoint Python code.

## Complete source snapshots

| Project | Fixed official source | Included |
| --- | --- | --- |
| LeRobot | https://github.com/huggingface/lerobot/tree/58f70b6bd370864139a3795ac3497a9eae8c42d5 | Entire tracked tree: policies, training, data, hardware, tests, docs, package metadata |
| LeIsaac | https://github.com/LightwheelAI/leisaac/tree/24d3bcd3f1e4585740fc79921782c41617237812 | Entire tracked tree, with expanded IsaacLab dependency |
| IsaacLab | https://github.com/isaac-sim/IsaacLab/tree/3c6e67bb5c7ada942a6d1884ab69338f57596f77 | Entire framework, controllers, tasks, tests, docs and build files |
| Integration utilities | course/scripts and scripts | Independent diagnostic tools, constraint examples, source audit and fixture recovery |

ACT, SmolVLA and SAC/HIL-SERL implementations are already in LeRobot; separate repositories are not needed for those included implementations. Optional backends/hardware extras remain declared in original package metadata; this is not a claim they are all installed.

## External components

| Component | Source | Treatment |
| --- | --- | --- |
| Isaac Sim / runtime | nvcr.io/nvidia/isaac-lab:2.3.0 | Obtain official image under its terms; verify actual runtime after pull. No image binaries in Git |
| Python dependencies | Upstream pyproject/extension metadata; course/constraints-*.txt | Resolve in compatible isolated application environments, retaining image-shared torch/CUDA |
| PickOrange kitchen / SO101 USD | manifests/external_assets.json and course/scripts/prepare_assets.py | Official download information; download to approved asset storage |
| LFS test fixtures | manifests/lfs_objects.json | All 45 binaries are included and verified; recovery tool supplied |
| Pretrained policies | Upstream model docs/cards | Select and record the version before use; no arbitrary weights claimed as included |
| Real-robot calibration | LeRobot hardware modules and optional dependencies | Configure for the actual device; private calibrations not published |
| Formal task environment/scoring | External task provider | Supplied separately; no invented implementation of undisclosed protocols |

This is a complete snapshot of the three selected application projects, not an offline mirror of every Python/CUDA/system package. Additional repositories become dependencies when actually selected and pinned. RoboTwin/rl-garden are not runtime dependencies here.
