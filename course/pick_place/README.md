# Pick & Place 真机任务 / SO-101 Pick & Place

从四块积木中抓起黄色目标，将它平放在 10 × 10 cm 红框内，松开夹爪并抬离积木。其余三块为干扰物。课程考查布局变化。训练与采集使用布局 0–49，最终仿真评测使用留出布局 50–59，真机按课程图纸测试三个已见布局和三个未见布局。任务定义、训练与提交要求见[课程说明](https://github.com/Muksaki/lerobot-rl-sjtu26#readme)。

## 环境与数据

使用课程提供的 [Docker 镜像](https://pan.sjtu.edu.cn/web/share/9eff51729bdbeea0b0faf234fc761b24)，访问码见课程期末作业 PDF。镜像包含 Isaac Sim 4.5.0、Isaac Lab 2.1.1、学生版 LeIsaac 和课程 Starter。仿真任务为 `LeIsaac-SO101-PickPlaceMulti-Cube-v0`，环境源码见[课程 LeIsaac](https://github.com/Muksaki/Leisaac)。可用 `docker load -i <课程镜像.tar>` 导入，再按课程说明启用 GPU 并挂载本仓库和可写的输出目录。

课程流程从 SO-101 关节与相机标定开始。用遥操在训练布局采集演示，将相机参数写入 `calibration/camera.json`，按实测视角重渲染并转换为 LeRobot 数据集。随后进行 BC 初始化、RL 训练、留出布局评测和真机评测。训练与部署入口见[课程 Starter](https://github.com/Muksaki/lerobot-rl-sjtu26/tree/main/startcode-lerobot)。

## 控制脚本

| 入口参数 | 输入 | 控制方式 |
| --- | --- | --- |
| `vision` | 前视与腕部 RGB、六维实测关节位置、固定相机标定 | 前视拟合积木并用四条边和已知尺寸定位红框。腕部图像、实际开度和关节到位情况辅助判断持物与下放，空抓时重新定位。 |
| `state` | 仿真积木位姿、目标区中心、六维实测关节位置 | 仅用于训练布局的仿真诊断。末段对齐后预收夹爪，稳定闭合后起抬，释放后边开爪边撤离。 |

两种脚本共用关节运动学和 30 Hz 六维绝对电机目标，前五维为臂关节的归一化位置（−100 至 100），第六维为夹爪开度（0 至 100）。双路 RGB 各 640 × 640，按前视在左、腕部在右拼接。视觉脚本使用固定安装的腕部手眼参数和已标定的红框位置。真机使用前需测量相机内参、手眼外参、桌面高度及框位。此入口运行课程仿真，实机通过课程部署接口执行学习策略。

课程提交使用 BC 和 BC+RL 学习策略。按课程 Starter 的规定，学习策略推理只读取公开观测，训练时可在奖励塑形中使用特权状态。下文两套脚本的对照成绩单列为开发实验。

## 运行与复现

在课程容器内执行。将 `TASK` 指向本仓库的 `course/pick_place` 目录，工作目录设为课程 Starter，以加载该任务的 `starter` 包、配置和相机模板。

```bash
export TASK=/workspace/LeRobot/course/pick_place
cd /lerobot-rl-stu/startcode-lerobot
export PYTHONPATH="$PWD/src:/leisaac/source/leisaac:${PYTHONPATH:-}"
for controller in vision state; do
  /isaac-sim/python.sh "$TASK/evaluate.py" "$controller" --layouts 15 \
    --startup-seed 31607 --seed-base 29000 --output "results/$controller-29015.jsonl"
done
```

可用 `--camera FILE` 为渲染器和视觉控制脚本指定同一份课程格式的相机标定。腕部标定留空时沿用课程固定安装；更换安装后需复核指垫在腕部画面中的观察区域。

每次运行使用新的输出文件。每行记录一个回合的布局、种子、动作延迟、分阶段日志和实际步数。按 `first_attempt_success` 统计第一次抓取后完成整任务的场数，按 `success` 统计整任务成功场数。`attempts` 记录完成定位后开始执行抓取流程的次数。课程仿真物理频率为 120 Hz，每场最多 900 个控制步。课程成功判定要求积木全部角点落入框内、一个面平放、夹爪张开且抬离积木，连续满足 10 个控制步。

| 同场仿真评测 | 首次抓取后完成 | 整任务成功 | 成功步数中位数 |
| --- | ---: | ---: | ---: |
| 双相机视觉控制脚本 | 95/100 | 100/100 | 229 |
| 特权 state 控制脚本 | 100/100 | 100/100 | 223 |

上述成绩来自训练布局的扰动测试。每种脚本分别启动四次，按下表传入 `--layouts`、`--seed-base` 和 `--startup-seed`。各回合叠加相机安装与位姿、光照、颜色、RGB 增广和 0–2 步动作延迟。

| 布局 | 回合种子基数 | 安装种子 |
| --- | ---: | ---: |
| 0、2、…、48 | 29000 | 31606 |
| 1、3、…、49 | 29000 | 31607 |
| 0、2、…、48 | 29100 | 31608 |
| 1、3、…、49 | 29100 | 31609 |

## English

The SO-101 picks the yellow brick from four objects and places it flat inside a 10 cm square. Run the commands above in the course image. The visual controller uses two RGB cameras, measured joints and fixed calibration. The privileged controller reads the simulated brick pose and goal center for diagnostics on training layouts. Submitted BC and BC+RL policies use public observations at inference. Both send six absolute motor targets at 30 Hz. The table reports simulation results on 50 training layouts under two episode seeds per layout. The course evaluates learned policies separately on ten held-out layouts and six physical layouts. See the [course guide](https://github.com/Muksaki/lerobot-rl-sjtu26#readme) for calibration, training and hardware deployment.
