# LiftCube 单物体泛化环境 / Single-object generalization

本环境基于课程提供的 SO-101 LiftCube 场景。按目录编号生成一个物体，用视觉控制脚本或特权 state 控制脚本执行抓取与抬升。视觉控制脚本通过前视 RGB、关节反馈和相机标定定位物体、跟踪轮廓并对齐夹面。特权 state 控制脚本读取物体在机械臂基座坐标系中的位置和偏航角。

This single-object environment uses the course SO-101 LiftCube scene. Generate an object by catalogue ID, then run either controller. The visual controller aligns the gripper using the front RGB image, camera calibration and joint feedback. The privileged-state controller reads the object's position and yaw in the robot base frame.

## 仿真与接触几何 / Simulation and contact geometry

- 物理频率为 60 Hz，关节指令频率为 30 Hz。重置时，物体中心在课程场景的初始高度上增加 `(物体高度 − 30 mm) / 2`，水平位置和朝向由摆放 seed 决定。评测器在每次带 seed 的重置前恢复前视相机名义位姿，渲染并刷新传感器。
- 机械臂连杆和指垫使用可见网格建立碰撞面。默认桌面使用静态三角网格。PhysX 的位置和速度求解迭代次数下限分别为 255 和 4。物体密度按目录质量与碰撞体体积计算。
- **正四棱柱**的水平尺寸取正方形底面的对角线。碰撞盒绕局部 Z 轴旋转 45°，边长为对角线除以 √2，高度取自网格。盒体的八个角点与可见网格重合。

Physics runs at 60 Hz and joint commands at 30 Hz. At reset, the object centre is offset vertically by half the difference between its height and 30 mm. The placement seed controls horizontal position and orientation. Before each seeded reset, the evaluator restores the nominal front camera pose, renders and refreshes the sensor.

The arm links and finger pads use mesh-aligned contact surfaces. The default tabletop is a static triangle mesh. PhysX uses at least 255 position iterations and four velocity iterations. Object density is calculated from the specified mass and collider volume. For regular square prisms, the catalogue width is the base diagonal. The box collider rotates 45° about local Z, with side length equal to the diagonal divided by √2 and height taken from the mesh.

## 物体目录 / Catalogue

![LiftCube 形状与属性泛化：已见与未见形状，以及各形状共用的颜色、外观和质量 / Seen and held-out shapes and shared attributes](../assets/liftcube-shapes-and-attributes-8k.png)

[打开 8K 原图 / Open the 7680 × 4320 PNG](../assets/liftcube-shapes-and-attributes-8k.png)。图中各物体按自身网格绘制，显示大小已归一化。实际尺寸见下表。

196 种几何尺寸 × 12 种颜色 × 11 种外观 × 5 档质量，共 129,360 个场景。按零起始编号生成，范围为 0–129359。

| 分组 / Split | 形状 / Shape | 尺寸 / Dimensions |
| --- | --- | --- |
| 已见 / Seen | 方块、球体 / cube, sphere | 30 mm 基准的 85%、90%、100%、110%、115% |
| 已见 / Seen | 长方体、圆柱 / box, cylinder | 长方体长 32/36/40、宽 18/22/28、高 27/30/33 mm；圆柱直径 20/24/28、高 24/30/36 mm，另含等比对照 |
| 已见 / Seen | 棱柱 / prisms | 三至八棱，外接圆直径 20/24/28、高 24/30/36 mm，另含其他截面与朝向 |
| 未见 / Held-out family | 椭球、四棱锥 / ellipsoid, square pyramid | 椭球三轴独立变化，含 45 × 20 × 30 mm；四棱锥底宽和高度独立变化 |

每种几何均有红、绿、蓝、黄、橙、黑、棕、青、紫、灰、粉、象牙白；纯色、纵纹、横纹、斜纹、格纹、渐变、圆点、波纹、暗色、哑光和亮面；质量为 8–12 g，间隔 1 g。已见形状占 100,320 项，未见形状占 29,040 项。“未见”按形状家族划分。

Each geometry is crossed with every colour, appearance and mass. Colour and texture affect rendering, while mass changes the rigid body. The held-out label refers to the family split in this catalogue.

## 生成与运行 / Generate and run

在[课程配套环境](../course/liftcube/README.md)内，从仓库根目录进入以下目录。将 `COURSE_SCENE` 设置为课程镜像中原始 `table_with_cube/scene.usd` 的路径，保留其相邻资源。生成器使用 OpenUSD、NumPy 和 Pillow，视觉控制器还使用 SciPy。下例使用目录编号 138，即底面对角线 24 mm、高 36 mm、质量 8 g 的纯红色正四棱柱。每次评测使用新的输出目录。

Run in the matching course simulator environment. Point `COURSE_SCENE` at the original scene in that installation with its adjacent assets intact. The generator writes separate scene layers and textures alongside the requested output. Keep these relative paths together. The example uses catalogue ID 138, a solid red square prism with a 24 mm base diagonal, a height of 36 mm and a mass of 8 g.

```bash
cd course/liftcube
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m starter.scripts.object_catalog --source "$COURSE_SCENE" \
  --id 138 --output runs/objects/000138.usda
python -m starter.scripts.evaluate_scripted --run-simulation \
  --object-scene runs/objects/000138.usda --config configs/scripted/generalization.yaml \
  --calibration configs/scripted/front_rgb.json --runtime-camera-calibration --output runs/general-rgb-138
python -m starter.scripts.evaluate_scripted --run-simulation \
  --object-scene runs/objects/000138.usda --config configs/scripted/generalization.yaml \
  --calibration configs/scripted/privileged_state.json --privileged-state --output runs/general-state-138
```

两种控制脚本都使用摆放 seed 42000、42001，按环境的原生抬升判据分别计分。8 秒和 16 秒对应 480 和 960 个物理步。首次抓取成功指本回合达到抬升判据且此前重抓次数为零。运行清单记录场景和控制器，逐步日志记录重抓次数。

Both controllers use placement seeds 42000 and 42001 and are scored separately using the native lift criterion. The 8- and 16-second windows correspond to 480 and 960 physics steps. First-grasp success means the episode reached the lift criterion with zero retries. The run manifest identifies the scene and controller, and the step log records retries.
