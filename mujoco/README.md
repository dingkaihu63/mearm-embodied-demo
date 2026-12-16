# MeArm V1.0 在 MuJoCo 中的抓放仿真

打开 [MeArm.mp4](MeArm.mp4) 可以直接观看抓取、搬运与释放。Windows 下双击 **启动仿真.bat** 会运行一次 7.1 秒的三维仿真，结束后窗口保留在最后一帧，关闭即可退出。程序只运行本地物理仿真，不访问串口和摄像头。

![机械臂正从 A 向 B 搬运方块](preview.png)

## 实验

方块尺寸为 20 × 20 × 24 mm，质量 8 g。取放点距底座转轴 169 mm，方位分别为 −26° 和 +26°，两点相距约 148.17 mm。橙色方块有独立自由关节，仿真全程只向底座、两段臂和夹爪的四个位置执行器发指令。方块通过重力、桌面和两片指垫的接触运动。

| 同一条轨迹 | 最大抬升 | 双侧夹持且抬高超过 5 mm 的时间 | 最终距 B 点的水平距离 |
| --- | ---: | ---: | ---: |
| 指垫滑动摩擦系数 1.05 | 61.842 mm | 2.927 s | 0.402 mm |
| 全程张开夹爪 | 0 mm | 0 s | 148.169 mm |
| 低摩擦指垫，滑动摩擦系数 0.02 | 0 mm | 0 s | 148.147 mm |

这三次运行使用 MuJoCo 3.3.7，步长 0.5 ms。最终方块均接触桌面。接触检查覆盖夹爪、桌面、方块和主要臂段的简化碰撞盒，未记录意外接触或求解器警告。主试验中每 5 ms 采样一次，两个闭环连接点的最大位置偏差为 0.0197 mm，腕部最大倾斜为 0.158°。详见 [results.json](results.json)。

低摩擦组还减小了扭转摩擦参数。它展示了接触参数的影响，不能据此推出某种材料的摩擦系数或最低夹紧力。落点距离是一次给定初始位置下的模拟结果，不能用作实机重复定位精度。

## 模型依据与简化

原项目 [mearm-embodied-demo 的 README](https://github.com/dingkaihu63/mearm-embodied-demo/blob/c0b156a3ef49312f4a62ffc84fa6f6f307241410/README.md) 引用了 MeArm V1.0 图纸。这里使用 [MeArm 官方 V1.0 切割图及装配说明](https://github.com/MeArm/MeArm/tree/35398456ff3f1cded211198909bcd571d86102b3) 建立可编辑的 [mearm.xml](mearm.xml)。运行仿真所需的网格已随项目提供。

- DXF 的单位为厘米，外框 300 × 200 mm。换算后按 3 mm 板厚拉伸，底板外形约 144.1 × 95 mm。选用的两段主臂和辅助连杆孔距均为 80 mm。
- 场景中底板、两段主臂、辅助杆及两片指爪使用 DXF 导出的网格。另有四种参考零件保存在 meshes 中。每件的轮廓编号、孔、跨度和包围盒记录在 [measurements.json](meshes/measurements.json)。转换时对两处自交轮廓做了微小修整，仅涉及备用的 link13 和 triangle。原始 DXF 保持不变。
- 采用两组等效平行四边形闭环保持腕部水平。原机舵机摇臂传动简化为直接控制两段臂的角度，指爪通过一对反向转轴和等角约束联动。没有逐齿求解，也没有模拟螺钉、板材挠曲、传动间隙和全部自碰撞。
- 肩轴高度 67 mm、两闭环的杆间距 16 mm、腕轴至抓取中心的水平偏移 64 mm、指轴间距 18.4 mm 及附加指垫均为仿真假设。舵机外形、各部件质量与惯量、摩擦、阻尼及限位也需要实测。模型中的力矩上限依次为 0.16、0.18、0.18、0.09 N·m。
- 若要对应实体，优先量取各转轴与桌面的相对位置，标定舵机零位和角度映射，再用同一方块测指垫摩擦、夹持力和带载下垂。图纸无法单独验证供电能力或真实负载。

## 复现与修改

测试环境为 Windows、Python 3.12.10、MuJoCo 3.3.7 和 NumPy 2.5.5。Windows 上安装 Python 3.12 后，启动脚本会在当前目录创建 .venv 并联网安装依赖。打开三维窗口需要 OpenGL。仅查看 MP4 无需安装软件。

在仓库的 mujoco 目录下打开 PowerShell， 中可直接使用下列命令。

```powershell
.\run.bat
.\run.bat --open
.\run.bat --verify
```

第一条运行抓放，第二条运行张爪对照，第三条在后台计算三组结果并打印 JSON。也可在已激活的 Python 3.12 环境中执行以下命令。

```powershell
python -m pip install -r requirements.txt
python demo.py --view
python demo.py --report new-results.json
```

[demo.py](demo.py) 中的 STAGES 按时间、底座角、指垫中心高度和夹爪角定义各阶段。程序做五次多项式插值，并通过两段臂的平面逆运动学计算角度。修改臂长、取放位置或夹爪尺寸时，需同步调整 XML 中的关节、方块、桌面标识和脚本中的几何参数。默认验证要求抬升超过 55 mm，落点误差小于 2 mm，双侧夹持离台超过 2.5 s，同时张爪组保持原位。

如需重新生成网格或视频，先安装可选依赖。仅重新生成网格时需下载 [MeArm V1.0 原始切割图](https://github.com/MeArm/MeArm/blob/35398456ff3f1cded211198909bcd571d86102b3/hardware/Robot%20Chassis/v1/MeArmV1.0.dxf)，保存为 source/MeArmV1.0.dxf。原文件的 SHA-256 为 3aff75447bb59bc011be6a45cbb6fcb3cbb58069e36218907d11a862fb5397c4。网格输出到新目录，视频脚本会重新生成 MeArm.mp4 和 preview.png。非 Windows 系统可通过 MEARM_FONT 环境变量指定中文字体文件。

```powershell
python -m pip install -r requirements-extra.txt
python source/convert.py source/MeArmV1.0.dxf rebuilt
python render.py
```

## 署名与许可

MeArm V1.0 机械设计来自 MeArm.io / Benjamin Gray，见 [MeArm/MeArm](https://github.com/MeArm/MeArm) 和 [官方说明](https://github.com/MeArm/MeArm/blob/35398456ff3f1cded211198909bcd571d86102b3/README.md)。原图及在此基础上生成的三维网格、机械模型和渲染资料按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 共享。改动包括提取轮廓、局部修整、拉伸、重设坐标、简化装配、增加指垫和仿真参数。
