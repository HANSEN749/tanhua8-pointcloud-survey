# 探花巷 8 号 · 古建点云现状复核

面向修缮设计人员和点云开发者。本项目从 LAS/LAZ 提取建筑现状，重点记录墙身歪斜、柱间厚度、窗洞和拱门返边。三轮成果保留在同一仓库，便于追溯修改。

![整栋和入口侧同视角对比](results/03-reviewed/图纸预览/01_整栋与入口侧.png)

## 看图

- [重点修正对照册（4 页）](results/03-reviewed/重点修正_旧版新版与点云.pdf) · 第 2 页为 N 墙二层同高切片，第 3 页为入口拱门返边。
- [平面与四向立面（8 页）](results/03-reviewed/探花巷8号_平面与四向立面对照.pdf) · 含两层平面、洞口索引和墙面偏差图。
- [独立留出点复核记录](results/03-reviewed/复核记录.json) · [构件关系](results/03-reviewed/构件关系.json) · [历轮墙面核查](results/03-reviewed/历轮墙面核查.json)
- [早期整栋与歪墙样段](results/01-survey) · [上一版图纸](results/02-components) · [本轮复核成果](results/03-reviewed)

## 运行工具

准备一份已配准、Z 轴向上的单栋 LAS 或 LAZ。Mac 用户可以双击工具目录中的启动脚本，也可以用命令行。

```sh
cd tool
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py "/path/to/building.las" --mode discover
```

程序在本机生成候选模型、图纸及逐墙复核记录。公开仓库提供静态成果和源码，原始点云、三维模型、嵌入几何的浏览页和基线网格保留在本地。专案前后版本的数值回放需要原始扫描与旧版基线网格。可选视觉接口支持设置服务地址、模型和密钥环境变量，仓库附配置示例。

[工具使用说明](tool/使用说明.md) · [项目经验与交接](docs/项目经验.md) · [开源许可](LICENSE)
