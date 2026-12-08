# CRC131 首轮整片分割部署交接

当前冻结版为 **fewclick-structure-12_8-joint**，选用直接联合训练的 arm0 最后一步（262）。点、框和闭合自由路径共用一个原生 HG-mix 解码器。推理加载 HG_mix.pt 和 arm0.pt 两个文件，二者共同组成一个模型。默认概率阈值为 0.5。旧 Spatial 版 fewclick-structure-12_8 的冻结包和对应 HANDOFF.md 仍在同级目录，可用于回放历史结果。

## 共享盘和运行环境

目标机需要 Linux、Python 3.10、可用的 CUDA GPU、libvips 和 TIFF 解码支持。验证环境为 torch 2.9.1+cu128。已有同版本环境可直接激活；新环境先安装匹配驱动的 CUDA 版 PyTorch，再安装发布目录中的 requirements.txt。启动时检查原生基座和联合训练增量的 SHA-256。发布包自带原生运行代码快照 runtime.zip。

| 用途 | 路径 |
|---|---|
| 新版入口、权重、用例和校验清单 | `/nfs-medical3/zyh/fewclick_v3/deploy/fewclick-structure-12_8-joint/` |
| 共享 Phikon-v2 骨干和图像预处理器 | `/nfs-medical3/zyh/fewclick_v2/model_weights/phikon-v2/` |
| 原生构造函数校验的初始化文件 | `/nfs-medical3/zyh/v4/phase1/models/deeplabv3_resnet50_coco-cd0a2569.pth` |
| 原验证集、点位和配对结果 | `/nfs-medical3/zyh/fewclick_v3/runs/unified_wsi_1208_193000/` |

上述共享依赖按原绝对路径挂载；本节自带的 CRC 示例还需能读取 `/nfs-medical/` 下的原片。保持 Phikon-v2 的原许可。运行前可执行以下命令，输出写入本机工作目录。

```bash
export FC_APP=/nfs-medical3/zyh/fewclick_v3/deploy/fewclick-structure-12_8-joint
export PYTHONPATH=/nfs-medical3/zyh/fewclick_v2/vendor/phikon-v2
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 VIPS_CONCURRENCY=2
(cd "$FC_APP" && sha256sum -c SHA256SUMS && sha256sum -c shared.sha256)
python "$FC_APP/infer.py" "$FC_APP/example.json" ./joint-demo
(cd ./joint-demo && sha256sum -c "$FC_APP/example-masks.sha256")
```

示例选取历史评测中的脂肪任务，使用当时的一正一负、紧框和外轮廓。该命令一次读取整片，生成 points、box、path 三组 NPY 布尔掩膜和同名 PNG 叠加图。每个输出格约覆盖原片 32×32 像素，索引为 [行,列]。验收指纹来自本机验证环境；不同 GPU 或软件栈的浮点差异可能影响阈值附近的格子。

## 换片或接入交互界面

复制 example.json 到可写目录，将 slide 改为新的 level-0 RGB H&E 切片绝对路径。在查看器中选一个 1024×1024 原片像素的示例窗口，origin 填该窗口左上角的 level-0 整数 [X,Y]。各提示都在这个窗口内表达。建议使用与当前 CRC 数据接近的扫描倍率，入口按原始像素采样。

| 字段 | 坐标约定 |
|---|---|
| points | 依次为一个正点和一个负点，各为局部 512×512 输入上的 [x,y]。若前端传来相对原片左上边界的连续坐标，转换为 (X−originX)/2−0.5、(Y−originY)/2−0.5。 |
| rect | 局部 512 网格的整数 [左,上,右,下]。原片框减去 origin 后除以 2，左上向下取整，右下向上取整。右下界为开区间。 |
| path | 局部整数像素顶点，最后一个点自动连回第一个。rect 必须包住全部顶点，可用最小坐标和最大坐标加一构造。画框或路径时在窗口内留出外圈，供模型抽取负锚点。 |

例如，若只看框选，保留 slide、origin，并设置 `"prompts":{"box":{"rect":[80,120,260,310]}}`。纯点使用 `"prompts":{"points":{"points":[[150,180],[330,220]]}}`。自由路径的完整格式见 example.json。框内再加一正一负时，可在 prompts 的 mixed 项下同时给 rect 和 points。输入一张片、一个示例窗口即可运行，无需远端真值。旧 Spatial 的 64 通道整片特征缓存与本版输入接口不兼容。

推理取原生 1×、2×、4× 视野，以 768 个 level-0 像素步移覆盖全片，将重叠窗的概率取均值后以 0.5 生成掩膜。本版冻结的是首轮交互，多轮补点和上一轮掩膜未纳入发布接口。

## 对照结果

训练使用 131 张 CRC 切片、11 类组织。8 张历史测试片以相同提示回放，各类组织等权，表内为整片 Dice／严格远端 Dice。

| 提示 | 配对任务 | v2 HG-mix | 本次冻结版 |
|---|---:|---:|---:|
| 一正一负 | 88 | 0.4717／0.3657 | 0.5297／0.4151 |
| 紧框 | 79 | 0.3544／0.2633 | 0.3846／0.2847 |
| 自由路径 | 79 | 0.4442／0.3308 | 0.4770／0.3627 |

区域提示由示例标注模拟，v2 通过区域内外锚点接受同一提示。纯点提升主要来自默认阈值下误报减少；整片逐任务平均召回率由 0.8095 降到 0.7278。部署验收时同时查看误报和漏检。
