# fewclick-structure-12_8 部署交接

冻结 2026-12-08 的首轮整片推理版本。离线部署包为 `fewclick-structure-12_8.tar.gz`，解压后入口在 `fewclick-structure-12_8`。共享 NFS 已提供解压好的冻结版本和经校验的离线包。包内包含训练 1,200 步的 Spatial 解码器、HG-mix 像素特征投影（含 BatchNorm 缓冲）、推理实现、权重指纹和三个合成验收用例。原始 WSI 可直接从目标机挂载的 NFS 读取。共享盘上已有固定版本的 Phikon-v2，使用范围参照原许可。[Phikon-v2 许可](https://huggingface.co/owkin/phikon-v2/blob/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd/LICENSE.pdf)

发布包 SHA-256 为 `8fc68fb8d159df1287fec0ae0df008aa56fbe37e0163b1b1ad81877f86049078`。

## 1. 安装与验收

以下命令针对 Linux、Python 3.10。已验证的 GPU 环境使用 PyTorch 2.9.1+cu128。系统需安装 libvips，读取厂商格式时需启用对应 WSI 解码器。Ubuntu 可用 `sudo apt-get install libvips42 libopenslide0`，新版发行版可能使用 `libvips42t64` 和 `libopenslide1`。

```bash
# 若挂载点不同，只改第一行。后续输出写在当前工作目录。
export FC_SHARE=/path/to/shared/project-root
export FC_APP="$FC_SHARE/fewclick_v3/deploy/fewclick-structure-12_8"
export FC_BACKBONE="$FC_SHARE/fewclick_v2/model_weights/phikon-v2"
mkdir -p "$HOME/fewclick-structure-demo"
cd "$HOME/fewclick-structure-demo"
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r "$FC_APP/requirements.txt"
OMP_NUM_THREADS=2 python "$FC_APP/smoke.py"
```

三种提示依次输出 clicks 52、box 79、path 84 个前景格，并自动比对原研究推理代码产生的完整掩膜 SHA-256。此步在 CPU 即可验证权重、坐标和解码路径。已有本版 HG-mix 缓存可直接跳到第 3 步。

## 2. 从原始 WSI 生成特征

```bash
# 将此变量设为本机能读取的切片绝对路径
export FC_SLIDE=/data/slide.tif
python "$FC_APP/infer.py" cache "$FC_SLIDE" slide.features.npy --backbone "$FC_BACKBONE" --device cuda
```

CLI 会核查三个骨干文件和投影权重的 SHA-256。输入按 level 0 的 8 位 RGB H&E、约 0.25 µm/px 设计；缓存工具按原生像素采样，不会按不同扫描倍率自动校正。每个视野取 1024 × 1024，步移 768，边缘补白，缩到 512 后做 HG-mix 的整窗与四象限融合。投影后按格合并重叠窗并归一化，保存 float32 的 H × W × 64 NPY，H、W 分别为原图高、宽除以 32 后向上取整。磁盘占用约 H × W × 256 字节。重复交互直接复用本片缓存。

部署提取的是当时 Spatial 真正读取的 fine pixel embedding 分支。与原研究版完整 Pilot 的单窗投影在两个独立随机 RGB 输入上逐格比较，GPU 最大绝对误差均为 0。历史缓存构建有时会为预定提示额外加入一窗，新平台从原片重建统一覆盖网格，局部重叠融合可能存在差异。严格复现历史整片预测时可从历史 NPZ 取出 features 数组作为 NPY 输入。

## 3. 输入提示，查看预测

```bash
echo '{"box":[5,5,20,29]}' > prompt.json
python "$FC_APP/infer.py" predict slide.features.npy prompt.json mask.npy --threshold 0.5 --device cuda --slide "$FC_SLIDE" --overlay preview.png
```

示例坐标只演示格式。浏览器或查看器需要先把屏幕点击逆变换到 level-0 原片像素，再转到本网格。提示采用 xy 顺序，数组用 [y,x] 读取。正负点坐标分别向下取整 x/32 和 y/32。紧框左上向下取整、右下向上取整，右下界为开区间。路径顶点用浮点 x/32、y/32，最后一点自动连回第一点。

| 用户操作 | prompt.json 示例 |
|---|---|
| 仅正负点 | `{"positive":[[10,12]],"negative":[[22,13]]}` |
| 自由路径 | `{"path":[[5,6],[14,7],[18,20],[9,28]]}` |
| 框内加点 | `{"box":[5,5,24,29],"positive":[[10,12]],"negative":[[22,13]]}` |

每次可给一个紧框或一条闭合路径，可同时传正负点。mask.npy 是与特征格对齐的布尔数组；preview.png 是叠加在原图缩略图上的蓝色预测。更换 JSON 后重新运行 predict。默认阈值冻结为 0.5。此发布入口覆盖首轮预测，后续纠错实验使用的历史掩膜和传播开关属于另一个回放流程。

## 4. 结果与边界

131 张训练片，11 类组织。14 张历史测试片、98 个可提供完整示例的片－组织任务覆盖 10 类。阈值 0.5 时，紧框整片／严格远端 Dice 为 0.326／0.312，自由路径为 0.348／0.334。路径阈值降至校准窗口选出的 0.0471 时，整片 Dice 为 0.338，非目标格误报率从 3.9% 升至 15.1%。测试提示由来源标注模拟，部分间质、肌层仍有漏检。这些结果用于对照部署表现。

已在原 Linux 主机执行原始合成 TIFF → 缓存 → 路径 → mask 和 PNG 全流程。1280 × 1080 的输入得到 34 × 40 × 64 特征和 34 × 40 掩膜；缓存覆盖多个重叠窗口与补白边缘。下载、拷贝或升级后先执行 smoke.py。其他平台的驱动、libvips 格式支持和速度需在部署机验证。
