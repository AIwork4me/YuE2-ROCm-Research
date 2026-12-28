# 在 Windows + AMD 395 平台上完成 Q3O 的搭建和评测（从零到 384 首的复现指南）

> 这篇文章写给第一次在 **AMD Ryzen AI MAX+ 395（Radeon 8060S，128 GB 统一内存）** 上跑 Q3O 评测的同学。
> 目标只有一个：**照着做，一次跑通**，把我们踩过的十几个坑提前绕开。
> 文中所有数字都来自 2026-12-28 在这台机器上的真实测量；对应的脚本、证据和逐文件 SHA256 见
> `research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/`（下文简称“证据目录”）。

---

## 0. 先搞清楚三件事

**Q3O 是什么。** 它是 WildSongBench 里的一个音乐质量指标：用 `Qwen/Qwen3-Omni-30B-A3B-Instruct`（一个 30B 总参数、每 token 激活 3B 的多模态 MoE 模型）当评委，听完一首歌的**完整音频**，再结合这首歌的描述，给 7 个维度打 0–5 分（人声音色、人声性别、曲风、情绪、配器、节奏、调性），最后按冻结的权重加权。模型用 BF16 原始权重，光权重就要 62 GB，所以它平时只跑在 48 GB 以上的独立显卡上。

**395 平台为什么能跑。** 395 是 APU：CPU 和 GPU 共用同一块 128 GB 内存（UMA，统一内存架构）。只要系统内存够，62 GB 的模型可以完整放进 GPU 可见的内存里。它的 GPU 叫 Radeon 8060S，架构代号 `gfx1151`，20 个计算单元。这也是麻烦的来源——它太新了，很多软件栈对它的支持是最近才有的，而且和 Linux/独显上的经验不完全一样。

**为什么值得读这篇文章。** 我们在这个平台上从零开始，总共花了一天时间才跑通，其中大约三分之二的时间在排坑：PyTorch 在某种系统状态下会“算错”、显存预算要换一种方式测量、WSL2 和 Windows 之间的进程启动会卡死、注意力算子的融合实现在这个架构上是坏的……这些坑每一个都吃掉了 1–3 小时。下面按你实际会遇到的顺序讲。

---

## 1. 最终方案全景（先看图，再看细节）

```
┌────────────────────────── WSL2（Ubuntu 22.04，只用 CPU）──────────────────────────┐
│  冻结的 WildSongBench 评测器（一个字节都不改）                                     │
│    解码 MP3 → 提取音频特征 → 填 Prompt → 调用评委 → 解析 JSON → 传统调性 MIREX 覆盖  │
│                        │                                                        │
│                在 `llm.generate` 这一行换成我们自己的引擎                           │
│                        │                                                        │
└────────────────────────┼────────────────────────────────────────────────────────┘
                         │  TCP 127.0.0.1:47100（由 Windows 一侧主动连进 WSL2）
                         ▼
┌──────────────────────── Windows 原生（ROCm 7.14.1 / PyTorch 2.12.0）───────────────┐
│  Qwen3-Omni-30B BF16 推理工作进程（42 层常驻 GPU，6 层从磁盘映射流式读取）           │
│  + 内存看门狗（独立进程）+ 平台 canary（每次推理前后各跑一遍）                      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

三条原则，后面所有细节都是从它们推出来的：

1. **GPU 计算只在 Windows 原生 ROCm 上做。** WSL2 里的 PyTorch 在这台机器上不稳定（第 5 节），而且 WSL2 能用的显存只有 54 GB 左右（第 6 节）。
2. **评测器留在 WSL2。** 冻结的评测器是 Linux 专用的（`fcntl`、`.venvs/*/bin/python`、madmom 的 Python 3.10 环境），改它就会改变回执的身份哈希。所以只换“引擎”，不碰“评分逻辑”。
3. **任何数值结论都要有 CPU 参考、要多进程重复。** 在这个 GPU 上“跑通了”不等于“算对了”，每首歌的回执都绑定一次平台自检（canary）的结果。

---

## 2. 准备硬件、系统和磁盘

| 项目 | 要求 / 我们用的 |
|---|---|
| 机器 | Ryzen AI MAX+ 395 w/ Radeon 8060S（gfx1151），128 GB UMA |
| 系统 | Windows 11（我们是 26H2，build 26300.10251） |
| AMD 驱动 | 32.0.22032.6002（2025-12-15）；**不需要**改驱动、改 BIOS、重装系统 |
| WSL2 | 2.7.10，Ubuntu 22.04.5 |
| NVMe 空闲空间 | **≥ 130 GB**：模型 66 GB + Python 环境约 6 GB + 评测器/venv 约 8 GB + 384 首 MP3 和回执约 3 GB + 页面文件余量 |

**不需要**的东西：Linux 双系统、`HSA_OVERRIDE_GFX_VERSION`（gfx1151 的 wheel 自带正确架构的 kernel，设了反而报错）、任何“伪装”成别的 GPU 的操作。

第一步先确认 Windows 看到的是正确的 GPU：在 PowerShell 里

```powershell
Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like '*8060S*' } | Select-Object Name, DriverVersion, DriverDate
```

---

## 3. 安装 Windows 原生的 ROCm PyTorch（隔离环境）

### 3.1 选对版本

任务给了四个候选，按优先级试第一个就够了：

| 优先级 | PyTorch + ROCm | 本机情况 |
|---|---|---|
| A | 2.12.0 + 7.14.1（HIP 7.14.60850） | **可用**，本文用的就是它 |
| B | 2.14.0 + 10.1.0 | 没有原生 Windows 版 |
| C | 2.15.0 + 10.2.0 | 没有原生 Windows 版 |
| D | 2.9.1 + 7.2.1 | 没有 gfx1151 的 Windows wheel |

这一套 wheel 来自 AMD 的 TheRock 发行版：`torch==2.12.0+rocm7.14.1`、`rocm-sdk-core/libraries/device-gfx1151==7.14.1`，再加一个按检测到的 GPU 自动选设备包的变体插件（`amd-torch-device-gfx1151`）。带 `+rocm7.14.1` 本地版本号的 torch 不可能来自 PyPI（PyPI 不接受本地版本号；PyPI 上同名的 `rocm` 包是另一个东西），要用 AMD 的 TheRock wheel 索引安装；索引地址以 AMD 官方 TheRock 文档当前给出的为准。本文安装的完整版本列表在证据目录的 `WINDOWS_REQUIREMENTS.lock`，可以逐行对照。

### 3.2 建一个隔离的环境

不要动机器上已有的 Python 环境。用 conda 或 uv 新建一个：

```powershell
conda create -n q3o_win_r3 python=3.13 -y
conda activate q3o_win_r3
# 然后按 AMD TheRock 文档给的索引安装 torch 2.12.0+rocm7.14.1 与 rocm-sdk-*-7.14.1
```

再装评测器需要固定版本的几个包（版本必须和冻结评测器一致，否则模型代码会有细微差别）：

```powershell
pip install "transformers==4.57.6" "accelerate==1.12.0" "safetensors==0.7.0" "tokenizers==0.22.2" `
            "numpy==2.2.6" "huggingface-hub==0.36.2" "psutil==7.2.2" "pyyaml==6.0.3" `
            "qwen-omni-utils==0.0.9" "librosa==0.11.0" "soundfile==0.13.1" "scipy==1.17.1"
```

### 3.3 两个小坑

**Python 是 3.13，不是 3.12。** gfx1151 的 Windows wheel 只发布了 cp313 版本，用 3.12 找不到。评测器（WSL2 侧）仍然用 3.12，两边互不影响。

**用户目录下的 site-packages 会“漏”进来。** 如果你的 Windows 用户目录下装过别的 Python 包（`%APPDATA%\Python\Python313\site-packages`），`import yaml` 这类导入可能被它们劫持。运行所有东西时都设 `PYTHONNOUSERSITE=1`，或者用 `python -I` 启动。

### 3.4 验证

```powershell
python -I -c "import torch; p = torch.cuda.get_device_properties(0); print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), p.gcnArchName, p.multi_processor_count)"
```

应该看到：`2.12.0+rocm7.14.1 7.14.60850 AMD Radeon(TM) 8060S Graphics gfx1151 20`。
如果 `gcnArchName` 不是 gfx1151，或者 `torch.version.hip` 是 `None`，说明装错了包（多半是 CUDA 版或者 CPU 版）。

---

## 4. 下载并校验模型

- 模型：`Qwen/Qwen3-Omni-30B-A3B-Instruct`，revision `26291f793822fb6be9555850f06dfe95f2d7e695`，15 个 safetensors 分片，共 70.5 GB。
- `huggingface.co` 在国内直连不稳，用 `hf-mirror.com`（我们约 7 MB/s）。
- **放到本地 NTFS 磁盘上**，不要直接从 `\\wsl.localhost\...` 这种网络路径读权重。如果你已经在 WSL2 里下好了，用 `robocopy` 拷过来，实测 281 MB/s，66 GB 用了 4 分钟。
- 校验：对每个分片算 SHA256，和评测器 `assets.lock.json` 里的值逐个比对（证据目录的 `WINDOWS_MODEL_IDENTITY.json` 记录了我们 23/23 匹配）。推理工作进程每次启动都会重算一遍，大约 50 秒，值得。

---

## 5. 第一个大坑：平台可能会“算错”——先做正确性体检

### 5.1 症状

PyTorch 在这台机器上**可能**对一些最基本的算子给出错误结果。最典型的一行是音频编码器开头的分块数量：

```python
torch.ceil(torch.tensor([12148], device="cuda") / 100).long()   # 期望 122
# 错误时返回 1123218688 —— 它是上一个算子结果 121.48 的 float32 位模式
```

接着代码会执行 `[100] * chunk_num.sum()`，于是在 Python 里构建一个 11 亿元素的列表，主机内存以 0.4 GB/s 的速度涨到 59 GB，机器卡死。**这不是模型的问题，也不是哪个算子“天生坏”**——同样的算子在另一些进程里是对的。

### 5.2 我们查出来的规律

- 它是**系统状态相关**的：机器长时间运行、经历过重负载之后，几乎每个新进程都错（我们测到 11/11 个进程全错）；**重启之后 8/8 个新进程 × 30 轮 × 76 项检查全部正确**。
- 加 `torch.cuda.synchronize()`、`HIP_LAUNCH_BLOCKING=1`、`AMD_SERIALIZE_KERNEL=3`、`HSA_ENABLE_SDMA=0` 都**没有用**，不要在这上面浪费时间。
- WSL2 里出过完全一样的错，所以它不是 WSL2 的问题，而是更底层（驱动/运行时在某段时间内的状态）。

### 5.3 怎么做

**第一步，跑体检脚本**（在证据目录的 `scripts/` 下，用上面建好的环境）：

```powershell
python scripts\q3o_platform_matrix.py --out-dir <输出目录> --model-config <模型目录>\config.json `
    --env "win-2.12.0-rocm7.14.1=<你的 python.exe>" --procs 8 --reps 30
```

它会在 8 个独立进程里各跑 30 轮，每一项都和 CPU 参考对照（整数/索引/布尔必须逐位相等，浮点在事先冻结的容差内），输出 `WINDOWS_PLATFORM_MATRIX.csv` 和 `WINDOWS_PLATFORM_BASELINE.json`。**规则是：8 个进程全部通过才算通过，不能挑“碰巧对”的进程。** 如果 `conv_bf16_miopen` 之外的任何一项出现在 `unreliable` 里，先**重启机器**再测一次；我们重启后就干净了。

**第二步，永远绑定 canary。** 体检通过只代表“此刻”是对的。正式运行时，工作进程在**每次推理前后**各跑一遍 15 项小检查（3 ms 级别，覆盖出过错的那一族算子），结果写进这首歌的回执；校验器拒绝任何 canary 没通过的回执。这是 `q3o_win_worker.py` 里的 `platform_canary()`，你不需要自己写，但要知道它在那里。

### 5.4 一个会拖死系统的环境变量

**不要设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`。** 我们测试时它让进程以 `0xC0000409` 崩溃，紧接着机器意外重启（事件日志 Kernel-Power 41）。它对上面的错误也没有任何帮助。

---

## 6. 第二个大坑：显存预算要换一种方式测

### 6.1 不要信 `torch.cuda.mem_get_info()`

在 WSL2 下，HIP 报告总显存 102.9 GiB，但真正能稳定用的只有 54 GiB，到 56 GiB 上下文就崩了。在 Windows 原生下，`mem_get_info` 的“剩余”会在分配成功的同时显示 0。两个数都不能当预算用。

**要看的是 WDDM 的计数器** `\GPU Adapter Memory(*)\Dedicated Usage`、`Shared Usage`、`Total Committed`（任务管理器“性能 → GPU”里的“专用 GPU 内存”和“共享 GPU 内存”）。证据目录的 `scripts/q3o_win_worker.py` 里有一个 `GpuCounters` 类，通过 PDH 直接读这三个值，不需要调用任何 HIP 函数。

### 6.2 先跑预算探测

```powershell
python scripts\q3o_win_budget_probe.py --out-dir <输出目录> --step-gib 2 --max-gib 80
```

它每分配 2 GiB 就记录一次 WDDM committed、系统可用内存、一次 bf16 GEMM 的速度和 canary 结果。我们在 Windows 原生下的结果：**分配到 80 GiB（WDDM committed 85.5 GiB）都没有崩**，canary 全程通过，GEMM 30–34 TFLOPS。这和 WSL2 的 54 GiB 崖完全是两个世界——这也是必须用原生 Windows 的第二个理由。

### 6.3 但“能分配”不等于“该用满”

62 GB 的模型加上长歌曲 prefill 时的注意力矩阵，峰值比你想的高。实测（最长 360 秒的歌曲）：

| 放置 | 加载后 committed | 最长歌曲峰值 | 系统最低可用内存 | 结论 |
|---|---|---|---|---|
| 48/48 层常驻 | 61 GiB | **87 GiB** | 13 GiB | 太危险，看门狗两次把进程杀掉 |
| **42 层常驻 / 6 层流式** | 56 GiB | **71 GiB** | 26 GiB | 我们正式运行用的 |
| 36 / 12 | 48 GiB | 未实测（估计 < 65 GiB） | — | 更保守，但流式层多、更慢 |

“流式”指这一层的专家权重不常驻，每次用到时从 mmap 的 safetensors 里拷进 GPU 的一块暂存区（下面第 8 节会说怎么让它不拖慢速度）。

### 6.4 一定要有看门狗

`scripts/q3o_mem_watchdog_win.py` 是一个独立的进程，每秒读一次工作进程的私有内存、系统可用内存和 WDDM committed，越线就**只杀这个工作进程**（按 PID），不会动别的程序。阈值建议：committed 上限 86 GiB，系统可用下限 8 GiB。正式运行时它由下面的 babysitter 一起启动。

---

## 7. 运行时架构：评测器留在 WSL2，模型跑在 Windows

### 7.1 WSL2 侧要准备什么

这一侧就是原来 Linux 评测器的那套东西，按证据目录里的 `rebuild_evaluator_rocm.sh`、`setup_evaluator_env_v16q.sh` 做，关键是：

- 冻结评测器根目录（`wsb_eval.py` 哈希必须是 `efb89042…`，`eval_worker.py` 是 `8482d261…`），`.venvs/metrics` 和 `.venvs/key` 两个 venv；
- `state/` 下有 384 首 MP3（从 FLAC 用冻结的 ffmpeg 重新编码）、`audio_manifest.jsonl`、`evaluation_inputs_B.jsonl`；
- **控制端不碰 GPU**：设 `HIP_VISIBLE_DEVICES=""`。冻结的 `eval_worker.py` 会调 `torch.cuda.get_device_name()` 和 `torch.cuda.synchronize()`，运行器 `q3o_rocm_runner_win.py` 把这两个函数替换成“返回 Windows 工作进程报告的真实 GPU 名”和“空操作”，并在日志里记下来。这是冻结路径上唯一的兼容补丁。

还有一个隐蔽的理由让解码留在 WSL2 侧：**Windows 和 Linux 的 libsndfile 对同一个 MP3 解码出的浮点数不完全一样**（样本数相同，最大差 1.8e-7）。模型输入的 PCM 必须和历史参考平台逐位一致，所以 PCM 永远由控制端解码，两侧各算一次 SHA256 互相比对。

### 7.2 桥接的方向：Windows 主动连进 WSL2

WSL2 → Windows 方向的 TCP 连接会被 Hyper-V 防火墙拦掉（不要去改它）；**Windows → `127.0.0.1:端口` 会被转发进 WSL2**。所以控制端在 WSL2 里监听 127.0.0.1:47100，Windows 工作进程加载完模型后主动连过来。两端用一个共享目录里的随机 token 文件互相认证（这个 token 不要写进任何日志或证据，我们的证据打包脚本会自动把它抹掉）。

每次请求，控制端发：Prompt 文本 + 完整音频的 float32 PCM；工作进程回：生成的文本、token id、结束原因、输入 token id、各种 SHA256、引擎指标和前后两次 canary 结果。控制端拿到后**用自己这一侧的 tokenizer 把 token id 重新解码一遍**，必须和文本一致才算数。

### 7.3 第三个大坑：从 WSL2 里启动 Windows 进程会卡死

直觉是在 WSL2 的 supervisor 里用 `powershell.exe Start-Process ... -PassThru` 启动 Windows 工作进程。**不行**：被启动的 Windows 进程会一直持有 WSL 的 interop 控制台，你的 PowerShell 调用要等它退出才返回——我们观察到 120 秒、180 秒超时，返回的 PID 是 `None`，看门狗也就没起来。

正确做法是让 **Windows 一侧**有一个常驻的“babysitter”脚本（`scripts/q3o_win_babysitter.ps1`，在 Windows PowerShell 里单独开一个窗口跑）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\q3o_win_babysitter.ps1 `
    -Python <你的 python.exe> -BridgeDir <共享目录> -LogDir <日志目录>
```

WSL2 里的 supervisor（`scripts/q3o_supervisor_win.py`）往共享目录写一个 `LAUNCH_request.json`，babysitter 看到后启动工作进程和看门狗，再把两个 PID 写回 `LAUNCH_result.json`。supervisor 按文件轮询即可，两边生命周期彻底分开。

### 7.4 启动顺序

1. 先在 Windows 上启动 babysitter（它会一直等）。
2. 再在 WSL2 里启动 supervisor（它启动冻结评测器、建桥接监听、发启动请求）。WSL2 的会话要保持存活——用 `wsl.exe -- bash 启动脚本` 放在一个长期运行的终端/后台任务里。
3. 完成的回执由冻结评测器写在 `state/scores/B/receipts/<id>/q3o.json`，有缓存，中途重启只损失正在跑的那一首。

---

## 8. 引擎内部：几个“数值一个比特都不变”的平台适配

这些都已经写在 `scripts/q3o_win_worker.py` 里，你不需要改，但应该知道每一项为什么做、怎么验证的。**每一项在进程启动时都有逐位一致的自检，自检不过就直接退出，不会带着错误往下跑。**

| 项目 | 问题 | 做法 | 怎么验证 |
|---|---|---|---|
| 注意力（SDPA） | flash / efficient 两种融合 kernel 在 gfx1151 + torch 2.12 上要么报 `hipErrorInvalidValue`，要么给出垃圾（相对误差 5–30） | 全进程强制 MATH 后端（正确的，误差 1.6e-3） | 体检脚本在独立进程里探测四种后端 |
| 卷积 | MIOpen 的 bf16 卷积数值不对 | 关掉 MIOpen（`torch.backends.cudnn.enabled=False`），用 aten 原生实现 | 体检 `conv_bf16_aten_native`，误差 1.7e-3 |
| 音频编码器分块 | 第 5 节那个 11 亿元素的列表 | 在官方 forward **之前**用 CPU 整数参考核对 `feature_lens`、chunk 数、chunk 长度、after-CNN 长度，不对就中止；forward 之后再核对输出行数 | 每次都记日志；12148 帧 → 122 个 chunk → 1579 行 |
| MoE 前向 | 冻结实现每个专家要和 GPU 同步一次，CPU 和 GPU 串行 | 解码步用一次稳定排序得到命中专家（每层只同步一次），prefill 保持冻结的行顺序；专家直接用 `F.linear` 调它自己的权重（和 `nn.Linear.forward` 是同一个 kernel）；去掉 accelerate 的 dispatch hook，输入直接放到 GPU | 对比冻结闭包：解码和 prefill 两种形状下隐藏状态与路由 logits 逐位相等 |
| 流式专家 | 6 个流式层每个专家要拷 9.4 MB，同步拷贝让解码慢一倍 | 双缓冲：算第 e 个专家时，用另一条 copy stream 把第 e+1 个拷进第二块缓冲区 | 对比冻结的顺序实现，在真实的流式层上逐位相等 |

另外一个和内存有关的：R2 时期把输入放在 CPU、靠 accelerate 的 hook 搬运，是因为当时平台不可靠。现在 canary 通过、输入直接在 GPU 上，数值完全一样（B_p020_c1 在所有放置、所有变体下都是同一个分数、同样的 130 个 token）。

---

## 9. 先单独验证音频编码器（用真实歌曲）

不要一上来就跑 30B 的整个模型。先用两首真实的歌（一首短的复现历史故障，一首接近 360 秒的覆盖长音频），只跑音频塔（1.2 GB），同时用 CPU 跑 BF16 参考：

```powershell
python scripts\q3o_win_worker.py --model-dir <模型目录> --out-dir <输出目录> --placement hybrid_disk --n-resident 30 `
    --mode verify --audio-validate <B_p020_c1.f32>,<B_p112_c1.f32> --cpu-reference --verify-sha256 <MODEL_IDENTITY.json>
```

这里的 `.f32` 是控制端用冻结解码器解出来的 PCM 原始文件（原因见 7.1）。看输出的 `Q3O_AUDIO_ENCODER_VALIDATION.json`：

- B_p020_c1：12148 帧 → 122 个 chunk → `[1579, 2048]`，GPU bf16 对 CPU bf16 的相对 L2 误差 **0.0168**
- B_p112_c1：36000 帧 → `[4680, 2048]`，相对误差 **0.0168**
- 三次重复逐位相同

0.017 就是 bf16 的精度水平（和 R2 在 WSL2 上测到的 0.0169 一致）。如果看到 0.3 以上，多半是卷积走了 MIOpen；如果根本跑不完，看第 5 节。

顺便会输出 `Q3O_COMPONENT_LOADING.json`：`talker_loaded: false`、`code2wav_loaded: false`（`enable_audio_output=False` 时官方代码根本不实例化它们），vision encoder 在 CPU 上、前向调用次数 0（我们挂了一个 hook，它一旦被调用就会报错）。

---

## 10. 校准：先跑 8 首 × 3 遍，再决定信不信

正式跑 384 首之前，用 `q3o_rocm_runner_win.py single` 模式（控制端）跑校准集：覆盖出过历史故障的、短的、长的、低分的、高分的中英文各几首，每首至少 3 遍。要看三件事：

1. **本机重复性**：3 遍的分数、生成 token 数、token id 序列、Prompt 哈希、输入 token 哈希必须完全相同。我们 8 首 × 3 遍全部逐位一致。
2. **和历史参考（W7900D）比**：先核对权重、音频、目标和协议身份都相同再比分数。8 首里 5 首完全一致（3.888888888888889 和四个 5.0），3 首有差异（1.6 vs 1.0；5.0 vs 4.81；2.75 vs 2.25），但这 8 首的 **Prompt token 数全部一致**。
3. **理解差异的来源**：两块卡的 bf16 kernel 不一样（gfx1100 + vLLM 的 flash-attn vs gfx1151 + MATH-SDPA），误差在 bf16 的最后一位上，累积几百个 token 后自由文本的推理路径会分叉（比如“节奏”这一项一个评委给 3、另一个给 0）。这是预期内的，**不要宣称跨设备严格等价**；Windows 的结果作为独立运行时协议单列，不要和历史成绩混在一起。

回执校验器（`scripts/q3o_receipt_validation.py`）在正式运行时会替你把好最后一关：每条回执必须绑定这个 slot 的身份哈希、MP3/FLAC 的 SHA256、**独立解码出来的完整音频长度和 PCM SHA256**（防止用 1 秒片段自洽地骗过检查）、单一引擎变体、单一运行时指纹、通过的 canary，七个维度合法，并且**总分从 judgement 重新算一遍**。

这里有一个我们自己也踩了的坑：paper 评分对“调性”这一维会做传统 MIREX 覆盖，写入的是 `float(mirex) × 5`——所以 `key` 维度出现 `0.0` 这种浮点数是**合法的**（prompt 043 的两个候选就是这样）。校验规则要对 `key` 维度允许 [0, 5] 内的浮点并和记录的 MIREX 值核对，其他六个维度仍然要求整数；`-99`、`5.5` 和非 key 维度的浮点照样拒绝。

---

## 11. 跑全量：速度、耗时和监控

### 速度预期

- 解码稳态约 **0.3 秒/token**，不管 42/6 还是 48/0 都差不多——这是 APU 的功耗/散热限制。你如果写个几十秒的小基准，会测到 127–170 ms/token，那是因为 GPU 还凉着，**不能拿来估总时间**。
- 每首歌平均生成约 305 个 token（中位 323，最多 530 左右），加 2–3 秒的 prefill，**平均 126 秒/首，P95 171 秒**（前 111 首的实测）。
- 384 首约 **13.5 小时**。要把它当成一个过夜任务来安排。

### 监控什么

supervisor 每 15 秒刷新一次 `PROGRESS.json`：`valid_complete`（有效数）、`failed_or_invalid_receipts`、`average/p50/p95_seconds_per_song`、`estimated_remaining_hours`、`memory_peak_gib_torch`、`windows_worker_pid`、`resource_health`。工作进程的 `Q3O_MEMORY_TIMELINE.csv` 每 2 秒一行，记录 torch 分配/保留、WDDM committed、进程私有内存、系统可用内存。

每完成 32 首做一次阶段性提交（证据 + 部分结果 + 进度快照），这样中途出问题也不会丢工作。

---

## 12. 踩坑清单（按你遇到的顺序）

| # | 症状 | 原因 | 解法 | 我们花了多久 |
|---|---|---|---|---|
| 1 | 在 WSL2 里跑，`ceil(12148/100).long()` 返回 1123218688，内存疯涨 | 平台状态相关的算子错误 | 改用 Windows 原生 + 重启后体检 + 逐请求 canary | 半天（R2） |
| 2 | `torch.cuda.mem_get_info` 显示剩余 0，但分配成功；或 WSL2 里 56 GiB 就崩 | HIP 报告的数不是真实预算 | 看 WDDM committed 计数器，跑预算探测 | 1–2 小时 |
| 3 | SDPA 报 `hipErrorInvalidValue`，或输出是垃圾 | flash/efficient 融合 kernel 在 gfx1151 上坏了 | 强制 MATH 后端 | 1 小时 |
| 4 | 一设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 机器就重启 | 该选项在这台机器上会让驱动崩溃 | 永远不要设 | 1 小时（含恢复） |
| 5 | 评测器在 Windows 上 import `fcntl` 失败 | 冻结评测器是 Linux 专用 | 评测器留 WSL2，只换引擎 | 架构决策 |
| 6 | WSL2 连不上 Windows 的监听端口 | Hyper-V 防火墙拦 WSL→Windows | Windows 工作进程主动连 `127.0.0.1` 进 WSL2 | 1 小时 |
| 7 | 从 WSL2 启动 Windows 进程，PowerShell 调用 2–3 分钟超时，PID 为空 | 子进程持有 interop 控制台 | Windows 侧常驻 babysitter，按文件交换启动请求 | 1.5 小时 |
| 8 | 工作进程在 360 秒长歌上被看门狗杀掉，committed 87 GiB | 48/0 常驻的峰值超出安全线 | 改 42/6，流式层双缓冲预取补回速度 | 1.5 小时 |
| 9 | 工作进程的音频塔验证一跑就死，没有任何 traceback | 我自己写错了两处：模块级 `_get_feat_extract_output_lengths` 返回的是**一个**张量不是二元组；塔的输入是 `(n_mels, T)` 不是 `(T, n_mels)` | 对照官方 `get_audio_features` 逐行核对 | 1 小时 |
| 10 | 包了 guard 的 forward 被 `deepcopy` 到 CPU 参考，结果设备不一致 | deepcopy 把包装后的 forward 也复制了 | CPU 参考用官方类新建实例再加载权重 | 0.5 小时 |
| 11 | 用 `BatchFeature` 当 dict 判断，`isinstance(out, dict)` 为 False | transformers 的 `BatchFeature` 是 `UserDict` | 用 `.items()` 遍历 | 0.5 小时 |
| 12 | 小基准 127 ms/token，正式跑却 300 ms | APU 热节流 | 用真实端到端耗时估总时间 | — |
| 13 | 两条回执被判“非法”：`key` 维度分数是 `0.0` | paper 评分的 MIREX 覆盖写的就是浮点 | 校验规则对 `key` 维度允许浮点并核对 MIREX | 1 小时 |
| 14 | `import yaml` 在 `-I` 模式下失败 | 包装在用户 site-packages 里 | 隔离环境里重装，运行时 `PYTHONNOUSERSITE=1` | 0.5 小时 |
| 15 | 桥接 token 出现在要提交的证据文件里 | HELLO 字典带了 token 字段 | 剥掉字段 + 打包脚本自动抹除 | 0.5 小时 |
| 16 | Windows 和 WSL2 解出的 PCM 哈希不一样 | 两个平台的 libsndfile 浮点舍入不同 | 解码固定在控制端 | 0.5 小时 |

---

## 13. 命令速查

所有脚本在证据目录的 `scripts/` 下。`<py>` 指第 3 节建的 `python.exe`，`<model>` 指模型目录。

```powershell
# 1. 验证环境
<py> -I -c "import torch; p=torch.cuda.get_device_properties(0); print(torch.__version__, torch.version.hip, p.gcnArchName)"

# 2. 平台体检（重启后做；8 进程 × 30 轮全部通过才继续）
<py> scripts\q3o_platform_matrix.py --out-dir <out>\matrix --model-config <model>\config.json --env "win=<py>" --procs 8 --reps 30

# 3. 显存预算探测
<py> scripts\q3o_win_budget_probe.py --out-dir <out>\budget --step-gib 2 --max-gib 80

# 4. 环境快照
<py> scripts\r3_environment.py <out>\WINDOWS_ENVIRONMENT.json

# 5. 单独验证音频塔（真实歌曲 + CPU 参考）
<py> scripts\q3o_win_worker.py --model-dir <model> --out-dir <out>\tower --placement hybrid_disk --n-resident 30 --mode verify --audio-validate a.f32,b.f32 --cpu-reference --verify-sha256 MODEL_IDENTITY.json
```

```bash
# WSL2 侧（控制端）
# 6. 独立解码全部 384 首，得到完整音频长度表（校验器要用）
<metrics python> scripts/q3o_expected_audio_lengths.py --manifest state/scores/B/audio_manifest.jsonl --out Q3O_EXPECTED_AUDIO_LENGTHS.json

# 7. 校准：8 首 × 3 遍（先在 Windows 启动工作进程，见第 9 节的 serve 模式）
<metrics python> scripts/q3o_rocm_runner_win.py single --wsb-root <评测器根目录> --manifest <audio_manifest.jsonl> --slots B_p020_c1,... --repeat 3 --out <out>

# 8. 正式运行（先在 Windows 启动 q3o_win_babysitter.ps1，再执行）
<metrics python> scripts/q3o_supervisor_win.py --eval-root <评测器根目录> --scripts <scripts> --state <state> --out <out> --final-dir <final> --manifest <audio_manifest.jsonl> --audio-lengths Q3O_EXPECTED_AUDIO_LENGTHS.json --n-resident 42 --placement hybrid_disk --port 47100 --bridge-dir <共享目录，WSL 路径> --bridge-dir-win <共享目录，Windows 路径> --win-python <py> --win-scripts <scripts，Windows 路径> --win-model-dir <model> --win-out-dir <worker out> --win-identity MODEL_IDENTITY.json --max-committed-gib 86 --min-available-gib 8 --stall-min 25

# 9. 分析与报告
python scripts/analysis/q3o_cross_device.py ...   # 和 W7900D 同音频对比
python scripts/analysis/wsb_five_metrics.py ...  # 五项成绩 + bootstrap CI
python scripts/analysis/q3o_distribution.py ...  # 分布 / 分层 / 异常 / 缺失值
python scripts/r3_evidence.py ...               # 汇总证据（自动脱敏）
python scripts/r3_final_report.py --evidence <evidence dir>
python scripts/r3_remote_verify.py --head-sha <sha>   # 在 clean clone 里独立复算
```

---

## 14. 常见问题

**Q：能不能全部在 Windows 里做，不用 WSL2？**
冻结评测器用了 `fcntl`、Linux 路径和只在 Linux 上能装的环境（madmom 的 key worker 要 Python 3.10.18），而且它的文件哈希是回执身份的一部分。改它比加一座桥贵得多，还会让结果和历史不可比。

**Q：能不能用 Ollama / llama.cpp 跑 GGUF？**
任务明确要求 BF16 原始权重、原始 processor 和原始 chat template，量化模型会改变评测协议；而且还需要精确复现冻结的 Whisper 特征提取。本文的原生 PyTorch 路线已经能满足正确性和速度要求。

**Q：为什么不用 pinned memory 把流式层放在主机内存？**
在这块 APU 上 pinned 的主机缓冲也计入 GPU 的 committed 预算（R2 实测 33 层常驻 + 15 层 pinned 要 74.7 GiB），没有好处。mmap 的页缓存不计入，所以用 mmap。

**Q：机器一定要重启吗？**
如果体检 8 个进程全过，不用。如果有任何一个进程有 `unreliable` 项，先重启再测——我们重启后就干净了，而且目前没找到比重启更可靠的办法。

**Q：384 首中途断了怎么办？**
冻结评测器会缓存所有已完成的回执。重新启动 babysitter 和 supervisor 即可，只会重跑正在处理的那一首。supervisor 自己也有卡死检测（25 分钟没有新回执就重启一轮）。

---

## 15. 文件与证据索引

证据目录：`research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/`

- 脚本 `scripts/`：`q3o_platform_baseline.py`、`q3o_platform_matrix.py`、`q3o_win_budget_probe.py`、`r3_environment.py`、`q3o_win_worker.py`、`q3o_win_babysitter.ps1`、`q3o_mem_watchdog_win.py`、`q3o_win_bridge.py`、`q3o_rocm_runner_win.py`、`q3o_supervisor_win.py`、`q3o_expected_audio_lengths.py`、`q3o_receipt_validation.py`、`r3_evidence.py`、`r3_final_report.py`、`r3_remote_verify.py`
- 证据 `windows-native-r3/`：`WINDOWS_ENVIRONMENT.json`、`WINDOWS_REQUIREMENTS.lock`、`WINDOWS_PLATFORM_MATRIX.csv`、`WINDOWS_PLATFORM_BASELINE.json`、`WINDOWS_NUMERICAL_VALIDATION.md`、`Q3O_WINDOWS_MEMORY_BUDGET.json`、`Q3O_AUDIO_ENCODER_VALIDATION.json`、`Q3O_COMPONENT_LOADING.json`、`Q3O_MEMORY_PLACEMENT.json`、`Q3O_MEMORY_TIMELINE.csv`、`Q3O_CALIBRATION.csv`、`Q3O_REPEATABILITY.json`、`Q3O_CROSS_DEVICE_COMPARISON.csv`、`Q3O_RESULTS_B.jsonl`、`Q3O_RUNTIME_384.csv`、`Q3O_COVERAGE.json`、`WSB_FIVE_METRICS_SUMMARY.csv`、`WSB_BOOTSTRAP_CI.csv`、`WSB_LANGUAGE_BREAKDOWN.csv`、`Q3O_DISTRIBUTION.json`、`BLOG_CLAIMS.md`、`FINAL_ACCEPTANCE.json`、`FINAL_REPORT_ZH.md`、`EVIDENCE_INDEX.md`、`MANIFEST_SHA256.txt`、`REMOTE_VERIFICATION.json`
- 设计文档：`windows-native-r3/Q3O_WINDOWS_ENGINE.md`

---

写到最后，一句话总结：在这台机器上跑通 Q3O 靠的不是某一个技巧，而是三件事——**GPU 计算放在 Windows 原生**，**每个数值结论都有 CPU 参考和重复**，**内存按 WDDM 计数器而不是 torch 的报告来规划**。把这三件事做对，剩下的就是等 13 个小时。
