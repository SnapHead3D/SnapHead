# SnapHead 使用指南

[项目首页](README.zh-CN.md) · [多张照片](#多张照片) · [接入智能体](#接入智能体) · [修改脸型](#修改脸型) · [离线安装](#离线安装) · [English](GUIDE.md)

## 安装

想让 Agent 代为安装，见[让 Agent 安装](README.zh-CN.md#让-agent-安装)。

支持 Linux x86-64。系统需要 Bash、curl、tar 和 GNU coreutils。首次安装会下载约 4.06 GiB 的模型和依赖，请预留 14 GiB 磁盘空间，项目文件另计。

下载 [Linux 安装包](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.0/snaphead-0.6.0-linux.tar.gz) 和 [SHA256SUMS](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.0/SHA256SUMS)，在下载目录执行以下命令。安装包已包含所需的四份 SnapHead 资源。

~~~sh
grep -E '  snaphead-0[.]6[.]0-linux[.]tar[.]gz$' SHA256SUMS | sha256sum -c - &&
tar -xzf snaphead-0.6.0-linux.tar.gz &&
cd snaphead-0.6.0 &&
./install.sh
~~~

默认只安装命令行工具。要同时安装 Skill，在最后一行添加 `--codex`、`--claude`、`--dsh` 或 `--opencode`。

## 重建头模

在照片所在目录运行以下命令，将 `portrait.jpg` 替换为实际文件名。

~~~sh
~/.local/bin/snaphead build portrait.jpg --wait
~~~

| 返回字段 | 内容 |
| --- | --- |
| `model` | GLB 文件路径 |
| `review` | 原图裁切、正面和侧转视图组成的预览图路径 |
| `project` | 用于继续编辑、导出和恢复版本的项目编号 |

输入支持 JPEG、PNG、WebP 和 MPO 首帧，最大 6500 万像素、100 MiB。建议使用双眼和下巴清晰可见、表情放松的近正面单人照。背景中明显较小的人脸会自动忽略。两个人大小接近时程序会停止，请加 `--box LEFT TOP RIGHT BOTTOM` 选定一人，按照片转正后的像素坐标框选，左上角为原点，保留额头和下巴。

横躺或上下颠倒的照片通常会自动转正，请在预览中确认。

静态中性头模含独立的眉毛、睫毛和识别到的胡须。当前不含发型、配饰和动画绑定。后脑和遮挡区域由模型估计。详见[模型说明](MODEL_CARD.md)。

### 多张照片

其他角度的照片能让下颌、脖子和侧脸轮廓更准确，侧面皮肤也会用上照片里的真实细节。把它们写在近正面照片之后，总共最多五张。左右各一张侧面照就很合适。三张照片在四个 CPU 核心上约需六分钟。

~~~sh
~/.local/bin/snaphead build front.jpg left.jpg right.jpg --wait
~~~

- 使用同一个人同一时期的清晰照片，表情相近且放松。
- 拍到整个头部。侧面照要露出耳朵、下颌和脖子，不要被头发挡住。
- 第一张照片决定正脸、眼睛和嘴唇，请选最正的一张。`--box` 只对第一张照片生效。

返回结果多出两项。

| 返回字段 | 内容 |
| --- | --- |
| `photo_review` | 对照图路径，每张照片旁边是同一方向的头模 |
| `photos` | 采用了哪些照片。和第一张对不上的会被排除，并注明原因 |

SnapHead 不检查照片里是谁，请自行确认都是同一个人。

### 贴图选项

在 `build` 时指定以下选项，后续编辑沿用这些设置。

| 参数 | 作用 |
| --- | --- |
| `--smile-fade 0.5` | 保留更多面颊褶皱 |
| `--brow-prior 0` | 双眉均不可见时关闭眉形估计 |
| `--keep-eyes` | 保留初始眼周贴图 |

## 导出格式

`export` 默认导出 GLB。GLB 只能保存三角面，需要四边面时请选择其他格式。将 `PROJECT` 替换为项目编号。

~~~sh
~/.local/bin/snaphead export PROJECT --format usdz
~~~

| 格式 | 面 | 贴图 | 单位 |
| --- | --- | --- | --- |
| `glb` | 三角面 | 基础色、法线、粗糙度、环境遮蔽，全部在一个文件内 | 米 |
| `usdz` | 四边面 | 基础色、法线、粗糙度、环境遮蔽，全部在一个文件内 | 米 |
| `fbx` | 四边面 | 已关联基础色和法线图，粗糙度图保存在同一目录 | 厘米 |
| `obj` | 四边面 | 已关联基础色图，法线和粗糙度图保存在同一目录 | 米 |

四边面格式保留皮肤和头皮的四边面，眼球、牙龈、牙齿和眼窝口腔边缘含少量三角面。四种格式的毛丝均为独立三角网格。查看 OBJ 毛色需要软件支持 RGB 顶点色。

在 Blender 中推荐使用 `usdz`，可同时得到四边面和完整材质。FBX 和 OBJ 的各个文件需放在同一目录。手动连接法线图或粗糙度图时，将色彩空间设为 Non-Color 或 Raw。法线图采用 OpenGL 约定，用于 Unreal Engine 时需翻转绿色通道。

用 `--out` 指定新文件名，可以选择保存位置，格式由扩展名决定。

~~~sh
~/.local/bin/snaphead export PROJECT --out "$PWD/head.fbx"
~~~

## 接入智能体

已有命令行工具时，执行对应命令添加 Skill，然后新开会话。

| 工具 | 安装命令 |
| --- | --- |
| Codex | `~/.local/bin/snaphead install --codex` |
| Claude Code | `~/.local/bin/snaphead install --claude` |
| DeepSeek Harness | `~/.local/bin/snaphead install --dsh` |
| OpenCode | `~/.local/bin/snaphead install --opencode` |

> 用 SnapHead 根据当前目录的 `portrait.jpg` 重建头模，导出四边面 FBX 并返回文件路径。

如需本地 MCP 服务，执行 `~/.local/bin/snaphead connect codex` 获取注册命令，核对后运行。其他客户端将 `codex` 替换为 `claude` 或 `opencode`。MCP 使用标准输入输出。

### DeepSeek Harness

DeepSeek Harness 默认只允许命令写入工作区，而 SnapHead 的项目保存在自己的目录。在 `dsh web` 中生成或编辑头模时，点“允许一次”即可。

想省去确认，可以注册 MCP 服务：执行 `~/.local/bin/snaphead connect dsh`，把输出的 `entry` 加到所列文件，再重启 `dsh`。

无界面运行时无法确认，需要在命令中放行项目目录：

~~~sh
dsh headless --add-dir ~/.local/share/snaphead "用 SnapHead 把 portrait.jpg 做成三维头模，在当前目录导出 head.fbx。"
~~~

如需 Agent 自己查看预览图，请选择支持图片输入的模型，例如 DeepSeek-V4.1-Flash。

### 项目目录

默认项目目录为 `~/.local/share/snaphead/projects`，其中包含原始照片、面部测量值、网格和预览。重建在本机完成。外部智能体可能按其自身配置将预览发送给模型服务商。

## 修改脸型

31 个滑杆可以按毫米调整头型、面部和颈部。修改时，相邻部位可能随之移动。每次修改都会生成新版本，原版本仍处于选中状态。

新项目从 `v001` 开始。以下示例把下颌收窄 8 毫米、下巴加长 3 毫米，保存为 `v002`。运行前将 `h-0123456789abcdef` 替换为 `build` 返回的 `project`。

~~~sh
project=h-0123456789abcdef
hf="$HOME/.local/bin/snaphead"
"$hf" edit "$project" --parent v001 --set jaw-width=-8 --set chin-length=3 --wait
~~~

| 字段 | 内容 |
| --- | --- |
| `compare` | 整头对比图的路径，包含照片、两版在照片上的轮廓，以及两版的正面和左右侧前方 |
| `close` | 眼、鼻和嘴的局部对比图 |
| `lower` | 下半脸和耳朵的对比图。细线间距对应模型上的 5 毫米，粗线间距为 10 毫米 |
| `moved_mm` | 每个滑杆实际移动的毫米数 |
| `also_moved_mm` | 随之移动 0.25 毫米以上的相邻部位 |
| `reduced` | 说明哪些改动因表面约束而缩小。实际改变量见 `moved_mm` |
| `check_skin` | 改动较大、可能留下折痕时出现，说明该看哪个部位 |

想让某个相邻部位保持不动，用 `--keep` 加上它的名字，例如 `--keep chin-width`。

如需采用新版，在同一终端执行以下命令。导出位置应在项目目录外，文件名不能与现有文件重复。

~~~sh
"$hf" select "$project" --expected v001 --version v002 &&
"$hf" export "$project" --out "$PWD/head.glb"
~~~

恢复原版时，已导出的 `head.glb` 不受影响。

~~~sh
"$hf" select "$project" --expected v002 --version v001
~~~

已有项目可用 `"$hf" history "$project"` 查看版本。`--expected` 必须与当前选中的版本一致。

### 滑杆

数值在 `--parent` 所指版本的基础上累加。想继续加大改动，从 `v002` 开始；想换一组数值重试，从 `v001` 开始。

| 滑杆 | 作用 | 范围（毫米） | 明显可见（毫米） |
| --- | --- | --- | --- |
| `head-height` | 头顶抬高（+）或降低（−） | ±14 | 8 |
| `head-width` \* | 耳朵上方的头部加宽（+）或收窄（−） | ±14 | 8 |
| `head-depth` | 后脑更饱满（+）或更平（−） | ±14 | 9 |
| `forehead-forward` | 额头更饱满（+）或更平（−） | ±5 | 4 |
| `brow-forward` | 眉骨更突出（+）或更平（−） | ±3 | 2 |
| `temple-width` \* | 太阳穴处的宽度 | ±8 | 6 |
| `eye-size` | 整只眼睛更大（+）或更小（−） | ±3 | 2 |
| `eye-open` | 眼睛睁得更大（+）或更小（−） | ±2 | 1.5 |
| `eye-distance` | 两眼距离更远（+）或更近（−） | ±5 | 3.5 |
| `eye-height` | 眼睛位置更高（+）或更低（−） | ±3 | 2.5 |
| `ear-size` \* | 耳朵更大（+）或更小（−） | ±8 | 6 |
| `ear-flare` \* | 耳朵更外张（+）或更贴头（−） | ±7 | 5 |
| `ear-height` \* | 耳朵位置更高（+）或更低（−） | ±6 | 5 |
| `nose-width` \* | 鼻翼宽度 | ±8 | 3 |
| `nose-forward` | 鼻尖更向前（+）或更靠后（−） | ±5 | 3 |
| `nose-tip-up` | 鼻尖上翘（+）或下垂（−） | ±4 | 3 |
| `nose-tip-width` | 鼻头更圆钝（+）或更窄（−） | ±3 | 2.5 |
| `nose-length` | 鼻子更长（+）或更短（−） | ±5 | 3 |
| `nose-bridge` | 鼻梁更高（+）或更平（−） | ±4 | 2.5 |
| `cheekbone-width` \* | 颧骨处的宽度 | ±10 | 6 |
| `cheek-width` \* | 颧骨与下颌角之间的脸宽 | ±12 | 8 |
| `cheek-fullness` \* | 鼻子两侧的脸颊更饱满（+）或更凹（−） | ±4 | 3 |
| `mouth-width` | 嘴的宽度 | ±8 | 6 |
| `upper-lip` | 上唇更厚（+）或更薄（−） | ±2 | 1.5 |
| `lower-lip` | 下唇更厚（+）或更薄（−） | ±2 | 1.5 |
| `jaw-width` \* | 下颌角处的宽度 | ±12 | 8 |
| `chin-width` | 下巴宽度 | ±12 | 9 |
| `chin-length` | 下巴更长（+）或更短（−） | ±8 | 4 |
| `chin-forward` | 下巴更向前（+）或更靠后（−） | ±7 | 4 |
| `double-chin` | 颏下皮肤更松垂（+）或更紧（−） | ±8 | 6 |
| `neck-width` | 脖子宽度 | ±14 | 10 |

宽度按左右合计，`jaw-width=-8` 表示每侧各收 4 毫米。

\* 这些滑杆可以只改一侧，在名称后加 `-left` 或 `-right`，例如 `jaw-width-left=-4` 让这一侧收 4 毫米。左右以照片中人物自身为准。

## 离线安装

在联网的 Linux 机器上，从主包解压目录运行 `./install.sh --prefetch --cache "$PWD/cache"`。将含 `cache` 的整个目录复制到离线机器，在该目录执行 `./install.sh --offline --cache "$PWD/cache"`。

若从源码安装，使用 `--repository OWNER/REPO` 指定发布仓库，或用 `--assets` 指向存放 `snaphead-cranium.tar.gz`、`snaphead-native.tar.gz`、`snaphead-regressors.tar.gz` 和 `snaphead-templates.tar.gz` 的目录。

## 常见问题

- 下载中断后重新执行原安装命令。安装器会复用已校验的文件。
- 建模中断后用 `~/.local/bin/snaphead status PROJECT` 查看状态，执行 `~/.local/bin/snaphead resume PROJECT --wait` 继续。将 `PROJECT` 替换为项目编号。
- 终端找不到命令时，使用 `~/.local/bin/snaphead`，或将 `~/.local/bin` 加入 `PATH`。
- 运行 `~/.local/bin/snaphead doctor --full` 检查安装完整性。

## 面部毛发

默认按主照片拟合眉毛、睫毛和胡须。用 `inspect` 查看实际分区，左右按人物自身。胡型判断有误时可从原照重新 `build` 并传 `--beard none`、`--beard short` 或 `--beard full`。每项单独修改，倍率相对初稿。

```sh
snaphead edit PROJECT --parent v001 --groom brow.left.density=0.8 --groom lash.right.length=1.1 --wait
```

在 v0.6 创建的工程中，以下命令可在原本没有唇须的位置补根，并让两端上翘。将 PROJECT 换成工程 ID。

```sh
snaphead edit PROJECT --parent v001 --region lip.coverage=0.75 --region lip.mm=9 --guides '{"sweep":14,"lift":8}' --wait
```

- `lip`、`chin`、`cheek` 和 `neck` 分别控制唇须、颏须、颊颌须和颈须。`coverage` 是落有毛根的 3 毫米网格占比，设为零清空该区，正值重新布根。它不代表照片中皮肤被遮住的比例。`mm` 指导向造型前毛丝弧长的中位数。仅调已有毛丝长度时省略覆盖率。
- `--guides` 整组替换导向，传 `'{}'` 移除导向。用 `{"soul":{"count":320,"width":18,"mm":7}}` 在下唇下添加一小簇，不和 `chin` 同用。`bridge` 指嘴角新增毛根数。`pigment` 是用于目标区及新增毛根的三项 RGB 值。用 `snaphead capabilities` 查看范围。
- 用 `inspect` 和正侧预览复核。旧工程可以继续编辑已有毛丝。区域补根需要用新版从原照重新建模。

## 卸载与版本回退

先在客户端移除已注册的 MCP 服务，再执行 `~/.local/bin/snaphead uninstall`，附上安装 Skill 时使用的客户端选项。Codex、DeepSeek Harness 和 OpenCode 共享同一个 Skill 链接。卸载会移除命令行与指定的 Skill 链接，保留项目、已安装版本和缓存。

如需切换回已安装的上一个版本，运行 `./install.sh --rollback` 并附上相同的客户端选项。

[软件许可](LICENSE) · [第三方材料与署名](THIRD_PARTY.md)
