# SnapHead 使用指南

[项目首页](README.zh-CN.md) · [多张照片](#多张照片) · [接入智能体](#接入智能体) · [局部编辑](#局部编辑) · [离线安装](#离线安装) · [English](GUIDE.md)

## 安装

想让 Agent 代为安装，见[让 Agent 安装](README.zh-CN.md#让-agent-安装)。

支持 Linux x86-64。系统需要 Bash、curl、tar 和 GNU coreutils。首次安装会下载约 3.92 GiB 的模型和依赖，请预留 14 GiB 磁盘空间，项目文件另计。

下载 [Linux 安装包](https://github.com/SnapHead3D/SnapHead/releases/download/v0.3.0/snaphead-0.3.0-linux.tar.gz) 和 [SHA256SUMS](https://github.com/SnapHead3D/SnapHead/releases/download/v0.3.0/SHA256SUMS)，在下载目录执行以下命令。安装包已包含所需的三份 SnapHead 资源。

~~~sh
grep -E '  snaphead-0[.]3[.]0-linux[.]tar[.]gz$' SHA256SUMS | sha256sum -c - &&
tar -xzf snaphead-0.3.0-linux.tar.gz &&
cd snaphead-0.3.0 &&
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

输出为静态中性头模，不含头发、配饰或动画绑定。后脑和遮挡区域由模型估计。详见[模型说明](MODEL_CARD.md)。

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

约 99% 的面是四边面，皮肤和头皮不含三角面，少量三角面位于眼球、牙龈、牙齿和眼窝口腔边缘。各格式的表面形状相同。三种四边面格式把皮肤、头皮和眼窝口腔焊接为一个网格。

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

## 局部编辑

新项目从 `v001` 开始。以下示例在新版本中恢复下巴的初始预测，原版本仍处于选中状态。运行前将 `h-0123456789abcdef` 替换为 `build` 返回的 `project`。

~~~sh
project=h-0123456789abcdef
hf="$HOME/.local/bin/snaphead"
"$hf" edit "$project" --parent v001 --set chin=full --wait
"$hf" inspect "$project" --version v002
~~~

对比两版 `review` 预览图后，如需采用新版，在同一终端执行以下命令。导出位置应在项目目录外，文件名不能与现有文件重复。

~~~sh
"$hf" select "$project" --expected v001 --version v002 &&
"$hf" export "$project" --out "$PWD/head.glb"
~~~

恢复原版时，已导出的 `head.glb` 不受影响。

~~~sh
"$hf" select "$project" --expected v002 --version v001
~~~

已有项目可用 `"$hf" history "$project"` 查看版本。`--expected` 必须与当前选中的版本一致。

### 区域与模式

每个 `--set 区域=模式` 改动一处，相邻区域之间有平滑过渡。区域名为 `forehead` 额头、`orbit` 眼周、`nose` 鼻部、`cheek` 面颊、`malar` 颧骨、`mouth` 口周、`chin` 下巴、`jaw` 下颌。

| 模式 | 形变 |
| --- | --- |
| `direction` | 默认模式，同时调整方向和幅度 |
| `stable` | 使用从配对视图学习的形状估计 |
| `full` | 恢复该区域的初始预测 |
| `zero` | 向基础模板收敛 |
| `prior` | 按该区域估计的幅度缩放初始形变 |
| `positive`、`signed` | 沿初始方向调整幅度，后者允许反向 |
| `turn` | 保留分区幅度，调整形变方向 |

## 离线安装

在联网的 Linux 机器上，从主包解压目录运行 `./install.sh --prefetch --cache "$PWD/cache"`。将含 `cache` 的整个目录复制到离线机器，在该目录执行 `./install.sh --offline --cache "$PWD/cache"`。

若从源码安装，使用 `--repository OWNER/REPO` 指定发布仓库，或用 `--assets` 指向存放 `snaphead-native.tar.gz`、`snaphead-regressors.tar.gz` 和 `snaphead-templates.tar.gz` 的目录。

## 常见问题

- 下载中断后重新执行原安装命令。安装器会复用已校验的文件。
- 建模中断后用 `~/.local/bin/snaphead status PROJECT` 查看状态，执行 `~/.local/bin/snaphead resume PROJECT --wait` 继续。将 `PROJECT` 替换为项目编号。
- 终端找不到命令时，使用 `~/.local/bin/snaphead`，或将 `~/.local/bin` 加入 `PATH`。
- 运行 `~/.local/bin/snaphead doctor --full` 检查安装完整性。

## 卸载与版本回退

先在客户端移除已注册的 MCP 服务，再执行 `~/.local/bin/snaphead uninstall`，附上安装 Skill 时使用的客户端选项。Codex、DeepSeek Harness 和 OpenCode 共享同一个 Skill 链接。卸载会移除命令行与指定的 Skill 链接，保留项目、已安装版本和缓存。

如需切换回已安装的上一个版本，运行 `./install.sh --rollback` 并附上相同的客户端选项。

[软件许可](LICENSE) · [第三方材料与署名](THIRD_PARTY.md)
