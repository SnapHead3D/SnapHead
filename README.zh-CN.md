<h1 align="center">
  <img src="docs/assets/logo.svg" alt="" width="56" valign="middle"> SnapHead
</h1>

<p align="center">
  <a href="https://github.com/SnapHead3D/SnapHead/releases/tag/v0.6.1"><img src="https://img.shields.io/badge/release-v0.6.1-08C?style=flat" alt="版本 v0.6.1"></a>
  <a href="https://snaphead3d.github.io/zh/"><img src="https://img.shields.io/badge/%E9%A1%B9%E7%9B%AE%E9%A1%B5-%E5%9C%A8%E7%BA%BF%E7%9C%8B_3D-7C3AED?style=flat" alt="项目页：在线看 3D 效果"></a>
  <img src="https://img.shields.io/badge/Linux-4493F8?style=flat&amp;logo=linux&amp;logoColor=white" alt="平台：Linux">
  <img src="https://img.shields.io/badge/no_GPU_needed-2EA043?style=flat" alt="无需 GPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-08C?style=flat" alt="许可：Apache-2.0"></a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <strong>中文</strong></sub></p>

<h2 align="center">从人像照片到写实三维头模</h2>

<p align="center">
  在你常用的 AI 编程助手中，用人像照片生成带有真实纹理、可继续编辑的三维头模。
</p>

<h3 align="center"><a href="#让-agent-安装"><ins>让 Agent 安装</ins></a> &nbsp;·&nbsp; <a href="https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz"><ins>下载 Linux 版</ins></a></h3>

<p align="center">
  <a href="https://snaphead3d.github.io/zh/?sample=onyx"><img src="examples/onyx.webp" width="49%" alt="光头、黑色短络腮胡男子的肖像，右侧是旋转一周的三维头模。点击在浏览器中查看三维模型。"></a>
  <a href="https://snaphead3d.github.io/zh/?sample=flint"><img src="examples/flint.webp" width="49%" alt="光头、浓眉、深色短须男子的肖像，右侧是旋转一周的三维头模。点击在浏览器中查看三维模型。"></a>
  <a href="examples/hsr0028.png"><img src="examples/hsr0028.png" width="49%" alt="输入照片与重建头模的侧转视图，点击放大"></a>
  <a href="examples/hsr0102.png"><img src="examples/hsr0102.png" width="49%" alt="输入照片与重建头模的侧转视图，点击放大"></a>
</p>

<p align="center"><sub>左侧为输入的单张肖像，右侧为生成的三维头模。上排为虚构人物，下排为实拍照片。<br><a href="https://snaphead3d.github.io/zh/">在网页中旋转查看</a> · <a href="examples/README.md#credits">图像来源</a></sub></p>

## 功能

<table>
<tr>
<td width="50%" valign="middle">

### 交给 Agent

给一张照片，说出你的要求。随附的 Skill 会教 Agent 建模、检查预览、修改脸型并导出文件。

[接入 Agent →](GUIDE.zh-CN.md#接入智能体)

</td>
<td width="50%"><img src="docs/assets/agent.jpg" width="100%" alt="示意图：Agent 根据人像照片生成三维头模，展示正面和侧转效果并导出"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### 可加侧面照

一张照片就能建模。再加左右侧面照，下颌、脖子和侧脸轮廓会更像本人，侧面皮肤也会用上照片里的细节。

[使用多张照片 →](GUIDE.zh-CN.md#多张照片)

</td>
<td width="50%"><img src="docs/assets/photos.jpg" width="100%" alt="同一人的三张照片，以及由它们生成的头模在相同方向下的样子"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### 全头材质

单个 GLB 文件包含网格，以及覆盖面部、头皮和颈部的基础色、法线与粗糙度贴图，可直接导入 Blender。

[查看图库 →](examples/README.md)

</td>
<td width="50%"><img src="docs/assets/textures.jpg" width="100%" alt="同一个头模的基础色、法线、粗糙度和网格"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### 四边面网格

可导出 OBJ、FBX 或 USDZ，眼周和嘴周布线成环。皮肤和头皮全部为四边面，所有头模使用同一套拓扑。

[导出格式 →](GUIDE.zh-CN.md#导出格式)

</td>
<td width="50%"><img src="docs/assets/topology.jpg" width="100%" alt="同一个头模的贴图、灰模和四边面显示，以及眼周和嘴周的环形布线特写"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### 按毫米修改脸型

让下颌更窄、耳朵更小、鼻头更圆，直接告诉 Agent 即可。31 个滑杆覆盖头顶、面部和颈部，每次修改都会生成新版本，方便对比和回退。

[修改指南 →](GUIDE.zh-CN.md#修改脸型)

</td>
<td width="50%"><img src="docs/assets/sliders.jpg" width="100%" alt="三个头模，橙色标出加长下巴、收窄下颌和放大耳朵时发生变化的区域"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### 可编辑的面部毛发

眉毛、睫毛和胡须由独立的三维毛丝构成。可以分区调整疏密、长度、粗细、方向和颜色。可以单独补上唇须、减少颊须或让胡尖上翘。修改脸型时，毛根会跟随表面移动。[面部毛发控制](GUIDE.zh-CN.md#面部毛发)

[毛发编辑 →](GUIDE.zh-CN.md#面部毛发)

</td>
<td width="50%"><img src="docs/assets/facial-hair.jpg" width="100%" alt="同一头模的带皮肤视图与灰模视图，眉毛、睫毛和胡须均为独立毛丝"></td>
</tr>
</table>

建模在本机 CPU 上完成，无需独立显卡。安装后可[离线运行](GUIDE.zh-CN.md#离线安装)。

## 支持的 Agent

以下 Agent 可通过 Skill 使用，其他 MCP 客户端可连接本地服务。

<p>
  <a href="https://docs.anthropic.com/en/docs/claude-code/overview"><kbd><img src="https://www.google.com/s2/favicons?domain=claude.ai&amp;sz=64" alt="" width="16" valign="middle"> Claude Code</kbd></a> &nbsp;
  <a href="https://github.com/openai/codex"><kbd><img src="https://www.google.com/s2/favicons?domain=openai.com&amp;sz=64" alt="" width="16" valign="middle"> Codex</kbd></a> &nbsp;
  <a href="https://github.com/deepseek-ai/deepseek-harness"><kbd><img src="https://www.google.com/s2/favicons?domain=deepseek.com&amp;sz=64" alt="" width="16" valign="middle"> DeepSeek Harness</kbd></a> &nbsp;
  <a href="https://opencode.ai/docs/"><kbd><img src="https://www.google.com/s2/favicons?domain=opencode.ai&amp;sz=64" alt="" width="16" valign="middle"> OpenCode</kbd></a> &nbsp;
  <a href="GUIDE.zh-CN.md#接入智能体"><kbd>+ 其他 MCP 客户端</kbd></a>
</p>

## 安装

### 让 Agent 安装

在 Linux 电脑上，把下面的内容发给 Claude Code、Codex、DeepSeek Harness 或 OpenCode。Agent 会检查系统、安装 SnapHead 和对应的 Skill，再生成一个样例头模，确认安装可用。

~~~text
请在这台电脑上安装 SnapHead，并验证它能正常使用。

1. 阅读下面的安装说明，按步骤执行：
   https://raw.githubusercontent.com/SnapHead3D/SnapHead/main/AGENT_INSTALL.md
2. 使用 sudo 或修改主目录以外的内容前，先问我。
3. 完成后给我看样例头模的预览图，并用中文说明结果。
~~~

安装完成后新建会话，就可以生成第一个头模。

~~~text
用 SnapHead 把 portrait.jpg 做成三维头模，并导出 GLB。
~~~

### 用命令行安装

[下载 Linux 安装包](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz)并解压。在解压后的目录中运行以下命令，将 `portrait.jpg` 替换为照片路径。

~~~sh
./install.sh &&
~/.local/bin/snaphead build \
  "portrait.jpg" --wait
~~~

首次安装会下载约 4.06 GiB 的模型和依赖。详见[系统要求](GUIDE.zh-CN.md#安装)。

## 后续计划

头发生成正在开发中。

## 许可与引用

SnapHead 自身代码采用 [Apache-2.0](LICENSE) 开源许可。自带的脸型参数采用 [CC BY-NC 4.0](notices/REGRESSORS.md)，安装时下载的模型[各按原有条款](THIRD_PARTY.md)使用。

如果 SnapHead 对你的研究有帮助，请[引用本项目](CITATION.cff)。

## 更多信息

[使用指南](GUIDE.zh-CN.md) · [图库](examples/README.md) · [模型说明](MODEL_CARD.md) · [发布说明](https://github.com/SnapHead3D/SnapHead/releases/tag/v0.6.1) · [SHA-256 校验](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/SHA256SUMS)
