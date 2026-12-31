<h1 align="center">
  <img src="docs/assets/logo.svg" alt="" width="56" valign="middle"> SnapHead
</h1>

<p align="center">
  <a href="https://github.com/SnapHead3D/SnapHead/releases/tag/v0.6.1"><img src="https://img.shields.io/badge/release-v0.6.1-08C?style=flat" alt="Release v0.6.1"></a>
  <a href="https://snaphead3d.github.io/"><img src="https://img.shields.io/badge/project_page-view_in_3D-7C3AED?style=flat" alt="Project page: view the heads in 3D"></a>
  <img src="https://img.shields.io/badge/Linux-4493F8?style=flat&amp;logo=linux&amp;logoColor=white" alt="Platform: Linux">
  <img src="https://img.shields.io/badge/no_GPU_needed-2EA043?style=flat" alt="No GPU needed">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-08C?style=flat" alt="License: Apache-2.0"></a>
</p>

<p align="center"><sub><strong>English</strong> · <a href="README.zh-CN.md">中文</a></sub></p>

<h2 align="center">From Snapshots to Realistic 3D Heads</h2>

<p align="center">
  Create realistic, textured and editable 3D heads from your photos, right inside your favorite AI coding agent.
</p>

<h3 align="center"><a href="#install-with-your-agent"><ins>Install with your agent</ins></a> &nbsp;·&nbsp; <a href="https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz"><ins>Download for Linux</ins></a></h3>

<p align="center">
  <a href="https://snaphead3d.github.io/?sample=onyx"><img src="examples/onyx.webp" width="49%" alt="Portrait of a bald man with a short black beard, next to his 3D head turning full circle. Open in 3D."></a>
  <a href="https://snaphead3d.github.io/?sample=flint"><img src="examples/flint.webp" width="49%" alt="Portrait of a bald man with thick eyebrows and a short dark beard, next to his 3D head turning full circle. Open in 3D."></a>
  <a href="examples/hsr0028.png"><img src="examples/hsr0028.png" width="49%" alt="Input portrait and rotated reconstruction. Open full size."></a>
  <a href="examples/hsr0102.png"><img src="examples/hsr0102.png" width="49%" alt="Input portrait and rotated reconstruction. Open full size."></a>
</p>

<p align="center"><sub>One portrait in, one 3D head out. The top two people are fictional. The bottom two come from real photos.<br><a href="https://snaphead3d.github.io/">Turn these heads in your browser</a> · <a href="examples/README.md#credits">Image credits</a></sub></p>

## Features

<table>
<tr>
<td width="50%" valign="middle">

### Ask Your Agent

Hand over a photo and say what you want. The included Skill teaches your agent to build the head, check the preview, make edits and export the file.

[Agent setup →](GUIDE.md#agent-integration)

</td>
<td width="50%"><img src="docs/assets/agent.jpg" width="100%" alt="Illustration of an agent chat that turns a portrait into a 3D head, shows front and turned views, and exports it"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### Add More Photos

One photo is enough. Add a photo of each side, and the jaw, neck and profile follow the person more closely, with their own skin detail on the sides.

[Using several photos →](GUIDE.md#several-photos)

</td>
<td width="50%"><img src="docs/assets/photos.jpg" width="100%" alt="Three photos of one person, and the head built from them seen from the same three directions"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### Full-Head Textures

One GLB holds the mesh with base color, normal and roughness maps for the face, scalp and neck. Import it straight into Blender.

[Gallery →](examples/README.md)

</td>
<td width="50%"><img src="docs/assets/textures.jpg" width="100%" alt="One reconstructed head split into base color, normal, roughness and mesh views"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### Clean Quads

Export OBJ, FBX or USDZ with edge loops around the eyes and mouth. The skin and scalp are all quads, and every head shares the same topology.

[Export formats →](GUIDE.md#export-formats)

</td>
<td width="50%"><img src="docs/assets/topology.jpg" width="100%" alt="One reconstructed head shown with its texture, as clay and as quads, with close-ups of the edge loops around the eye and mouth"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### Edit in Millimeters

Ask for a narrower jaw, smaller ears or a rounder nose tip. 31 sliders cover the crown, face and neck. Every edit is a new version, so you can compare results and go back.

[Editing guide →](GUIDE.md#editing-a-head)

</td>
<td width="50%"><img src="docs/assets/sliders.jpg" width="100%" alt="Three heads with the areas moved by a longer chin, a narrower jaw and larger ears highlighted in orange"></td>
</tr>
<tr>
<td width="50%" valign="middle">

### Editable Facial Hair

Eyebrows, eyelashes and beards are separate 3D strands. Adjust density, length, thickness, direction and color by region. Add a moustache, thin the cheeks or lift the tips. Roots follow the surface as you reshape the head. [Facial hair controls](GUIDE.md#facial-hair)

[Edit facial hair →](GUIDE.md#facial-hair)

</td>
<td width="50%"><img src="docs/assets/facial-hair.jpg" width="100%" alt="The same head with skin and in plain gray, with separate strands for the eyebrows, eyelashes and beard"></td>
</tr>
</table>

Reconstruction runs locally on the CPU. No GPU is required. Once installed, SnapHead [works offline](GUIDE.md#offline-installation).

## Supported Agents

Works as a Skill in these agents, or in any MCP client through the local server.

<p>
  <a href="https://docs.anthropic.com/en/docs/claude-code/overview"><kbd><img src="https://www.google.com/s2/favicons?domain=claude.ai&amp;sz=64" alt="" width="16" valign="middle"> Claude Code</kbd></a> &nbsp;
  <a href="https://github.com/openai/codex"><kbd><img src="https://www.google.com/s2/favicons?domain=openai.com&amp;sz=64" alt="" width="16" valign="middle"> Codex</kbd></a> &nbsp;
  <a href="https://github.com/deepseek-ai/deepseek-harness"><kbd><img src="https://www.google.com/s2/favicons?domain=deepseek.com&amp;sz=64" alt="" width="16" valign="middle"> DeepSeek Harness</kbd></a> &nbsp;
  <a href="https://opencode.ai/docs/"><kbd><img src="https://www.google.com/s2/favicons?domain=opencode.ai&amp;sz=64" alt="" width="16" valign="middle"> OpenCode</kbd></a> &nbsp;
  <a href="GUIDE.md#mcp"><kbd>+ any MCP client</kbd></a>
</p>

## Install

### Install with your agent

Paste this into Claude Code, Codex, DeepSeek Harness or OpenCode on your Linux machine. Your agent checks the system, installs SnapHead with its Skill, and builds a sample head to confirm that it works.

~~~text
Install SnapHead on this machine and verify that it works.

1. Read these instructions and follow them step by step:
   https://raw.githubusercontent.com/SnapHead3D/SnapHead/main/AGENT_INSTALL.md
2. Ask me before you use sudo or change anything outside my home directory.
3. When you finish, show me the preview of the sample head.
~~~

Then start a new session and ask for your first head.

~~~text
Use SnapHead to turn portrait.jpg into a 3D head and export the GLB.
~~~

### Install from the command line

[Download the Linux package](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz) and extract it. Run these commands in the extracted directory, replacing `portrait.jpg` with the path to your photo.

~~~sh
./install.sh &&
~/.local/bin/snaphead build \
  "portrait.jpg" --wait
~~~

First-time setup downloads about 4.06 GiB of models and dependencies. See [system requirements](GUIDE.md#installation).

## What's Next

Scalp hairstyles are under development.

## License and Citation

SnapHead's own code is open source under [Apache-2.0](LICENSE). The included shape parameters use [CC BY-NC 4.0](notices/REGRESSORS.md), and downloaded models keep [their own terms](THIRD_PARTY.md).

If SnapHead helps your research, please [cite it](CITATION.cff).

## Learn More

[User guide](GUIDE.md) · [Gallery](examples/README.md) · [Model notes](MODEL_CARD.md) · [Release notes](https://github.com/SnapHead3D/SnapHead/releases/tag/v0.6.1) · [SHA-256 checksums](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/SHA256SUMS)
