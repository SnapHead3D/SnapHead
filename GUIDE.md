# SnapHead user guide

[SnapHead](README.md) · [简体中文](GUIDE.zh-CN.md) · [Several photos](#several-photos) · [Export formats](#export-formats) · [Editing a head](#editing-a-head) · [Offline installation](#offline-installation)

## Installation

To let a coding agent do this for you, see [agent installation](README.md#install-with-your-agent).

SnapHead requires Linux x86-64 with Bash, curl, tar and GNU coreutils. Allow 14 GiB of disk space plus room for projects. The initial download of models and dependencies is about 4.06 GiB.

Download the [Linux package](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz) and [SHA256SUMS](https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/SHA256SUMS). The package includes all four SnapHead resource archives. Run these commands in the download directory.

~~~sh
grep -E '  snaphead-0[.]6[.]1-linux[.]tar[.]gz$' SHA256SUMS | sha256sum -c - &&
tar -xzf snaphead-0.6.1-linux.tar.gz &&
cd snaphead-0.6.1 &&
./install.sh
~~~

The default installation provides the CLI. To install a Skill at the same time, add `--codex`, `--claude`, `--dsh` or `--opencode` to the last line.

## Reconstruction

Run the following command in the directory containing your photo, replacing `portrait.jpg` with its filename. Use a near-frontal photo with a relaxed expression and both eyes and chin in frame.

~~~sh
~/.local/bin/snaphead build portrait.jpg --wait
~~~

| Field | Result |
| --- | --- |
| `model` | Path to the GLB |
| `review` | Path to a preview with the input crop and two views of the model |
| `project` | ID for editing, exporting and restoring versions |

The static head includes separate brows, lashes and any fitted beard. Scalp hair, accessories and animation rigs are excluded. The back of the head and occluded areas are estimates. See [model notes](MODEL_CARD.md).

### Several photos

Photos from other sides make the jaw, neck and profile more accurate and give the sides of the face their real skin detail. List them after the near-frontal photo, up to five photos in total. One photo of each side is a good set. Three photos take about six minutes on four CPU cores.

~~~sh
~/.local/bin/snaphead build front.jpg left.jpg right.jpg --wait
~~~

- Use sharp photos of the same person from the same period, with a similar relaxed expression.
- Show the whole head. In a side view, keep the ear, jaw and neck in frame and hair away from them.
- The first photo decides the face, eyes and lips, so choose the most frontal one. `--box` applies to it alone.

The result has two more fields.

| Field | Result |
| --- | --- |
| `photo_review` | Path to an image with each photo beside the head from the same direction |
| `photos` | Which photos were used. A photo that does not fit together with the first one is left out, with the reason. |

SnapHead does not check who is in a photo, so make sure that all of them show the same person.

## Export formats

`export` writes a GLB by default. GLB can only store triangles, so choose another format when you need quads. Replace `PROJECT` with your project ID.

~~~sh
~/.local/bin/snaphead export PROJECT --format usdz
~~~

| Format | Faces | Textures | Units |
| --- | --- | --- | --- |
| `glb` | Triangles | Base color, normal, roughness and ambient occlusion in one file | Meters |
| `usdz` | Quads | Base color, normal, roughness and ambient occlusion in one file | Meters |
| `fbx` | Quads | Linked base color and normal files. Roughness is saved beside them. | Centimeters |
| `obj` | Quads | Linked base color file. Normal and roughness are saved beside it. | Meters |

The quad formats preserve the skin and scalp as quads. Eyes, teeth, gums and socket edges contain some triangles. Facial strands are separate triangle meshes in all four formats. For OBJ, use a viewer with RGB vertex color support.

For Blender, use `usdz` to get quads with the complete material. Keep the files of an FBX or OBJ export in one folder. When you connect a normal or roughness map by hand, set its color space to Non-Color or Raw. The normal map uses the OpenGL convention, so flip its green channel for Unreal Engine.

To choose the location, use `--out` with a new filename. The extension selects the format.

~~~sh
~/.local/bin/snaphead export PROJECT --out "$PWD/head.fbx"
~~~

## Agent integration

The CLI and Skill use the same local installation. To add a Skill after installing the CLI, run the command for your agent and start a new session.

| Agent | Skill installation |
| --- | --- |
| Codex | `~/.local/bin/snaphead install --codex` |
| Claude Code | `~/.local/bin/snaphead install --claude` |
| DeepSeek Harness | `~/.local/bin/snaphead install --dsh` |
| OpenCode | `~/.local/bin/snaphead install --opencode` |

> Use SnapHead to reconstruct a head from `portrait.jpg`, export an FBX with quads and return its path.

### MCP

SnapHead also provides a local MCP server over stdio. Run `~/.local/bin/snaphead connect codex` to print the registration command, then execute that command. Substitute `claude` or `opencode` for other clients.

### DeepSeek Harness

DeepSeek Harness lets commands write only to your workspace, while SnapHead keeps projects in its own folder. When the agent builds or edits a head in `dsh web`, choose **Allow once**.

To skip these prompts, register the MCP server. Run `~/.local/bin/snaphead connect dsh`, add the printed `entry` to the listed file and restart `dsh`.

A headless run cannot ask, so allow the project folder in the command.

~~~sh
dsh headless --add-dir ~/.local/share/snaphead "Use SnapHead to turn portrait.jpg into a 3D head and export head.fbx here."
~~~

To let the agent check the previews, choose a model with image input, such as DeepSeek-V4.1-Flash.

### Project storage

Projects include the source portrait, facial measurements, meshes and previews. The default directory is `~/.local/share/snaphead/projects`. The CLI processes images locally. An agent may send previews to its own model provider depending on its configuration.

## Input images

Supported formats are JPEG, PNG, WebP and the first frame of an MPO file. The limits are 65 megapixels and 100 MiB per file.

SnapHead ignores much smaller faces in the background. When two people are close in size, the build stops. Add `--box LEFT TOP RIGHT BOTTOM` to choose one. Use pixel coordinates from the top left of the upright image. Include the forehead and chin.

Photos lying on their side or upside down are usually turned upright automatically. Check the preview.

### Texture options

Set these options when running `build`. Subsequent edits inherit them.

| Option | Effect |
| --- | --- |
| `--smile-fade 0.5` | Retain more of the cheek creases. |
| `--brow-prior 0` | Disable eyebrow estimation when both brows are hidden. |
| `--keep-eyes` | Preserve the initial eye texture. |

## Editing a head

The 31 sliders adjust the head, face and neck in millimeters. Nearby areas can move with an edit. Each edit creates a new version. The selected version stays active until you run `select`.

The following example uses a fresh project from [reconstruction](#reconstruction). Replace `h-0123456789abcdef` with its `project` ID. The edit makes the jaw 8 mm narrower and the chin 3 mm longer in `v002`.

~~~sh
project=h-0123456789abcdef
hf="$HOME/.local/bin/snaphead"
"$hf" edit "$project" --parent v001 --set jaw-width=-8 --set chin-length=3 --wait
~~~

| Field | Result |
| --- | --- |
| `compare` | Path to an image with the photo, the outlines of both versions on it, and both versions from the front and from each side |
| `close` | Close-up of the eyes, nose and mouth |
| `lower` | Lower face and ears. The fine grid marks 5 mm and the bold grid marks 10 mm on the model. |
| `moved_mm` | How far each slider moved the head |
| `also_moved_mm` | Neighboring parts that moved along by 0.25 mm or more |
| `reduced` | Explains which changes were limited to protect the surface. Check `moved_mm` for the actual result. |
| `check_skin` | Appears when a large change may leave a visible bend, with the part to look at |

To hold a neighboring part in place, add `--keep` with its name, for example `--keep chin-width`.

To keep the edit, run the next commands in the same shell. Export requires a new filename outside the project directory.

~~~sh
"$hf" select "$project" --expected v001 --version v002 &&
"$hf" export "$project" --out "$PWD/head.glb"
~~~

### Restore a version

~~~sh
"$hf" select "$project" --expected v002 --version v001
~~~

The exported `head.glb` stays unchanged. For an existing project, run `"$hf" history "$project"` to find the selected version. Its ID must match `--expected`.

### Sliders

Values add to the version named by `--parent`. Start from `v002` to go further, or from `v001` to try other values.

| Slider | Effect | Range in mm | Clearly visible from |
| --- | --- | --- | --- |
| `head-height` | Crown higher (+) or lower (−) | ±14 | 8 |
| `head-width` \* | Head wider (+) or narrower (−) above the ears | ±14 | 8 |
| `head-depth` | Back of the head fuller (+) or flatter (−) | ±14 | 9 |
| `forehead-forward` | Forehead rounder (+) or flatter (−) | ±5 | 4 |
| `brow-forward` | Brow ridge more (+) or less (−) prominent | ±3 | 2 |
| `temple-width` \* | Width at the temples | ±8 | 6 |
| `eye-size` | Whole eyes larger (+) or smaller (−) | ±3 | 2 |
| `eye-open` | Eyes open wider (+) or less (−) | ±2 | 1.5 |
| `eye-distance` | Eyes further apart (+) or closer together (−) | ±5 | 3.5 |
| `eye-height` | Eyes higher (+) or lower (−) | ±3 | 2.5 |
| `ear-size` \* | Ears larger (+) or smaller (−) | ±8 | 6 |
| `ear-flare` \* | Ears stick out more (+) or lie closer to the head (−) | ±7 | 5 |
| `ear-height` \* | Ears higher (+) or lower (−) | ±6 | 5 |
| `nose-width` \* | Width of the nose at the nostrils | ±8 | 3 |
| `nose-forward` | Tip of the nose further forward (+) or back (−) | ±5 | 3 |
| `nose-tip-up` | Tip of the nose turned up (+) or down (−) | ±4 | 3 |
| `nose-tip-width` | Tip of the nose rounder (+) or finer (−) | ±3 | 2.5 |
| `nose-length` | Nose longer (+) or shorter (−) | ±5 | 3 |
| `nose-bridge` | Bridge of the nose higher (+) or flatter (−) | ±4 | 2.5 |
| `cheekbone-width` \* | Width at the cheekbones | ±10 | 6 |
| `cheek-width` \* | Width of the face between cheekbones and jaw | ±12 | 8 |
| `cheek-fullness` \* | Cheeks beside the nose fuller (+) or hollower (−) | ±4 | 3 |
| `mouth-width` | Width of the mouth | ±8 | 6 |
| `upper-lip` | Upper lip fuller (+) or thinner (−) | ±2 | 1.5 |
| `lower-lip` | Lower lip fuller (+) or thinner (−) | ±2 | 1.5 |
| `jaw-width` \* | Width at the angles of the jaw | ±12 | 8 |
| `chin-width` | Width of the chin | ±12 | 9 |
| `chin-length` | Chin longer (+) or shorter (−) | ±8 | 4 |
| `chin-forward` | Chin further forward (+) or back (−) | ±7 | 4 |
| `double-chin` | Skin under the chin fuller (+) or tighter (−) | ±8 | 6 |
| `neck-width` | Width of the neck | ±14 | 10 |

A width counts both sides together, so `jaw-width=-8` moves each side by 4 mm.

\* These sliders also work on one side. Add `-left` or `-right` to the name, as in `jaw-width-left=-4`, which moves that side by 4 mm. Left and right are those of the person in the photo.

## Offline installation

On a connected Linux machine, run `./install.sh --prefetch --cache "$PWD/cache"` from the extracted Linux bundle. Copy the directory, including `cache`, to the offline machine for your own use. From the copy, run `./install.sh --offline --cache "$PWD/cache"`.

For a source-only installation, supply `--repository OWNER/REPO` or point `--assets` at the directory holding `snaphead-cranium.tar.gz`, `snaphead-native.tar.gz`, `snaphead-regressors.tar.gz` and `snaphead-templates.tar.gz` from the matching release.

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| Interrupted download | Repeat the installation command. Verified files are reused. |
| Interrupted build | Check `~/.local/bin/snaphead status PROJECT`, then run `~/.local/bin/snaphead resume PROJECT --wait` with your project ID. |
| Command missing | Use `~/.local/bin/snaphead` or add `~/.local/bin` to your `PATH`. |
| Missing or modified files | Run `~/.local/bin/snaphead doctor --full` to check the installation. |

## Facial hair

The primary portrait drives brows, lashes and beard. Use `inspect` for available groups. Left and right refer to the subject. To override the beard estimate, rebuild from the portrait with `--beard none`, `--beard short` or `--beard full`. Multipliers are absolute relative to the first fit.

```sh
snaphead edit PROJECT --parent v001 --groom brow.left.density=0.8 --groom lash.right.length=1.1 --wait
```

On heads built with v0.6, add a moustache even where no strands were fitted, then lift the ends. Replace PROJECT with your project ID.

```sh
snaphead edit PROJECT --parent v001 --region lip.coverage=0.75 --region lip.mm=9 --guides '{"sweep":14,"lift":8}' --wait
```

- Target the moustache (`lip`), chin (`chin`), cheeks and jaw (`cheek`) or neck (`neck`). Positive `coverage` reseeds the region. Zero clears it. Coverage measures the fraction of 3 mm cells with roots. Visible skin may vary. Set `mm` alone to change median strand arc length before styling without replacing existing roots.
- `--guides` replaces all guide settings. Pass `'{}'` to clear them. Use `{"soul":{"count":320,"width":18,"mm":7}}` for a small patch under the lower lip without a `chin` target. Set `bridge` to add corner roots. The `pigment` RGB triplet applies to targeted regions and added roots. See `snaphead capabilities` for ranges.
- Review `inspect` and both front and turn previews. Projects with strands retain their existing group controls. Rebuild from the portrait for regional editing on older heads.

## Uninstall and rollback

Remove any MCP registration in your agent. Run `~/.local/bin/snaphead uninstall` with the same agent flags used to install the Skill. Codex, DeepSeek Harness and OpenCode share one Skill link. Uninstall removes the CLI and requested links, leaving projects, installed versions and cache on disk.

Run `./install.sh --rollback` with the same agent flags to reactivate the previously installed release.

[Software license](LICENSE) · [Third-party credits](THIRD_PARTY.md)
