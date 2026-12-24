---
name: snaphead
description: Create a textured 3D head from one portrait or several photos of the same person, edit facial regions and export GLB or quad-based OBJ, FBX and USDZ. 从一张人像或同一人的多张照片建立三维头模、调整脸型，导出 GLB 或四边面 OBJ、FBX、USDZ。
---

Use the local `snaphead` CLI or its `snaphead_` MCP tools. If needed, use `~/.local/bin/snaphead`. Keep photos and previews local unless the user authorizes sharing.

Projects are stored in `~/.local/share/snaphead`. If your sandbox blocks that folder, request access for `build`, `edit`, `resume` and `select`. Other commands only read it, including `export` when `--out` points to your working directory. Keep `--wait` in a sandbox, because background work can stop when the command returns.

1. Run `snaphead build "/absolute/path/to/portrait.jpg" --wait`. For multiple faces, confirm the subject and use `--box LEFT TOP RIGHT BOTTOM` in upright image pixels. If the user has more photos of the same person, such as both sides, list them after the most frontal one, up to five in total. For existing work, use `snaphead history PROJECT`.
2. Use the returned project ID in place of `PROJECT`. For a background or MCP build, poll `status` until ready. Resume an interrupted job with `snaphead resume PROJECT --wait`.
3. Open the `review` image or provide its local path. Use `snaphead inspect PROJECT --version v001` for other views. For several photos, also open `photo_review`, which shows each photo beside the head from the same direction, and tell the user about any photo that `photos` lists as not used. Hidden surfaces are estimates.
4. For a requested edit, list regions and modes with `snaphead capabilities`. For example, `snaphead edit PROJECT --parent v001 --set chin=full --wait` creates a separate version. Compare matching views. Use `snaphead select PROJECT --expected v001 --version v002` to keep the edit. Substitute the actual versions.
5. Run `snaphead export PROJECT` for a GLB, which holds triangles. For quads, add `--format usdz` for Blender, `--format fbx` for Maya, 3ds Max or game engines, or `--format obj` for sculpting tools. Return every path in `files` when present, otherwise `file`, with the project ID and version.
