---
name: snaphead
description: Create a textured 3D head from one portrait or several photos of the same person, reshape parts of the face by millimeters and export GLB or quad-based OBJ, FBX and USDZ. 从一张人像或同一人的多张照片建立三维头模、按毫米修改脸型和五官，导出 GLB 或四边面 OBJ、FBX、USDZ。
---

Use the local `snaphead` CLI or its `snaphead_` MCP tools. If needed, use `~/.local/bin/snaphead`. Keep photos and previews local unless the user authorizes sharing.

Projects are stored in `~/.local/share/snaphead`. If your sandbox blocks that folder, request access for `build`, `edit`, `resume` and `select`. Other commands only read it, including `export` when `--out` points to your working directory. Keep `--wait` in a sandbox, because background work can stop when the command returns.

1. Run `snaphead build "/absolute/path/to/portrait.jpg" --wait`. For multiple faces, confirm the subject and use `--box LEFT TOP RIGHT BOTTOM` in upright image pixels. If the user has more photos of the same person, such as both sides, list them after the most frontal one, up to five in total. For existing work, use `snaphead history PROJECT`.
2. Use the returned project ID in place of `PROJECT`. For a background or MCP build, poll `status` until ready. Resume an interrupted job with `snaphead resume PROJECT --wait`.
3. Open the `review` image or provide its local path. Use `snaphead inspect PROJECT --version v001` for other views. For several photos, also open `photo_review`, which shows each photo beside the head from the same direction, and tell the user about any photo that `photos` lists as not used. Hidden surfaces are estimates.
4. When the user asks for a closer match, compare the overall head shape before editing the face. Use `compare` for the full head, `close` for the features and `lower` for the jaw and ears. The fine lines on the close-ups are 5 mm apart on the model. A shift shared by several features may come from camera alignment. Leave covered areas and uncertain depth alone unless the user gives a design target. Preserve the original version for comparison.
5. For a requested edit, run `snaphead capabilities` and choose from its `sliders`. Each moves one part in millimeters and lists its range and the values that are `just_visible` and `clearly_visible`. For example, `snaphead edit PROJECT --parent v001 --set jaw-width=-8 --set chin-length=3 --wait` creates a separate version.
   - Use the values the user gives. Otherwise start near `clearly_visible`, near `just_visible` for "slightly", and in between for "a bit".
   - Left and right are those of the person, so the left ear appears on the right of a front view.
   - Open `compare`, `close` and `lower` when available. Judge widths, eyes and ears in the front views of `compare`, because a turned photo hides them. Check that the request is visible and nothing else changed.
   - `moved_mm` is the real change. `reduced` explains which adjustments reached a limit. `also_moved_mm` lists the skin next to a part, which normally follows it. If a neighbor should stay, repeat from the same parent with `--keep NAME`. If `check_skin` names a bend that shows in the images, use a smaller value.
   - Values add to the parent. Start again from the same parent to replace an edit, or from the new version to go further.
   - Use `snaphead select PROJECT --expected v001 --version v002` to keep the edit. Substitute the actual versions.
6. Run `snaphead export PROJECT` for a GLB, which holds triangles. For quads, add `--format usdz` for Blender, `--format fbx` for Maya, 3ds Max or game engines, or `--format obj` for sculpting tools. Return every path in `files` when present, otherwise `file`, with the project ID and version.
