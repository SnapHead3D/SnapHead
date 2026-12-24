---
name: snaphead
description: Create a textured 3D head from one portrait, edit facial regions and export a static GLB. 从单张人像建立三维头模、调整脸型并导出 GLB。
---

Use the local `snaphead` CLI or its `snaphead_` MCP tools. If needed, use `~/.local/bin/snaphead`. Keep photos and previews local unless the user authorizes sharing.

1. Run `snaphead build "/absolute/path/to/portrait.jpg" --wait`. For multiple faces, confirm the subject and use `--box LEFT TOP RIGHT BOTTOM` in upright image pixels. For existing work, use `snaphead history PROJECT`.
2. Use the returned project ID in place of `PROJECT`. For a background or MCP build, poll `status` until ready. Resume an interrupted job with `snaphead resume PROJECT --wait`.
3. Open the `review` image or provide its local path. Use `snaphead inspect PROJECT --version v001` for other views. Hidden surfaces are estimates.
4. For a requested edit, list regions and modes with `snaphead capabilities`. For example, `snaphead edit PROJECT --parent v001 --set chin=full --wait` creates a separate version. Compare matching views. Use `snaphead select PROJECT --expected v001 --version v002` to keep the edit. Substitute the actual versions.
5. Run `snaphead export PROJECT`. Return the exported file path, project ID and version.
