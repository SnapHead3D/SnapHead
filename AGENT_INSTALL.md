# Install SnapHead with an agent

These steps are for a coding agent such as Claude Code, Codex, DeepSeek Harness or OpenCode, installing SnapHead for its user. Work through them in order. If a check fails, stop and tell the user what you found.

Everything installs under the user's home directory. You do not need `sudo`. If your commands run in a sandbox, request access to the home directory for the steps below. Ask the user before you replace or remove any existing file.

## 1. Check the system

~~~sh
uname -sm
df -h ~
command -v bash curl tar sha256sum
~~~

Continue only if the first line is `Linux x86_64`, the home directory has at least 14 GiB free, and all four tools are present.

If `~/.local/bin/snaphead` already exists, run `~/.local/bin/snaphead --version`. For version `0.6.1`, add the Skill with `~/.local/bin/snaphead install` and your flag from step 3, run `~/.local/bin/snaphead doctor --full`, and go to step 5. For any other version, ask the user whether to upgrade.

## 2. Download and verify the package

~~~sh
mkdir -p ~/snaphead-setup && cd ~/snaphead-setup &&
curl -fLO https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/snaphead-0.6.1-linux.tar.gz &&
curl -fLO https://github.com/SnapHead3D/SnapHead/releases/download/v0.6.1/SHA256SUMS &&
grep -E '  snaphead-0[.]6[.]0-linux[.]tar[.]gz$' SHA256SUMS | sha256sum -c - &&
tar -xzf snaphead-0.6.1-linux.tar.gz
~~~

The checksum line must end in `OK`. If it does not, delete the downloaded package and try once more.

## 3. Install and add your Skill

Run the installer from `~/snaphead-setup/snaphead-0.6.1` with the flag for the agent you are.

| Agent | Command |
| --- | --- |
| Claude Code | `./install.sh --claude` |
| Codex | `./install.sh --codex` |
| DeepSeek Harness | `./install.sh --dsh` |
| OpenCode | `./install.sh --opencode` |
| Another agent | `./install.sh` |

The installer downloads about 4.06 GiB. If your shell limits how long a command can run, start it in the background and write its output to a log. The log can stay quiet for several minutes while large files download, so check that the process is still running before you treat it as stuck.

Installation is complete when the last line starts with `SnapHead 0.6.1 ready at`. If the installer exits earlier, run the same command again. Files that already passed verification are reused.

## 4. Verify the installation

~~~sh
~/.local/bin/snaphead doctor --full
~~~

The JSON output must contain `"integrity": "sha256"`. Then build the sample portrait from the package.

~~~sh
~/.local/bin/snaphead build ~/snaphead-setup/snaphead-0.6.1/examples/iris.png
~~~

The command returns a `project` ID and continues in the background. Allow several minutes for the first build. Check progress with the ID until `state` is `ready`.

~~~sh
~/.local/bin/snaphead status PROJECT
~~~

Open the image at the `review` path. It should show the input portrait beside a front view and a turned view of a 3D head with eyebrows and eyelashes. Check the fitted groups in `snaphead inspect PROJECT`. The `visual_review` field is a reminder to make this check. If `state` is `interrupted`, your sandbox stopped the background work. Run `~/.local/bin/snaphead resume PROJECT --wait` and keep it running until it finishes. If `state` is `failed`, read the file at the `log` path.

## 5. Report to the user

Tell the user:

- the installed version and that the command is `~/.local/bin/snaphead`
- the sample's `review` and `model` paths, and show the preview if you can
- that a new session is needed before the Skill loads
- an example request, such as "Use SnapHead to turn portrait.jpg into a 3D head and export the GLB."

Offer to delete `~/snaphead-setup`. SnapHead runs without it. The folder also contains the user guide, `snaphead-0.6.1/GUIDE.md`.

## More

- [User guide](GUIDE.md) for editing, input images, offline installation and troubleshooting
- [MCP setup](GUIDE.md#mcp) for agents without Skills
