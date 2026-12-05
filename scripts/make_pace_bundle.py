#!/usr/bin/env python3
"""Zip the source tree for uploading to PACE (no .git, builds, models or results).

Includes every file git tracks or would track (new files that are not
ignored), plus the llama.cpp submodule sources. Build folders, models,
results and ignored personal notes are left out: PACE builds from source and
downloads the model itself.

Usage: python scripts/make_pace_bundle.py [output.zip]
Default output: ../SUTRA-APT6122Project-pace.zip (next to the repository).
"""

import datetime
import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = "SUTRA-APT6122Project"


def git_files(directory, include_untracked):
    args = ["git", "-C", directory, "ls-files", "-z", "--cached"]
    if include_untracked:
        args += ["--others", "--exclude-standard"]
    output = subprocess.run(args, check=True, capture_output=True).stdout
    return [name for name in output.decode("utf-8").split("\0") if name]


def main():
    output = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else
                             os.path.join(ROOT, "..", PREFIX + "-pace.zip"))
    submodule = "external/llama.cpp"
    files = [f for f in git_files(ROOT, True) if f != submodule]
    files += [submodule + "/" + f for f in git_files(os.path.join(ROOT, submodule), False)]

    count = 0
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(set(files)):
            path = os.path.join(ROOT, name)
            if not os.path.isfile(path):
                continue  # deleted but not yet committed
            info = zipfile.ZipInfo.from_file(path, PREFIX + "/" + name)
            executable = name.endswith((".sh", ".py")) or "/scripts/" in "/" + name
            info.external_attr = (0o100755 if executable else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(path, "rb") as handle:
                data = handle.read()
            # PACE runs Linux: a Windows checkout (core.autocrlf=true) gives
            # CRLF line endings, which break bash scripts ($'\r': command not
            # found). Store the project's own text files, and every shell
            # script, with LF. Other llama.cpp files are stored as checked out.
            if (not name.startswith(submodule + "/") or name.endswith(".sh")) \
                    and b"\0" not in data:
                data = data.replace(b"\r\n", b"\n")
            if name.endswith(".sh") and b"\r" in data:
                sys.exit("Refusing to bundle %s: it still contains CR characters" % name)
            archive.writestr(info, data)
            count += 1

        # Record what was bundled: PACE has no .git to ask.
        def git(*args):
            result = subprocess.run(["git", "-C", ROOT] + list(args),
                                    capture_output=True, text=True)
            return result.stdout.strip()
        changed = len([l for l in git("status", "--porcelain").splitlines() if l])
        info = "commit=%s\nbranch=%s\nuncommitted_changes=%d\nbundled=%s\n" % (
            git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD"),
            changed, datetime.datetime.now().isoformat(timespec="seconds"))
        archive.writestr(PREFIX + "/BUNDLE_INFO.txt", info)

    size = os.path.getsize(output) / (1024 * 1024)
    print("Wrote %s: %d files, %.1f MB" % (output, count, size))


if __name__ == "__main__":
    main()
