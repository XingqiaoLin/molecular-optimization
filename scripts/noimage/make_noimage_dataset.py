#!/usr/bin/env python3
"""Strip the depiction from MuMOInstruct rows (Task 4d — the no-image training arm).

§4.1 showed the trained model barely uses the image at inference. It cannot show that the image
was useless during TRAINING: if the depiction shaped the weights, blanking the input afterwards
does not undo that. This builds the dataset that tests it — same rows, same order, same text,
no pixels.

What changes, per row:
  * the `images` field is dropped
  * the single `<image>` line is removed from the user turn

What deliberately does NOT change: every other character of the prompt, including the phrase
"the reference molecule shown in the image". Keeping it means the image's PRESENCE is the only
variable. The phrase is identical in all 745,260 rows, so it carries no information and the
model learns it as a constant; rewriting it would introduce a second difference between the arms
and make the comparison harder to defend. `--rewrite-instruction` is available if a reviewer
insists, but it is not the default and the two cannot be mixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

IMAGE_LINE = re.compile(r"^<image>\n", re.M)
IN_THE_IMAGE = re.compile(r" shown in the image")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-file", type=Path, required=True)
    ap.add_argument("--out-file", type=Path, required=True)
    ap.add_argument("--rewrite-instruction", action="store_true",
                    help="Also delete ' shown in the image' from the instruction. NOT the "
                         "default: it changes a second variable. Both arms must agree.")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    n = n_img = n_phrase = 0
    with args.in_file.open() as fin, args.out_file.open("w") as fout:
        for line in fin:
            row = json.loads(line)
            msg = row["messages"][0]
            if msg["role"] != "user":
                raise SystemExit(f"row {n}: first message is {msg['role']!r}, expected 'user'")
            text, k = IMAGE_LINE.subn("", msg["content"])
            if k != 1:
                raise SystemExit(f"row {n}: found {k} '<image>' lines, expected exactly 1")
            n_img += k
            if args.rewrite_instruction:
                text, j = IN_THE_IMAGE.subn("", text)
                n_phrase += j
            if "<image>" in text:
                raise SystemExit(f"row {n}: '<image>' still present after strip")
            msg["content"] = text
            row.pop("images", None)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if args.limit and n >= args.limit:
                break

    print(f"rows {n}   image lines removed {n_img}"
          + (f"   instruction phrases removed {n_phrase}" if args.rewrite_instruction else ""))
    print(f"wrote {args.out_file}")


if __name__ == "__main__":
    main()
