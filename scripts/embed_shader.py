#!/usr/bin/env python3
"""Embed a .metal shader source file into a C byte-array .inc header."""
import os
import sys

def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    base = os.path.splitext(os.path.basename(src))[0]
    name = "k" + "".join(p.capitalize() for p in base.split("_")) + "Metal"
    lines = [f"static const unsigned char {name}[] = {{\n"]
    for i in range(0, len(data), 20):
        lines.append(",".join(str(b) for b in data[i : i + 20]) + ",\n")
    lines.append("0};\n")
    lines.append(f"static const size_t {name}Len = {len(data)};\n")
    out = "".join(lines)
    if os.path.exists(dst) and open(dst).read() == out:
        return
    with open(dst, "w") as f:
        f.write(out)

if __name__ == "__main__":
    main()
