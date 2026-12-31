"""The modules that glslang makes of the compute shaders in compute.h, which are
the same as for OpenGL ES. Every other one is the smaller form that its
optimizer makes.
usage: kernels.py GLSLANG OUTPUT"""
import base64
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def number(text):
    """FNV-1a, which vkcheck finds a shader by."""
    n = 0xCBF29CE484222325
    for byte in text:
        n = (n ^ byte) * 0x100000001B3 % 2**64
    return n


def packed(words):
    """Seven bits in a byte, the lowest first. The first word of an instruction
    is two numbers, what it is and how long."""
    out = bytearray()

    def put(value):
        while value > 127:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)

    for word in words[:5]:
        put(word)
    at = 5
    while at < len(words):
        length = words[at] >> 16
        put(words[at] & 0xFFFF)
        put(length)
        for word in words[at + 1:at + length]:
            put(word)
        at += length
    return base64.b64encode(out).decode()


def main(compiler, output):
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        program, texts = folder / "kernels", folder / "texts"
        subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-function", HERE / "kernels.c", "-lm", "-o", program], check=True)
        subprocess.run([program], check=True, env={**os.environ, "KERNELS": str(texts)}, stdout=subprocess.DEVNULL)
        lines = ["// made by kernels.py; do not edit"]
        lines.append("static const struct { uint64_t text; unsigned words; const char *packed; } kernel_modules[] = {")
        for text in sorted(set(texts.read_bytes().split(b"\0")[:-1]), key=number):
            source, module = folder / "kernel.comp", folder / "module.spv"
            source.write_bytes(text)
            options = ["-Os"] if number(text) & 1 else []
            made = subprocess.run([compiler, "-V", "-g0", "--quiet", *options, "-o", module, source], capture_output=True, text=True)
            if made.returncode:
                sys.exit(f"{made.stdout}{text.decode()}")
            raw = module.read_bytes()
            words = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]
            code = packed(words)
            lines.append(f"    {{0x{number(text):016x}, {len(words)},")
            lines += [f'     "{code[i:i + 150]}"' for i in range(0, len(code), 150)]
            lines[-1] += "},"
        lines.append("};")
    pathlib.Path(output).write_text("\n".join(lines) + "\n")


main(*sys.argv[1:])
