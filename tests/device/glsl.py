"""The modules that glslang makes of the shaders in glsl/. A name ends with what
the shader is, and with S for the smaller form that its optimizer makes.
usage: glsl.py GLSLANG OUTPUT"""
import pathlib
import subprocess
import sys
import tempfile

KINDS = {".vert": "VS", ".frag": "FS", ".comp": "CS"}


def module(compiler, source, options):
    with tempfile.TemporaryDirectory() as folder:
        to = pathlib.Path(folder) / "module.spv"
        subprocess.run([compiler, "-V", "-g0", "--quiet", *options, "-o", to, source], check=True)
        raw = to.read_bytes()
    return [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]


def main(compiler, output):
    lines = ["// made by glsl.py; do not edit"]
    sources = pathlib.Path(__file__).resolve().parent / "glsl"
    for source in sorted(sources.iterdir()):
        if source.suffix not in KINDS:
            continue
        name = f"{source.stem}_{KINDS[source.suffix]}".upper()
        for end, options in [("", []), ("S", ["-Os"])]:
            words = module(compiler, source, options)
            lines.append(f"static const uint32_t {name}{end}[{len(words)}] = {{")
            for i in range(0, len(words), 10):
                lines.append("    " + " ".join(f"0x{w:x}," for w in words[i:i + 10]))
            lines.append("};")
    pathlib.Path(output).write_text("\n".join(lines) + "\n")


main(*sys.argv[1:])
