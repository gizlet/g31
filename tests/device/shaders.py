"""The shaders of vkcheck, written with spv.py. usage: shaders.py OUTPUT"""
import sys
from spv import INPUT, OUTPUT, PUSH, UNIFORM, E, Shader, header

VERTEX, INSTANCE, FRAG_COORD = 42, 43, 15
all_shaders = {}


def shader(stage, **more):
    def add(build):
        s = Shader(stage, **more)
        build(s)
        all_shaders[build.__name__] = s
        return build
    return add


def square(c):
    """Corner number 0-5 of two triangles, as (0 or 1, 0 or 1)."""
    x = c.eq(1).any(c.eq(4)).any(c.eq(5)).pick(1.0, 0.0)
    y = c.eq(2).any(c.eq(3)).any(c.eq(5)).pick(1.0, 0.0)
    return x, y


def place(s, cell, x, y):
    """Put a corner of a cell of the four by four grid."""
    s.set_position(s.vec(((cell % 4).to("float") + x) * 0.5 - 1.0, ((cell // 4 % 4).to("float") + y) * 0.5 - 1.0, 0.5, 1.0))


def tint(s, cell):
    return s.vec((cell % 4).to("float") / 3.0, (cell // 4 % 4).to("float") / 3.0, 1.0, 1.0)


@shader("vertex")
def VID_LIST_VS(s):
    v = s.builtin("int", VERTEX)
    place(s, v // 6, *square(v % 6))
    s.output(("float", 4), 0).store(tint(s, v // 6))


@shader("vertex")
def VID_STRIP_VS(s):
    v = s.builtin("int", VERTEX)
    place(s, v // 4, (v % 2).to("float"), (v // 2 % 2).to("float"))
    s.output(("float", 4), 0).store(tint(s, v // 4))


@shader("vertex")
def VID_FAN_VS(s):
    v = s.builtin("int", VERTEX)
    c = v % 4
    place(s, v // 4, c.eq(1).any(c.eq(2)).pick(1.0, 0.0), (c >= 2).pick(1.0, 0.0))
    s.output(("float", 4), 0).store(tint(s, v // 4))


@shader("vertex")
def VID_ATTR_VS(s):
    """The corner comes from a buffer, the cell from the vertex number."""
    p = s.input(("float", 2), 0)
    v = s.builtin("int", VERTEX)
    place(s, v // 6, p.x, p.y)
    s.output(("float", 4), 0).store(tint(s, v // 6))


@shader("vertex")
def IID_LIST_VS(s):
    v, i = s.builtin("int", VERTEX), s.builtin("int", INSTANCE)
    place(s, i, *square(v % 6))
    s.output(("float", 4), 0).store(tint(s, i))


@shader("vertex")
def IID_ATTR_VS(s):
    p = s.input(("float", 2), 0)
    i = s.builtin("int", INSTANCE)
    place(s, i, p.x, p.y)
    s.output(("float", 4), 0).store(tint(s, i))


@shader("vertex")
def IID_BOTH_VS(s):
    """The place comes from a buffer that steps with the instances, the color from the number."""
    p, w = s.input(("float", 2), 0), s.input("float", 1)
    i = s.builtin("int", INSTANCE)
    place(s, w.to("int"), p.x, p.y)
    s.output(("float", 4), 0).store(tint(s, i))


@shader("vertex")
def RECT_VS(s):
    """A plain position, with a color for every vertex."""
    p, c = s.input(("float", 3), 0), s.input(("float", 4), 1)
    s.set_position(s.vec(p.x, p.y, p.z, 1.0))
    s.output(("float", 4), 0).store(c)


@shader("vertex")
def POINT_VS(s):
    p, c = s.input(("float", 3), 0), s.input(("float", 4), 1)
    s.set_position(s.vec(p.x, p.y, p.z, 1.0))
    s.set_point_size(1.0)
    s.output(("float", 4), 0).store(c)


@shader("vertex")
def PUSH_VS(s):
    """push.rect places a unit square, push.z.x is its depth."""
    p = s.input(("float", 2), 0)
    push = s.block("Push", [("float", 4), ("float", 4), ("float", 4)], [0, 16, 32], PUSH)
    r = s.member(push, 0, ("float", 4)).load()
    z = s.member(push, 2, ("float", 4)).load()
    s.set_position(s.vec(r.x + (r.z - r.x) * p.x, r.y + (r.w - r.y) * p.y, z.x, 1.0))
    s.output(("float", 2), 0).store(p)


@shader("fragment")
def PUSH_FS(s):
    push = s.block("Push", [("float", 4), ("float", 4), ("float", 4)], [0, 16, 32], PUSH)
    s.output(("float", 4), 0).store(s.member(push, 1, ("float", 4)).load())


def pushed_colors(s, count):
    row = ("array", ("float", 4), count)
    s.stride(row, 16)
    return s.block("Push", [row], [0], PUSH)


@shader("vertex")
def PUSH_ARRAY_VS(s):
    """The number of the cell picks one of the five colors."""
    v = s.builtin("int", VERTEX)
    colors = pushed_colors(s, 5)
    place(s, v // 6, *square(v % 6))
    s.output(("float", 4), 0).store(s.element(colors, 0, v // 6 % 5, ("float", 4)).load())
    s.output("float", 1).store((v // 6 % 5).to("float"))


@shader("fragment")
def PUSH_ARRAY_FS(s):
    """The color of the vertex shader, mixed with the next one, from an array that is longer."""
    c, n = s.input(("float", 4), 0), s.input("float", 1)
    colors = pushed_colors(s, 7)
    s.output(("float", 4), 0).store((c + s.element(colors, 0, (n + 0.5).to("int") + 1, ("float", 4)).load()) * 0.5)


@shader("fragment")
def PUSH_LAST_FS(s):
    """The color of the vertex shader and a member behind its array."""
    c = s.input(("float", 4), 0)
    push = s.block("Last", [("float", 4)], [80], PUSH)
    s.output(("float", 4), 0).store((c + s.member(push, 0, ("float", 4)).load()) * 0.5)


@shader("fragment")
def SAME2_FS(s):
    c = s.input(("float", 4), 0)
    s.output(("float", 4), 0).store(c)
    s.output(("float", 4), 1).store(c)


@shader("vertex")
def PLACE_VS(s):
    """A square from the buffer, its corner as texture coordinate."""
    p = s.input(("float", 2), 0)
    s.set_position(s.vec(p.x * 2.0 - 1.0, p.y * 2.0 - 1.0, 0.5, 1.0))
    s.output(("float", 2), 0).store(p)


@shader("fragment")
def COLOR_FS(s):
    s.output(("float", 4), 0).store(s.input(("float", 4), 0))


@shader("fragment")
def COLOR2_FS(s):
    c = s.input(("float", 4), 0)
    s.output(("float", 4), 0).store(c)
    s.output(("float", 4), 1).store(s.vec(c.y, c.x, c.z, c.w))


@shader("fragment")
def UBO_FS(s):
    b = s.block("Block", [("float", 4)], [0], UNIFORM, 0, 0)
    s.output(("float", 4), 0).store(s.member(b, 0, ("float", 4)).load())


@shader("fragment")
def TEXTURE_FS(s):
    t = s.texture(0, 0)
    s.output(("float", 4), 0).store(s.sample(t, s.input(("float", 2), 0)))


@shader("vertex")
def TEXTURE_VS(s):
    """The color of each cell comes from a texture."""
    v = s.builtin("int", VERTEX)
    cell = v // 6
    place(s, cell, *square(v % 6))
    middle = s.vec(((cell % 4).to("float") + 0.5) / 4.0, ((cell // 4).to("float") + 0.5) / 4.0)
    s.output(("float", 4), 0).store(s.sample_level(s.texture(0, 0), middle, 0.0))


@shader("fragment")
def SHADE_FS(s):
    """The color of the vertices times a texture."""
    c = s.builtin(("float", 4), FRAG_COORD)
    shade = s.sample(s.texture(0, 1), s.vec(c.x / 64.0, c.y / 64.0))
    s.output(("float", 4), 0).store(s.input(("float", 4), 0) * shade)


def cell_of(at):
    """Column and row of a cell, and the place in it."""
    x, y = at.x * 4.0, at.y * 4.0
    column, row = x.to("int"), y.to("int")
    return column, row, x - column.to("float"), y - row.to("float")


@shader("fragment")
def LAYERS_FS(s):
    """Each column shows a layer, each row every second level."""
    column, row, x, y = cell_of(s.input(("float", 2), 0))
    t = s.texture(0, 0, "sampler2darray")
    s.output(("float", 4), 0).store(s.sample_level(t, s.vec(x, y, column.to("float")), (row * 2).to("float")))


@shader("fragment")
def SIDES_FS(s):
    """Six sides of a cube and two of them again, in two levels."""
    column, row, x, y = cell_of(s.input(("float", 2), 0))
    side = (row % 2 * 4 + column) % 6
    u, v = x * 2.0 - 1.0, y * 2.0 - 1.0
    zero = s.wrap(0.0, "float")
    left, up = zero - u, zero - v
    where = s.vec(side.eq(0).pick(1.0, side.eq(1).pick(-1.0, side.eq(5).pick(left, u))),
                  side.eq(2).pick(1.0, side.eq(3).pick(-1.0, up)),
                  side.eq(4).pick(1.0, side.eq(5).pick(-1.0, side.eq(0).pick(left, side.eq(1).pick(u, side.eq(2).pick(v, up))))))
    s.output(("float", 4), 0).store(s.sample_level(s.texture(0, 0, "samplercube"), where, (row // 2 * 2).to("float")))


def lookups():
    """One shader for each way to look up, in a texture of 64 by 64 texels."""
    BIAS, LOD, GRAD, OFFSET = 1, 2, 4, 8
    moved = lambda s: s.constants("int", 3, -2)
    number = lambda s, v: s.wrap(v, "float")
    steps = lambda s: (s.constants("float", 4 / 64, 0.0), s.constants("float", 0.0, 1 / 64))
    corner = lambda s, uv: uv + s.constants("float", 1 / 128, 1 / 128)
    ways = {
        "OFFSET": lambda s, t, uv: s.lookup(87, t, uv, OFFSET, moved(s)),
        "BIAS": lambda s, t, uv: s.lookup(87, t, uv, BIAS, number(s, 2.0)),
        "LEVEL": lambda s, t, uv: s.lookup(88, t, uv, LOD | OFFSET, number(s, 1.0), moved(s)),
        "STEPS": lambda s, t, uv: s.lookup(88, t, uv, GRAD, *steps(s)),
        "STEPS_OFFSET": lambda s, t, uv: s.lookup(88, t, uv, GRAD | OFFSET, *steps(s), moved(s)),
        "DIVIDED": lambda s, t, uv: s.lookup(91, t, s.vec(uv * 2.0, 2.0)),
        "GATHER": lambda s, t, uv: s.lookup(96, t, corner(s, uv), E(s, s.const("int", 1), "int")),
        "GATHER_OFFSET": lambda s, t, uv: s.lookup(96, t, corner(s, uv), E(s, s.const("int", 2), "int"), OFFSET, moved(s)),
        "LEVELS": lambda s, t, uv: s.vec(s.levels(t).to("float") / 255.0, 0.0, 0.0, 1.0),
        "FITTING": lambda s, t, uv: s.vec(s.fitting(t, uv * 4.0) / 16.0, s.fitting(t, uv * 512.0) / 16.0),
    }
    for name, way in ways.items():
        s = Shader("fragment")
        t = s.texture(0, 0)
        s.output(("float", 4), 0).store(way(s, t, s.input(("float", 2), 0)))
        all_shaders[f"LOOKUP_{name}_FS"] = s


lookups()


def first_texel(s):
    return s.member(s.block("Row", ["int"], [0], PUSH), 0, "int").load()


def texel_of_pixel(s):
    c = s.builtin(("float", 4), FRAG_COORD)
    return first_texel(s) + c.x.to("int") + c.y.to("int") * 64


@shader("fragment")
def ROW_FS(s):
    """Each pixel shows a texel of a buffer."""
    s.output(("float", 4), 0).store(s.fetch_texel(s.row("float", 0, 0), texel_of_pixel(s)))


@shader("fragment")
def ROW_INT_FS(s):
    v = s.fetch_texel(s.row("int", 0, 0), texel_of_pixel(s))
    s.output(("float", 4), 0).store((v & 255).to("float") / 255.0)


@shader("fragment")
def ROW_UINT_FS(s):
    v = s.fetch_texel(s.row("uint", 0, 0), texel_of_pixel(s))
    s.output(("float", 4), 0).store((v & 255).to("float") / 255.0)


@shader("fragment")
def ROW_TWO_FS(s):
    n = texel_of_pixel(s)
    a, b = s.fetch_texel(s.row("float", 0, 0), n), s.fetch_texel(s.row("uint", 0, 1), n)
    s.output(("float", 4), 0).store(s.vec(a.x, a.y, b.x.to("float") / 255.0, b.y.to("float") / 255.0))


@shader("fragment")
def ROW_SIZE_FS(s):
    n = s.texels(s.row("float", 0, 0))
    s.output(("float", 4), 0).store(s.vec(*[((n >> k) & 255).to("float") / 255.0 for k in (0, 8, 16)], 1.0))


@shader("vertex")
def ROW_VS(s):
    """Place and color of each vertex come from a buffer that is no vertex buffer."""
    t, n = s.row("float", 0, 0), first_texel(s) + s.builtin("int", VERTEX) * 2
    p = s.fetch_texel(t, n)
    s.set_position(s.vec(p.x * 2.0 - 1.0, p.y * 2.0 - 1.0, 0.5, 1.0))
    s.output(("float", 4), 0).store(s.fetch_texel(t, n + 1))


def vertex_with(s, color):
    p = s.input(("float", 2), 0)
    s.set_position(s.vec(p.x * 2.0 - 1.0, p.y * 2.0 - 1.0, 0.5, 1.0))
    s.output(("float", 4), 0).store(color)


@shader("vertex")
def INPUT_VS(s):
    vertex_with(s, s.input(("float", 4), 1))


@shader("vertex")
def INPUT_INT_VS(s):
    vertex_with(s, (s.input(("int", 4), 1) & 255).to("float") / 255.0)


@shader("vertex")
def INPUT_UINT_VS(s):
    vertex_with(s, (s.input(("uint", 4), 1) & 255).to("float") / 255.0)


@shader("fragment")
def SPEC_FS(s):
    r, g, b = s.spec("float", 0.25, 0), s.spec("int", 1, 1), s.spec("bool", False, 2)
    s.output(("float", 4), 0).store(s.vec(r, g.to("float") / 4.0, b.pick(1.0, 0.0), 1.0))


@shader("vertex")
def SPEC_VS(s):
    p = s.input(("float", 2), 0)
    cell = s.spec("int", 0, 3)
    place(s, cell, p.x, p.y)
    s.output(("float", 4), 0).store(tint(s, cell))


@shader("fragment")
def SPEC_OP_FS(s):
    """Constants computed from one specialization constant n: n * 2 + 1, n > 2, and a choice."""
    n = s.spec("int", 1, 1)
    odd = s.spec_op("int", 128, s.spec_op("int", 132, n, 2), 1)
    big = s.spec_op("bool", 173, n, E(s, s.const("int", 2), "int"))
    pick = s.spec_op("int", 169, big, E(s, s.const("int", 6), "int"), E(s, s.const("int", 3), "int"))
    s.output(("float", 4), 0).store(s.vec(odd.to("float") / 16.0, pick.to("float") / 8.0, big.pick(1.0, 0.0), 1.0))


@shader("vertex")
def FLAT_VS(s):
    p, c = s.input(("float", 3), 0), s.input(("float", 4), 1)
    s.set_position(s.vec(p.x, p.y, p.z, 1.0))
    s.output(("float", 4), 0, flat=True).store(c)


@shader("fragment")
def FLAT_FS(s):
    s.output(("float", 4), 0).store(s.input(("float", 4), 0, flat=True))


@shader("vertex")
def INT_VS(s):
    """Whole numbers of both signs from a buffer, and a float that no draw should mind."""
    p, n, u, x = s.input(("float", 3), 0), s.input(("int", 2), 1), s.input("uint", 2), s.input("float", 3)
    s.set_position(s.vec(p.x, p.y, p.z, 1.0))
    ok = x.eq(x)  # false for NaN
    s.output(("float", 4), 0).store(s.vec((n.x + 5).to("float") / 8.0, (n.y + 70000).to("float") / 8.0, u.to("float") / 4294967296.0, ok.pick(1.0, 0.5)))


@shader("vertex")
def WIDE_VS(s):
    """Six inputs, the color is made of the last four."""
    p = s.input(("float", 3), 0)
    parts = [s.input("float", k) for k in range(1, 6)]
    s.set_position(s.vec(p.x, p.y, p.z, 1.0))
    s.output(("float", 4), 0).store(s.vec(parts[1], parts[2], parts[3], parts[4]))


@shader("compute", local=(1, 1, 1))
def MOVE_CS(s):
    """Copy entry n of one buffer to the same entry of another."""
    row = ("runtime", ("float", 4))
    s.stride(row, 16)
    a = s.block("From", [row], [0], UNIFORM, 0, 0, buffer=True)
    b = s.block("To", [row], [0], UNIFORM, 0, 1, buffer=True)
    n = s.builtin(("uint", 3), 28).x
    s.element(b, 0, n, ("float", 4)).store(s.element(a, 0, n, ("float", 4)).load())


with open(sys.argv[1], "w") as f:
    f.write(header(all_shaders))
