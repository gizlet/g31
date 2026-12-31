"""A small SPIR-V builder. It writes modules in the shape glslang gives them."""

OPS = {  # by kind of scalar: float, int, uint
    "add": (129, 128, 128), "sub": (131, 130, 130), "mul": (133, 132, 132), "div": (136, 135, 134),
    "mod": (141, 139, 137), "and": (None, 199, 199), "or": (None, 197, 197), "xor": (None, 198, 198),
    "shl": (None, 196, 196), "shr": (None, 195, 194),
    "eq": (180, 170, 170), "ne": (182, 171, 171), "lt": (184, 177, 176), "gt": (186, 173, 172),
    "ge": (190, 175, 174), "le": (188, 179, 178),
}
KINDS = ("float", "int", "uint")
INPUT, UNIFORM, OUTPUT, FUNCTION, PUSH, UNIFORM_CONSTANT = 1, 2, 3, 7, 9, 0


def text(s):
    raw = s.encode() + b"\0"
    raw += b"\0" * (-len(raw) % 4)
    return [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw), 4)]


def bits(value):
    import struct
    return struct.unpack("<I", struct.pack("<f", value))[0]


class E:
    """A value: an id with its type and the shader it belongs to."""

    def __init__(self, s, id, ty):
        self.s, self.id, self.ty = s, id, ty

    @property
    def scalar(self):
        return self.ty[0] if isinstance(self.ty, tuple) else self.ty

    def binary(self, name, other, result=None):
        code = OPS[name][KINDS.index(self.scalar)]
        other = self.s.wrap(other, self.ty)
        return self.s.op(code, result or self.ty, self, other)

    def __add__(self, o): return self.binary("add", o)
    def __sub__(self, o): return self.binary("sub", o)
    def __mul__(self, o): return self.binary("mul", o)
    def __truediv__(self, o): return self.binary("div", o)
    def __floordiv__(self, o): return self.binary("div", o)
    def __mod__(self, o): return self.binary("mod", o)
    def __and__(self, o): return self.binary("and", o)
    def __or__(self, o): return self.binary("or", o)
    def __xor__(self, o): return self.binary("xor", o)
    def __lshift__(self, o): return self.binary("shl", o)
    def __rshift__(self, o): return self.binary("shr", o)
    def __lt__(self, o): return self.binary("lt", o, "bool")
    def __gt__(self, o): return self.binary("gt", o, "bool")
    def __le__(self, o): return self.binary("le", o, "bool")
    def __ge__(self, o): return self.binary("ge", o, "bool")
    def eq(self, o): return self.binary("eq", o, "bool")
    def ne(self, o): return self.binary("ne", o, "bool")

    def __getitem__(self, i):
        return self.s.op(81, self.ty[0], self, i)

    x = property(lambda self: self[0])
    y = property(lambda self: self[1])
    z = property(lambda self: self[2])
    w = property(lambda self: self[3])

    def to(self, kind):
        code = {("float", "int"): 110, ("float", "uint"): 109, ("int", "float"): 111, ("uint", "float"): 112,
                ("int", "uint"): 124, ("uint", "int"): 124}[self.scalar, kind]
        return self.s.op(code, (kind, self.ty[1]) if isinstance(self.ty, tuple) else kind, self)

    def any(self, other): return self.s.op(166, "bool", self, other)
    def all(self, other): return self.s.op(167, "bool", self, other)

    def pick(self, a, b):
        a = self.s.wrap(a, b.ty if isinstance(b, E) else "float")
        return self.s.op(169, a.ty, self, a, self.s.wrap(b, a.ty))


class Var:
    def __init__(self, s, id, ty, storage):
        self.s, self.id, self.ty, self.storage = s, id, ty, storage

    def load(self):
        return self.s.op(61, self.ty, self)

    def store(self, value):
        self.s.stmt(62, self, self.s.wrap(value, self.ty))


class Shader:
    MODEL = {"vertex": 0, "fragment": 4, "compute": 5}

    def __init__(self, stage, local=(1, 1, 1)):
        self.stage, self.local = stage, local
        self.count, self.memo, self.capabilities = 0, {}, {1}
        self.decor, self.defs, self.code, self.io = [], [], [], []
        self.main, self.glsl = self.new(), self.new()
        self.void = self.define(("void",), 19)
        self.fn = self.define(("fn",), 33, self.void)
        self.label = self.new()
        self.position = None

    def new(self):
        self.count += 1
        return self.count

    @staticmethod
    def words(code, args):
        args = [a.id if isinstance(a, (E, Var)) else a for a in args]
        return [(len(args) + 1) << 16 | code, *args]

    def define(self, key, code, *args):
        """A type: result id first."""
        if key not in self.memo:
            self.memo[key] = self.new()
            self.defs += self.words(code, [self.memo[key], *args])
        return self.memo[key]

    def type(self, ty):
        if ty == "bool": return self.define(ty, 20)
        if ty == "int": return self.define(ty, 21, 32, 1)
        if ty == "uint": return self.define(ty, 21, 32, 0)
        if ty == "float": return self.define(ty, 22, 32)
        if ty == "image2d": return self.define(ty, 25, self.type("float"), 1, 0, 0, 0, 1, 0)
        if ty == "sampler2d": return self.define(ty, 27, self.type("image2d"))
        if ty == "image2darray": return self.define(ty, 25, self.type("float"), 1, 0, 1, 0, 1, 0)
        if ty == "sampler2darray": return self.define(ty, 27, self.type("image2darray"))
        if ty == "imagecube": return self.define(ty, 25, self.type("float"), 3, 0, 0, 0, 1, 0)
        if ty == "samplercube": return self.define(ty, 27, self.type("imagecube"))
        if ty[0] == "row": return self.define(ty, 25, self.type(ty[1]), 5, 0, 0, 0, 1, 0)  # texels in a buffer
        if ty[0] == "rows": return self.define(ty, 27, self.type(("row", ty[1])))
        if ty[0] == "ptr": return self.define(ty, 32, ty[1], self.type(ty[2]))
        if ty[0] == "array": return self.define(ty, 28, self.type(ty[1]), self.const("uint", ty[2]))
        if ty[0] == "runtime": return self.define(ty, 29, self.type(ty[1]))
        if ty[0] == "struct": return self.define(ty, 30, *[self.type(t) for t in ty[2:]])
        return self.define(ty, 23, self.type(ty[0]), ty[1])  # ("float", 4)

    def const(self, ty, value):
        key = ("const", ty, value)
        if key not in self.memo:
            t = self.type(ty)
            self.memo[key] = self.new()
            if ty == "bool":
                self.defs += self.words(41 if value else 42, [t, self.memo[key]])
            else:
                self.defs += self.words(43, [t, self.memo[key], bits(value) if ty == "float" else value & 0xffffffff])
        return self.memo[key]

    def constants(self, kind, *values):
        """A constant vector."""
        ty = (kind, len(values))
        key = ("constants", ty, values)
        if key not in self.memo:
            t, parts = self.type(ty), [self.const(kind, v) for v in values]
            self.memo[key] = self.new()
            self.defs += self.words(44, [t, self.memo[key], *parts])
        return E(self, self.memo[key], ty)

    def spec(self, ty, value, spec_id):
        """A specialization constant."""
        t, r = self.type(ty), self.new()
        if ty == "bool":
            self.defs += self.words(48 if value else 49, [t, r])
        else:
            self.defs += self.words(50, [t, r, bits(value) if ty == "float" else value & 0xffffffff])
        self.decor += self.words(71, [r, 1, spec_id])
        return E(self, r, ty)

    def spec_op(self, ty, code, *args):
        """OpSpecConstantOp: a constant computed from specialization constants."""
        t, r = self.type(ty), self.new()
        args = [a if isinstance(a, E) else E(self, self.const(ty, a), ty) for a in args]
        self.defs += self.words(52, [t, r, code, *args])
        return E(self, r, ty)

    def wrap(self, value, ty):
        if isinstance(value, E): return value
        if isinstance(ty, tuple):
            return self.vec(*[value] * ty[1], kind=ty[0])
        return E(self, self.const(ty, value), ty)

    def op(self, code, ty, *args):
        t, r = self.type(ty), self.new()
        self.code += self.words(code, [t, r, *args])
        return E(self, r, ty)

    def stmt(self, code, *args):
        self.code += self.words(code, args)

    def vec(self, *parts, kind="float"):
        parts = [self.wrap(p, kind) for p in parts]
        size = sum(p.ty[1] if isinstance(p.ty, tuple) else 1 for p in parts)
        return self.op(80, (parts[0].scalar, size), *parts)

    def variable(self, ty, storage):
        p, r = self.type(("ptr", storage, ty)), self.new()
        self.defs += self.words(59, [p, r, storage])
        if storage in (INPUT, OUTPUT): self.io.append(r)
        return Var(self, r, ty, storage)

    def input(self, ty, location, flat=False):
        v = self.variable(ty, INPUT)
        self.decor += self.words(71, [v, 30, location])
        if flat: self.decor += self.words(71, [v, 14])
        return v.load()

    def builtin(self, ty, number):
        v = self.variable(ty, INPUT)
        self.decor += self.words(71, [v, 11, number])
        return v.load()

    def output(self, ty, location, flat=False, index=None):
        v = self.variable(ty, OUTPUT)
        self.decor += self.words(71, [v, 30, location])
        if index is not None: self.decor += self.words(71, [v, 32, index])
        if flat: self.decor += self.words(71, [v, 14])
        return v

    def per_vertex(self):
        """The gl_PerVertex block of glslang, without the unused clip distances."""
        if self.position is None:
            block = ("struct", "gl_PerVertex", ("float", 4), "float")
            v = self.variable(block, OUTPUT)
            t = self.type(block)
            self.decor += self.words(72, [t, 0, 11, 0]) + self.words(72, [t, 1, 11, 1]) + self.words(71, [t, 2])
            self.position = v
        return self.position

    def member(self, var, i, ty):
        p = self.type(("ptr", var.storage, ty))
        r = self.new()
        self.code += self.words(65, [p, r, var, self.const("int", i)])
        return Var(self, r, ty, var.storage)

    def element(self, var, i, index, ty):
        """Entry `index` of the array that is member `i` of a block."""
        p = self.type(("ptr", var.storage, ty))
        r = self.new()
        self.code += self.words(65, [p, r, var, self.const("int", i), index])
        return Var(self, r, ty, var.storage)

    def set_position(self, value):
        self.member(self.per_vertex(), 0, ("float", 4)).store(value)

    def set_point_size(self, value):
        self.member(self.per_vertex(), 1, "float").store(value)

    def block(self, name, members, offsets, storage, set=None, binding=None, buffer=False):
        ty = ("struct", name, *members)
        v = self.variable(ty, storage)
        t = self.type(ty)
        for i, o in enumerate(offsets): self.decor += self.words(72, [t, i, 35, o])
        self.decor += self.words(71, [t, 3 if buffer else 2])
        if set is not None:
            self.decor += self.words(71, [v, 34, set]) + self.words(71, [v, 33, binding])
        return v

    def stride(self, ty, bytes):
        self.decor += self.words(71, [self.type(ty), 6, bytes])

    def texture(self, set, binding, kind="sampler2d"):
        v = self.variable(kind, UNIFORM_CONSTANT)
        self.decor += self.words(71, [v, 34, set]) + self.words(71, [v, 33, binding])
        return v

    def sample(self, var, uv):
        return self.op(87, ("float", 4), var.load(), uv)

    def sample_level(self, var, uv, lod):
        return self.op(88, ("float", 4), var.load(), uv, 2, self.wrap(lod, "float"))

    def lookup(self, code, var, uv, *operands):
        """Any instruction that samples, with all of its operands."""
        return self.op(code, ("float", 4), var.load(), uv, *operands)

    def fitting(self, var, uv):
        """The level that a lookup takes, and the one that would fit."""
        self.capabilities.add(50)
        return self.op(105, ("float", 2), var.load(), uv)

    def levels(self, var):
        """How many there are."""
        self.capabilities.add(50)
        return self.op(106, "int", self.op(100, "image2d", var.load()))

    def fetch(self, var, xy, lod=0):
        image = self.op(100, "image2d", var.load())
        return self.op(95, ("float", 4), image, xy, 2, self.wrap(lod, "int"))

    def row(self, kind, set, binding):
        """A samplerBuffer, isamplerBuffer or usamplerBuffer."""
        self.capabilities.add(46)
        v = self.variable(("rows", kind), UNIFORM_CONSTANT)
        self.decor += self.words(71, [v, 34, set]) + self.words(71, [v, 33, binding])
        return v

    def fetch_texel(self, var, i):
        image = self.op(100, ("row", var.ty[1]), var.load())
        return self.op(95, (var.ty[1], 4), image, i)

    def texels(self, var):
        self.capabilities.add(50)
        return self.op(104, "int", self.op(100, ("row", var.ty[1]), var.load()))

    def finish(self):
        self.type(("float", 4))
        head = [0x07230203, 0x00010000, 0x0008000a, self.count + 1, 0]
        out = [w for c in sorted(self.capabilities) for w in self.words(17, [c])]
        out += self.words(11, [self.glsl, *text("GLSL.std.450")])
        out += self.words(14, [0, 1])
        out += self.words(15, [self.MODEL[self.stage], self.main, *text("main"), *self.io])
        if self.stage == "fragment": out += self.words(16, [self.main, 7])
        if self.stage == "compute": out += self.words(16, [self.main, 17, *self.local])
        out += self.words(3, [2, 450])
        out += self.decor + self.defs
        out += self.words(54, [self.void, self.main, 0, self.fn]) + self.words(248, [self.label])
        out += self.code + self.words(253, []) + self.words(56, [])
        return head + out


def header(shaders):
    lines = ["// made by shaders.py; do not edit"]
    for name, s in shaders.items():
        words = s.finish()
        lines.append(f"static const uint32_t {name}[{len(words)}] = {{")
        for i in range(0, len(words), 10):
            lines.append("    " + " ".join(f"0x{w:x}," for w in words[i:i + 10]))
        lines.append("};")
    return "\n".join(lines) + "\n"
