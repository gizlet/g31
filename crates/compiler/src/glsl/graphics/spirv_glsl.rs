//! Structured SPIR-V 1.0+ graphics frontend lowering to canonical GLSL ES 3.00
//! for `compile_translated` + `opt::optimize` + `emit::general::link_general`.
//!
//! Keeps zero external dependencies and reuses the entire general Bifrost v7
//! compiler backend (fast-opt, `GeneralLoop`, dual-issue scheduler, IDVS, `LD_VAR`
//! preload, and affine fullscreen-clear detection).
use super::{
    NO_ATTRIBUTE, Program, Result, SamplerKind, Stage, TexelClass, VERTEX_ID, emit, error,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
mod variants;

/// Location of the input that wants the number of the vertex, as a float. No
/// application can use it. It also stands in for the inputs of a shader that
/// has none, since the draw paths fetch at least one.
pub const VERTEX_INDEX: u32 = u32::MAX;

/// The descriptor set that stands for the push constants. They are read like
/// a uniform buffer with the binding 0.
pub const PUSH_SET: u32 = u32::MAX;

/// One combined `(image, sampler)` pair referenced by a linked Vulkan program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpirvSampler {
    pub img_set: u32,
    pub img_binding: u32,
    pub smp_set: u32,
    pub smp_binding: u32,
    pub has_sampler: bool,
    /// Fragment input slot from the InputAttachmentIndex decoration.
    pub input_attachment: Option<u32>,
    pub kind: SamplerKind,
    pub texels: TexelClass,
    pub name: String,
}

/// One uniform buffer slice to copy from a bound Vulkan descriptor buffer, or
/// from the push constants (`PUSH_SET`), into the linked `Program`'s flat
/// uniform word array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvUniformCopy {
    pub set: u32,
    pub binding: u32,
    pub src_word: u32,
    pub dst_word: u32,
    pub words: u32,
}

/// One texture-size uniform (`uvec3` at `dst_word`: `[width, height, depth_or_layers]`
/// stored as raw `u32` bits via `f32::from_bits`) for `OpImageQuerySizeLod` / `OpImageQuerySize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvTextureSize {
    pub img_set: u32,
    pub img_binding: u32,
    pub dst_word: u32,
    pub components: u8,
    /// The number of levels instead, for `OpImageQueryLevels`.
    pub levels: bool,
}

/// Linked Vulkan graphics program + reflected descriptor bindings.
#[derive(Debug)]
pub struct SpirvProgram {
    pub program: Program,
    /// Sampler descriptor mappings ordered by `Program::sampler_at(slot)`. The
    /// images behind them have only their size read.
    pub samplers: Vec<SpirvSampler>,
    /// Coalesced uniform word copies from Vulkan UBOs into `Program` uniform words.
    pub uniform_copies: Vec<SpirvUniformCopy>,
    /// Texture dimension uniforms (`[width, height, depth_or_layers]`) for `textureSize`.
    pub texture_sizes: Vec<SpirvTextureSize>,
    /// Vertex attribute `(location, hw_stream_index, components, is_int)` list.
    /// One of the locations may be `VERTEX_INDEX`.
    pub inputs: Vec<(u32, u8, u8, bool)>,
    /// Retain translated source for eligible guard variants and debug builds.
    pub vertex_glsl: String,
    pub fragment_glsl: String,
    variants: variants::Variants,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ScalarTy {
    Void,
    Bool,
    Int(u32, bool), // (bits, signed)
    Float(u32),
}

#[derive(Clone, Debug)]
enum Ty {
    Scalar(ScalarTy),
    Vec(u32, u32), // (elem_ty_id, count)
    Mat(u32, u32), // (col_ty_id, cols)
    Image { dim: u32, arrayed: bool, ms: bool },
    Subpass,
    Sampler,
    SampledImage(u32),
    Array { elem: u32, len: u32 },
    Struct(Vec<u32>),
    Pointer { pointee: u32 },
    Func,
}

#[derive(Clone, Debug)]
enum ConstVal {
    Bool(bool),
    Bits(u32),
    Composite(Vec<u32>),
    Null,
}

#[derive(Clone, Debug)]
struct GlobalVar {
    id: u32,
    pointee: u32,
    sc: u32,
    init: Option<u32>,
}

#[derive(Clone, Debug)]
struct Insn {
    op: u16,
    words: Vec<u32>,
}

#[derive(Clone, Debug)]
enum Term {
    Branch(u32),
    BranchCond(u32, u32, u32),
    Switch {
        selector: u32,
        default: u32,
        targets: Vec<(u32, u32)>,
    },
    Kill,
    Return,
    ReturnVal(u32),
    Unreachable,
}

#[derive(Clone, Debug)]
struct Block {
    label: u32,
    insns: Vec<Insn>,
    merge_sel: Option<u32>,
    merge_loop: Option<(u32, u32)>, // (merge, continue)
    term: Term,
}

#[derive(Clone, Debug)]
struct Function {
    id: u32,
    params: Vec<(u32, u32)>,              // (ty_id, id)
    locals: Vec<(u32, u32, Option<u32>)>, // (pointee_ty, id, init)
    blocks: Vec<Block>,
    block_idx: HashMap<u32, usize>,
    entry_label: u32,
    ret_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MatLayout {
    row_major: bool,
    stride: u32,
}

#[derive(Clone, Debug, Default)]
struct StructDecls {
    mat_structs: BTreeMap<(u32, u32), String>,
    user_structs: BTreeMap<u32, String>,
}

#[derive(Clone, Debug, Default)]
struct Decs {
    builtin: Option<u32>,
    location: Option<u32>,
    index: Option<u32>,
    input_attachment: Option<u32>,
    binding: Option<u32>,
    set: Option<u32>,
    flat: bool,
    /// The medium precision is enough.
    relaxed: bool,
    block: bool,
    array_stride: Option<u32>,
    member_offset: HashMap<u32, u32>,
    member_builtin: HashMap<u32, u32>,
    member_matrix_stride: HashMap<u32, u32>,
    member_row_major: HashSet<u32>,
}

struct SpvModule {
    stage: Stage,
    glsl450: Option<u32>,
    entry_id: u32,
    depth_unchanged_entries: HashSet<u32>,
    types: HashMap<u32, Ty>,
    consts: HashMap<u32, (u32, ConstVal)>, // id -> (ty_id, val)
    globals: Vec<GlobalVar>,
    global_by_id: HashMap<u32, usize>,
    funcs: HashMap<u32, Function>,
    decs: HashMap<u32, Decs>,
    /// First id that the module does not use.
    next_id: u32,
}

/// One component of a constant expression, with 0 and 1 for booleans.
fn constant_op(op: u32, x: &[u32]) -> Option<u32> {
    let signed = |v: u32| v as i32;
    Some(match (op, x) {
        // OpUConvert, OpSConvert and OpBitcast between types of 32 bits.
        (113 | 114 | 124, &[a]) => a,
        (126, &[a]) => a.wrapping_neg(),
        (168, &[a]) => u32::from(a == 0),
        (200, &[a]) => !a,
        (128, &[a, b]) => a.wrapping_add(b),
        (130, &[a, b]) => a.wrapping_sub(b),
        (132, &[a, b]) => a.wrapping_mul(b),
        // The results of a division by zero and of long shifts are undefined.
        (134, &[a, b]) => a.checked_div(b).unwrap_or(0),
        (135, &[a, b]) => signed(a).checked_div(signed(b)).unwrap_or(0) as u32,
        (137, &[a, b]) => a.checked_rem(b).unwrap_or(0),
        (138, &[a, b]) => signed(a).checked_rem(signed(b)).unwrap_or(0) as u32,
        (139, &[a, b]) => match signed(a).checked_rem(signed(b)).unwrap_or(0) {
            r if r != 0 && (r ^ signed(b)) < 0 => (r + signed(b)) as u32,
            r => r as u32,
        },
        (194, &[a, b]) => a.checked_shr(b).unwrap_or(0),
        (195, &[a, b]) => (signed(a) >> b.min(31)) as u32,
        (196, &[a, b]) => a.checked_shl(b).unwrap_or(0),
        (166 | 197, &[a, b]) => a | b,
        (165 | 198, &[a, b]) => a ^ b,
        (167 | 199, &[a, b]) => a & b,
        (169, &[c, a, b]) => {
            if c != 0 {
                a
            } else {
                b
            }
        }
        (164 | 170, &[a, b]) => u32::from(a == b),
        (171, &[a, b]) => u32::from(a != b),
        (172, &[a, b]) => u32::from(a > b),
        (173, &[a, b]) => u32::from(signed(a) > signed(b)),
        (174, &[a, b]) => u32::from(a >= b),
        (175, &[a, b]) => u32::from(signed(a) >= signed(b)),
        (176, &[a, b]) => u32::from(a < b),
        (177, &[a, b]) => u32::from(signed(a) < signed(b)),
        (178, &[a, b]) => u32::from(a <= b),
        (179, &[a, b]) => u32::from(signed(a) <= signed(b)),
        _ => return None,
    })
}

fn read_str(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (wi, &w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), wi + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

fn fmt_f32(v: f32) -> String {
    if !v.is_finite() {
        return format!("uintBitsToFloat({}u)", v.to_bits());
    }
    if v == 0.0 {
        return if v.is_sign_negative() {
            "(-0.0)".to_string()
        } else {
            "0.0".to_string()
        };
    }
    // Use lossless decimal round-trip formatting and ensure a decimal point or exponent.
    let s = format!("{v:?}");
    let mut out = if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    };
    if v.is_sign_negative() {
        out = format!("({out})");
    }
    out
}

fn fmt_i32(v: i32) -> String {
    if v == i32::MIN {
        "(-2147483647 - 1)".to_string()
    } else if v < 0 {
        format!("({v})")
    } else {
        format!("{v}")
    }
}

fn parse_spv(stage: Stage, words: &[u32], entry_name: &str) -> Result<SpvModule> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err(error(1, "invalid SPIR-V header"));
    }
    let want_model = match stage {
        Stage::Vertex => 0u32,
        Stage::Fragment => 4u32,
        Stage::Compute => 5u32,
    };
    let mut m = SpvModule {
        stage,
        glsl450: None,
        entry_id: 0,
        depth_unchanged_entries: HashSet::new(),
        types: HashMap::new(),
        consts: HashMap::new(),
        globals: Vec::new(),
        global_by_id: HashMap::new(),
        funcs: HashMap::new(),
        decs: HashMap::new(),
        next_id: words[3],
    };
    let mut cur_fn: Option<Function> = None;
    let mut cur_blk: Option<Block> = None;
    let mut i = 5usize;
    while i < words.len() {
        let head = words[i];
        let wc = (head >> 16) as usize;
        let op = (head & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(error(i, "truncated SPIR-V instruction"));
        }
        let a = &words[i + 1..i + wc];
        match op {
            11 if a.len() >= 2 => {
                // OpExtInstImport
                let (name, _) = read_str(&a[1..]);
                if name == "GLSL.std.450" {
                    m.glsl450 = Some(a[0]);
                }
            }
            15 if a.len() >= 3 => {
                // OpEntryPoint
                let (name, _) = read_str(&a[2..]);
                if a[0] == want_model && name == entry_name {
                    m.entry_id = a[1];
                }
            }
            16 if a.len() >= 2 => {
                // OpExecutionMode: DepthUnchanged = 16
                if a[1] == 16 {
                    m.depth_unchanged_entries.insert(a[0]);
                }
            }
            71 if a.len() >= 2 => {
                // OpDecorate
                let d = m.decs.entry(a[0]).or_default();
                match a[1] {
                    0 => d.relaxed = true,
                    2 => d.block = true,
                    6 if a.len() >= 3 => d.array_stride = Some(a[2]),
                    11 if a.len() >= 3 => d.builtin = Some(a[2]),
                    14 => d.flat = true,
                    30 if a.len() >= 3 => d.location = Some(a[2]),
                    32 if a.len() >= 3 => d.index = Some(a[2]),
                    33 if a.len() >= 3 => d.binding = Some(a[2]),
                    34 if a.len() >= 3 => d.set = Some(a[2]),
                    43 if a.len() == 3 => d.input_attachment = Some(a[2]),
                    _ => {}
                }
            }
            72 if a.len() >= 3 => {
                // OpMemberDecorate
                let d = m.decs.entry(a[0]).or_default();
                match a[2] {
                    4 => {
                        d.member_row_major.insert(a[1]);
                    }
                    5 => {
                        d.member_row_major.remove(&a[1]);
                    }
                    7 if a.len() >= 4 => {
                        d.member_matrix_stride.insert(a[1], a[3]);
                    }
                    11 if a.len() >= 4 => {
                        d.member_builtin.insert(a[1], a[3]);
                    }
                    35 if a.len() >= 4 => {
                        d.member_offset.insert(a[1], a[3]);
                    }
                    _ => {}
                }
            }
            19 if a.len() == 1 => {
                m.types.insert(a[0], Ty::Scalar(ScalarTy::Void));
            }
            20 if a.len() == 1 => {
                m.types.insert(a[0], Ty::Scalar(ScalarTy::Bool));
            }
            21 if a.len() == 3 => {
                m.types
                    .insert(a[0], Ty::Scalar(ScalarTy::Int(a[1], a[2] != 0)));
            }
            22 if a.len() == 2 => {
                m.types.insert(a[0], Ty::Scalar(ScalarTy::Float(a[1])));
            }
            23 if a.len() == 3 => {
                m.types.insert(a[0], Ty::Vec(a[1], a[2]));
            }
            24 if a.len() == 3 => {
                m.types.insert(a[0], Ty::Mat(a[1], a[2]));
            }
            // SubpassData is an opaque input attachment, never a general sampled image.
            25 if a.len() >= 8 && a[2] == 6 => {
                if m.stage != Stage::Fragment
                    || !matches!(m.types.get(&a[1]), Some(Ty::Scalar(ScalarTy::Float(32))))
                    || a[3..] != [0, 0, 0, 2, 0]
                {
                    return Err(error(i, "unsupported SPIR-V input attachment type"));
                }
                m.types.insert(a[0], Ty::Subpass);
            }
            25 if a.len() >= 8 => {
                m.types.insert(
                    a[0],
                    Ty::Image {
                        dim: a[2],
                        arrayed: a[4] != 0,
                        ms: a[5] != 0,
                    },
                );
            }
            26 if a.len() == 1 => {
                m.types.insert(a[0], Ty::Sampler);
            }
            27 if a.len() == 2 => {
                m.types.insert(a[0], Ty::SampledImage(a[1]));
            }
            28 if a.len() == 3 => {
                let len = match m.consts.get(&a[2]) {
                    Some((_, ConstVal::Bits(v))) => *v,
                    _ => return Err(error(i, "non-constant SPIR-V array length")),
                };
                m.types.insert(a[0], Ty::Array { elem: a[1], len });
            }
            30 if !a.is_empty() => {
                m.types.insert(a[0], Ty::Struct(a[1..].to_vec()));
            }
            32 if a.len() == 3 => {
                m.types.insert(a[0], Ty::Pointer { pointee: a[2] });
            }
            33 if a.len() >= 2 => {
                m.types.insert(a[0], Ty::Func);
            }
            1 if a.len() == 2 => {
                // OpUndef -> zero-initialized value of its type
                m.consts.insert(a[1], (a[0], ConstVal::Null));
            }
            41 | 48 if a.len() == 2 => {
                // OpConstantTrue / OpSpecConstantTrue
                m.consts.insert(a[1], (a[0], ConstVal::Bool(true)));
            }
            42 | 49 if a.len() == 2 => {
                // OpConstantFalse / OpSpecConstantFalse
                m.consts.insert(a[1], (a[0], ConstVal::Bool(false)));
            }
            43 | 50 if a.len() == 3 => {
                // OpConstant / OpSpecConstant
                m.consts.insert(a[1], (a[0], ConstVal::Bits(a[2])));
            }
            44 | 51 if a.len() >= 2 => {
                // OpConstantComposite / OpSpecConstantComposite
                m.consts
                    .insert(a[1], (a[0], ConstVal::Composite(a[2..].to_vec())));
            }
            46 if a.len() == 2 => {
                m.consts.insert(a[1], (a[0], ConstVal::Null));
            }
            52 if a.len() >= 3 && cur_fn.is_none() => {
                // OpSpecConstantOp
                let value = m
                    .computed_constant(a[0], a[2], &a[3..])
                    .ok_or_else(|| error(i, "unsupported SPIR-V constant expression"))?;
                m.consts.insert(a[1], (a[0], value));
            }
            59 if a.len() >= 3 => {
                // OpVariable
                let pointee = match m.types.get(&a[0]) {
                    Some(Ty::Pointer { pointee, .. }) => *pointee,
                    _ => return Err(error(i, "OpVariable with non-pointer type")),
                };
                let sc = a[2];
                let init = a.get(3).copied();
                if let Some(f) = cur_fn.as_mut() {
                    if sc != 7 {
                        return Err(error(i, "non-function OpVariable inside function"));
                    }
                    f.locals.push((pointee, a[1], init));
                } else {
                    let idx = m.globals.len();
                    m.globals.push(GlobalVar {
                        id: a[1],
                        pointee,
                        sc,
                        init,
                    });
                    m.global_by_id.insert(a[1], idx);
                }
            }
            54 if a.len() == 4 => {
                // OpFunction
                if cur_fn.is_some() {
                    return Err(error(i, "nested OpFunction"));
                }
                cur_fn = Some(Function {
                    id: a[1],
                    params: Vec::new(),
                    locals: Vec::new(),
                    blocks: Vec::new(),
                    block_idx: HashMap::new(),
                    entry_label: 0,
                    ret_count: 0,
                });
            }
            55 if a.len() == 2 => {
                if let Some(f) = cur_fn.as_mut() {
                    f.params.push((a[0], a[1]));
                }
            }
            56 => {
                // OpFunctionEnd
                if cur_blk.is_some() {
                    return Err(error(i, "unterminated SPIR-V block"));
                }
                let f = cur_fn
                    .take()
                    .ok_or_else(|| error(i, "stray OpFunctionEnd"))?;
                m.funcs.insert(f.id, f);
            }
            248 if a.len() == 1 => {
                // OpLabel
                if cur_blk.is_some() {
                    return Err(error(i, "missing block terminator before OpLabel"));
                }
                if let Some(f) = cur_fn.as_mut()
                    && f.entry_label == 0
                {
                    f.entry_label = a[0];
                }
                cur_blk = Some(Block {
                    label: a[0],
                    insns: Vec::new(),
                    merge_sel: None,
                    merge_loop: None,
                    term: Term::Unreachable,
                });
            }
            246 if a.len() >= 3 => {
                // OpLoopMerge
                if let Some(b) = cur_blk.as_mut() {
                    b.merge_loop = Some((a[0], a[1]));
                }
            }
            247 if a.len() >= 2 => {
                // OpSelectionMerge
                if let Some(b) = cur_blk.as_mut() {
                    b.merge_sel = Some(a[0]);
                }
            }
            249 | 250 | 251 | 252 | 253 | 254 | 255 | 4416 => {
                let mut b = cur_blk
                    .take()
                    .ok_or_else(|| error(i, "terminator outside block"))?;
                let f = cur_fn
                    .as_mut()
                    .ok_or_else(|| error(i, "terminator outside function"))?;
                b.term = match op {
                    249 if a.len() == 1 => Term::Branch(a[0]),
                    250 if a.len() >= 3 => Term::BranchCond(a[0], a[1], a[2]),
                    251 if a.len() >= 2 && (a.len() - 2).is_multiple_of(2) => {
                        let mut targets = Vec::with_capacity((a.len() - 2) / 2);
                        for &[lit, tgt] in a[2..].as_chunks::<2>().0 {
                            targets.push((lit, tgt));
                        }
                        Term::Switch {
                            selector: a[0],
                            default: a[1],
                            targets,
                        }
                    }
                    252 | 4416 => Term::Kill,
                    253 => {
                        f.ret_count += 1;
                        Term::Return
                    }
                    254 if a.len() == 1 => {
                        f.ret_count += 1;
                        Term::ReturnVal(a[0])
                    }
                    255 => Term::Unreachable,
                    _ => return Err(error(i, "malformed terminator")),
                };
                let idx = f.blocks.len();
                f.block_idx.insert(b.label, idx);
                f.blocks.push(b);
            }
            // Ignored debug/header/annotation instructions.
            0 | 2..=8 | 10 | 14 | 17 | 18 | 73 | 74 | 75 | 317 | 318 | 330 | 331 => {}
            _ => {
                if let Some(b) = cur_blk.as_mut() {
                    b.insns.push(Insn {
                        op,
                        words: a.to_vec(),
                    });
                }
            }
        }
        i += wc;
    }
    if m.entry_id == 0 || !m.funcs.contains_key(&m.entry_id) {
        return Err(error(1, "SPIR-V entry point not found"));
    }
    Ok(m)
}

impl SpvModule {
    fn dec(&self, id: u32) -> Option<&Decs> {
        self.decs.get(&id)
    }

    fn is_depth_unchanged(&self) -> bool {
        self.depth_unchanged_entries.contains(&self.entry_id)
    }

    fn is_frag_coord_var(&self, id: u32) -> bool {
        self.global_by_id.get(&id).is_some_and(|&gi| {
            self.globals[gi].sc == 1 && self.dec(id).is_some_and(|d| d.builtin == Some(15))
        })
    }

    fn member_mat_layout(&self, struct_ty: u32, fi: u32) -> Option<MatLayout> {
        let d = self.dec(struct_ty)?;
        let row_major = d.member_row_major.contains(&fi);
        let stride = d.member_matrix_stride.get(&fi).copied();
        if row_major || stride.is_some() {
            Some(MatLayout {
                row_major,
                stride: stride.unwrap_or(16),
            })
        } else {
            None
        }
    }

    fn mat_dims(&self, ty_id: u32) -> Option<(u32, u32)> {
        let Some(Ty::Mat(ct, cols)) = self.types.get(&ty_id) else {
            return None;
        };
        let Some(Ty::Vec(_, rows)) = self.types.get(ct) else {
            return None;
        };
        Some((*cols, *rows))
    }

    fn is_non_square_mat(&self, ty_id: u32) -> bool {
        self.mat_dims(ty_id).is_some_and(|(c, r)| c != r)
    }

    /// Type of the components of a scalar or a vector of 32 bits or booleans.
    fn lane_type(&self, ty_id: u32) -> Option<(u32, ScalarTy)> {
        match *self.types.get(&ty_id)? {
            Ty::Vec(elem, _) => self.lane_type(elem),
            Ty::Scalar(t @ (ScalarTy::Bool | ScalarTy::Int(32, _) | ScalarTy::Float(32))) => {
                Some((ty_id, t))
            }
            _ => None,
        }
    }

    fn const_lanes(&self, id: u32) -> Option<Vec<u32>> {
        let (ty_id, value) = self.consts.get(&id)?;
        self.lane_type(*ty_id)?;
        Some(match value {
            ConstVal::Bool(b) => vec![u32::from(*b)],
            ConstVal::Bits(v) => vec![*v],
            ConstVal::Null => vec![0; self.vec_len(*ty_id) as usize],
            ConstVal::Composite(parts) => {
                let mut lanes = Vec::new();
                for &part in parts {
                    lanes.extend(self.const_lanes(part)?);
                }
                lanes
            }
        })
    }

    /// Value of an OpSpecConstantOp of type `ty_id`.
    fn computed_constant(&mut self, ty_id: u32, op: u32, args: &[u32]) -> Option<ConstVal> {
        if let (81, [whole, path @ ..]) = (op, args) {
            // OpCompositeExtract, also from arrays and structures.
            let mut value = self.consts.get(whole)?.1.clone();
            for &at in path {
                value = match value {
                    ConstVal::Composite(parts) => {
                        self.consts.get(parts.get(at as usize)?)?.1.clone()
                    }
                    ConstVal::Null => ConstVal::Null,
                    _ => return None,
                };
            }
            return Some(value);
        }
        let (elem, kind) = self.lane_type(ty_id)?;
        let count = self.vec_len(ty_id) as usize;
        let lanes = match (op, args) {
            // OpVectorShuffle; an index of all ones has no value.
            (79, [a, b, picks @ ..]) => {
                let mut all = self.const_lanes(*a)?;
                all.extend(self.const_lanes(*b)?);
                picks
                    .iter()
                    .map(|&at| all.get(at as usize).copied().unwrap_or(0))
                    .collect()
            }
            // OpCompositeInsert
            (82, [part, whole, at]) => {
                let mut all = self.const_lanes(*whole)?;
                *all.get_mut(*at as usize)? = *self.const_lanes(*part)?.first()?;
                all
            }
            _ => {
                let inputs = args
                    .iter()
                    .map(|&id| self.const_lanes(id))
                    .collect::<Option<Vec<_>>>()?;
                (0..count)
                    .map(|lane| {
                        let x: Option<Vec<u32>> = inputs
                            .iter()
                            .map(|v| v.get(lane).or(v.first().filter(|_| v.len() == 1)).copied())
                            .collect();
                        constant_op(op, &x?)
                    })
                    .collect::<Option<Vec<_>>>()?
            }
        };
        if lanes.len() != count {
            return None;
        }
        let single = |v: u32| match kind {
            ScalarTy::Bool => ConstVal::Bool(v != 0),
            _ => ConstVal::Bits(v),
        };
        if elem == ty_id {
            return Some(single(lanes[0]));
        }
        let first = self.next_id;
        self.next_id = first.checked_add(count as u32)?;
        for (id, &v) in (first..).zip(&lanes) {
            self.consts.insert(id, (elem, single(v)));
        }
        Some(ConstVal::Composite((first..self.next_id).collect()))
    }

    fn const_u32(&self, id: u32) -> Option<u32> {
        match self.consts.get(&id)? {
            (_, ConstVal::Bits(v)) => Some(*v),
            _ => None,
        }
    }

    fn type_size_bytes(&self, ty_id: u32) -> Result<u32> {
        self.type_size_bytes_with_mat(ty_id, None)
    }

    fn type_size_bytes_with_mat(&self, ty_id: u32, mat_layout: Option<MatLayout>) -> Result<u32> {
        match self.types.get(&ty_id) {
            Some(Ty::Scalar(ScalarTy::Int(32, _) | ScalarTy::Float(32) | ScalarTy::Bool)) => Ok(4),
            Some(Ty::Vec(_, n)) => Ok(4 * *n),
            Some(Ty::Mat(col, c)) => {
                let rows = match self.types.get(col) {
                    Some(Ty::Vec(_, r)) => *r,
                    _ => return Err(error(1, "unsupported SPIR-V matrix column type")),
                };
                if let Some(ml) = mat_layout {
                    let count = if ml.row_major { rows } else { *c };
                    Ok(ml.stride.saturating_mul(count))
                } else {
                    let cs = self.type_size_bytes(*col)?;
                    Ok(cs.next_multiple_of(16) * *c)
                }
            }
            Some(Ty::Array { elem, len }) => {
                let stride = self.dec(ty_id).and_then(|d| d.array_stride).unwrap_or(
                    self.type_size_bytes_with_mat(*elem, mat_layout)?
                        .next_multiple_of(16),
                );
                Ok(stride.saturating_mul(*len))
            }
            Some(Ty::Struct(fields)) => {
                let mut end = 0u32;
                let mut cursor = 0u32;
                for (fi, &ft) in fields.iter().enumerate() {
                    let off = self
                        .dec(ty_id)
                        .and_then(|d| d.member_offset.get(&(fi as u32)).copied())
                        .unwrap_or(cursor);
                    let ml = self.member_mat_layout(ty_id, fi as u32);
                    let sz = self.type_size_bytes_with_mat(ft, ml)?;
                    end = end.max(off + sz);
                    cursor = off + sz;
                }
                Ok(end)
            }
            _ => Err(error(1, "unsupported SPIR-V uniform type size")),
        }
    }

    fn glsl_type(&self, ty_id: u32, structs: &mut StructDecls) -> Result<String> {
        match self.types.get(&ty_id) {
            Some(Ty::Scalar(ScalarTy::Void)) => Ok("void".into()),
            Some(Ty::Scalar(ScalarTy::Bool)) => Ok("bool".into()),
            Some(Ty::Scalar(ScalarTy::Int(32, true))) => Ok("int".into()),
            Some(Ty::Scalar(ScalarTy::Int(32, false))) => Ok("uint".into()),
            Some(Ty::Scalar(ScalarTy::Float(32))) => Ok("float".into()),
            Some(Ty::Vec(et, n)) => {
                let prefix = match self.types.get(et) {
                    Some(Ty::Scalar(ScalarTy::Float(32))) => "",
                    Some(Ty::Scalar(ScalarTy::Int(32, true))) => "i",
                    Some(Ty::Scalar(ScalarTy::Int(32, false))) => "u",
                    Some(Ty::Scalar(ScalarTy::Bool)) => "b",
                    _ => return Err(error(1, "unsupported vector element type")),
                };
                Ok(format!("{prefix}vec{n}"))
            }
            Some(Ty::Mat(ct, cols)) => {
                let rows = match self.types.get(ct) {
                    Some(Ty::Vec(_, n)) => *n,
                    _ => return Err(error(1, "unsupported matrix column type")),
                };
                if rows == *cols {
                    Ok(format!("mat{cols}"))
                } else {
                    let name = format!("_M{cols}x{rows}");
                    structs.mat_structs.entry((*cols, rows)).or_insert_with(|| {
                        let mut body = format!("struct {name} {{\n");
                        for c in 0..*cols {
                            let _ = writeln!(body, "    vec{rows} _c{c};");
                        }
                        body.push_str("};\n");
                        body
                    });
                    Ok(name)
                }
            }
            Some(Ty::Struct(fields)) => {
                let name = format!("_S{ty_id}");
                if !structs.user_structs.contains_key(&ty_id) {
                    structs.user_structs.insert(ty_id, String::new());
                    let mut body = format!("struct {name} {{\n");
                    for (fi, &ft) in fields.iter().enumerate() {
                        let decl = self.glsl_var_decl(ft, &format!("_m{fi}"), structs)?;
                        let _ = writeln!(body, "    {decl};");
                    }
                    body.push_str("};\n");
                    structs.user_structs.insert(ty_id, body);
                }
                Ok(name)
            }
            Some(Ty::Array { .. }) => Err(error(1, "array type requires declarator")),
            _ => Err(error(1, "unsupported SPIR-V type in GLSL")),
        }
    }

    fn glsl_var_decl(&self, ty_id: u32, name: &str, structs: &mut StructDecls) -> Result<String> {
        if let Some(Ty::Array { elem, len }) = self.types.get(&ty_id) {
            let base = self.glsl_type(*elem, structs)?;
            Ok(format!("{base} {name}[{len}]"))
        } else {
            let base = self.glsl_type(ty_id, structs)?;
            Ok(format!("{base} {name}"))
        }
    }

    fn const_expr(&self, id: u32, structs: &mut StructDecls) -> Result<String> {
        let (ty_id, val) = self
            .consts
            .get(&id)
            .ok_or_else(|| error(1, "missing SPIR-V constant"))?;
        match val {
            ConstVal::Bool(b) => Ok(if *b { "true" } else { "false" }.into()),
            ConstVal::Bits(bits) => match self.types.get(ty_id) {
                Some(Ty::Scalar(ScalarTy::Float(32))) => Ok(fmt_f32(f32::from_bits(*bits))),
                Some(Ty::Scalar(ScalarTy::Int(32, true))) => Ok(fmt_i32(*bits as i32)),
                Some(Ty::Scalar(ScalarTy::Int(32, false))) => Ok(format!("{bits}u")),
                _ => Err(error(1, "unsupported scalar constant type")),
            },
            ConstVal::Composite(elems) => {
                let mut parts = Vec::with_capacity(elems.len());
                for &e in elems {
                    parts.push(self.const_expr(e, structs)?);
                }
                if let Some(Ty::Array { elem, len }) = self.types.get(ty_id) {
                    let et = self.glsl_type(*elem, structs)?;
                    Ok(format!("{et}[{len}]({})", parts.join(", ")))
                } else {
                    let t = self.glsl_type(*ty_id, structs)?;
                    Ok(format!("{t}({})", parts.join(", ")))
                }
            }
            ConstVal::Null => self.zero_expr(*ty_id, structs),
        }
    }

    fn zero_expr(&self, ty_id: u32, structs: &mut StructDecls) -> Result<String> {
        match self.types.get(&ty_id) {
            Some(Ty::Scalar(ScalarTy::Bool)) => Ok("false".into()),
            Some(Ty::Scalar(ScalarTy::Int(32, true))) => Ok("0".into()),
            Some(Ty::Scalar(ScalarTy::Int(32, false))) => Ok("0u".into()),
            Some(Ty::Scalar(ScalarTy::Float(32))) => Ok("0.0".into()),
            Some(Ty::Vec(et, n)) => {
                let z = self.zero_expr(*et, structs)?;
                let t = self.glsl_type(ty_id, structs)?;
                Ok(format!("{t}({})", vec![z; *n as usize].join(", ")))
            }
            Some(Ty::Mat(ct, cols)) => {
                let z = self.zero_expr(*ct, structs)?;
                let t = self.glsl_type(ty_id, structs)?;
                Ok(format!("{t}({})", vec![z; *cols as usize].join(", ")))
            }
            Some(Ty::Struct(fields)) => {
                let t = self.glsl_type(ty_id, structs)?;
                let mut parts = Vec::with_capacity(fields.len());
                for &ft in fields {
                    parts.push(self.zero_expr(ft, structs)?);
                }
                Ok(format!("{t}({})", parts.join(", ")))
            }
            Some(Ty::Array { elem, len }) => {
                let et = self.glsl_type(*elem, structs)?;
                let z = self.zero_expr(*elem, structs)?;
                Ok(format!(
                    "{et}[{len}]({})",
                    vec![z; *len as usize].join(", ")
                ))
            }
            _ => Err(error(1, "unsupported zero constant type")),
        }
    }

    fn is_per_vertex(&self, ty_id: u32) -> bool {
        matches!(self.types.get(&ty_id), Some(Ty::Struct(_)))
            && self
                .dec(ty_id)
                .is_some_and(|d| !d.member_builtin.is_empty())
    }

    fn is_int_or_ivec(&self, ty_id: u32) -> Option<bool> {
        match self.types.get(&ty_id) {
            Some(Ty::Scalar(ScalarTy::Int(32, s))) => Some(*s),
            Some(Ty::Vec(et, _)) => match self.types.get(et) {
                Some(Ty::Scalar(ScalarTy::Int(32, s))) => Some(*s),
                _ => None,
            },
            _ => None,
        }
    }

    /// What lookups with such a result give.
    fn texels(&self, ty_id: u32) -> TexelClass {
        match self.is_int_or_ivec(ty_id) {
            None => TexelClass::Float,
            Some(true) => TexelClass::Sint,
            Some(false) => TexelClass::Uint,
        }
    }

    fn vec_len(&self, ty_id: u32) -> u32 {
        match self.types.get(&ty_id) {
            Some(Ty::Vec(_, n)) => *n,
            _ => 1,
        }
    }

    fn subpass_coord(&self, id: u32) -> bool {
        let Some((ty, value)) = self.consts.get(&id) else {
            return false;
        };
        self.is_int_or_ivec(*ty).is_some()
            && self.vec_len(*ty) == 2
            && match value {
                ConstVal::Null => true,
                ConstVal::Composite(parts) => {
                    parts.len() == 2
                        && parts.iter().all(|part| {
                            matches!(
                                self.consts.get(part),
                                Some((_, ConstVal::Null | ConstVal::Bits(0)))
                            )
                        })
                }
                _ => false,
            }
    }

    fn image_kind(&self, ty_id: u32) -> Result<SamplerKind> {
        match self.types.get(&ty_id) {
            Some(Ty::Image {
                dim: 1,
                arrayed: false,
                ms: false,
            }) => Ok(SamplerKind::Tex2D),
            Some(Ty::Image {
                dim: 1,
                arrayed: true,
                ms: false,
            }) => Ok(SamplerKind::Tex2DArray),
            Some(Ty::Image {
                dim: 2,
                arrayed: false,
                ms: false,
            }) => Ok(SamplerKind::Tex3D),
            Some(Ty::Image {
                dim: 3,
                arrayed: false,
                ms: false,
            }) => Ok(SamplerKind::Cube),
            Some(Ty::Image {
                dim: 5,
                arrayed: false,
                ms: false,
            }) => Ok(SamplerKind::Buffer),
            _ => Err(error(1, "unsupported SPIR-V image dimension")),
        }
    }
}

#[derive(Clone, Debug)]
struct UboPlan {
    set: u32,
    binding: u32,
    total_vec4: u32,
    /// When the UBO is a single `mat4[N]` (or `matN[N]`) at offset 0.
    mat_array: Option<(u32, u32)>,
    /// True when small enough (`<= 12` vec4s) and only indexed statically.
    use_push: bool,
    /// Static `vec4` slots actually read (when `use_push`).
    push_slots: BTreeSet<u32>,
}

#[derive(Clone, Copy, Debug)]
struct InputAttachment {
    set: u32,
    binding: u32,
    index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SampleSource {
    Sampler(u32, u32),
    Fetch,
    Input(u32),
}

#[derive(Clone, Debug)]
enum Addr {
    Input(InputAttachment),
    Expr(String, u32), // (lvalue expr, pointee_ty_id)
    NonSquareDynCol {
        base: String,
        col_ty: u32,
        cols: u32,
        idx_expr: String,
        lane: Option<(String, u32)>,
    },
    Ubo {
        var_id: u32,
        pointee_ty: u32,
        base_bytes: u32,
        dyn_vec4: Vec<String>,
        mat_layout: Option<MatLayout>,
        vec_stride: u32,
    },
    ImageVar {
        set: u32,
        binding: u32,
        kind: SamplerKind,
    },
    SampledImageVar {
        set: u32,
        binding: u32,
        kind: SamplerKind,
    },
    SamplerVar {
        set: u32,
        binding: u32,
    },
    PerVertex(u32),
}

#[derive(Clone, Debug)]
#[allow(clippy::enum_variant_names)]
enum Val {
    Input(InputAttachment),
    Expr(String, u32), // (rvalue expr, ty_id)
    UboVal {
        var_id: u32,
        ty_id: u32,
        base_bytes: u32,
        dyn_vec4: Vec<String>,
        mat_layout: Option<MatLayout>,
        vec_stride: u32,
    },
    Addr(Addr),
    Sampled {
        img_set: u32,
        img_binding: u32,
        smp_set: u32,
        smp_binding: u32,
        kind: SamplerKind,
    },
    Image {
        set: u32,
        binding: u32,
        kind: SamplerKind,
    },
    Sampler {
        set: u32,
        binding: u32,
    },
}

/// Bits of the mask in front of the optional operands of an image instruction.
const BIAS: u32 = 0x1;
const LOD: u32 = 0x2;
const GRAD: u32 = 0x4;
const CONST_OFFSET: u32 = 0x8;
const OFFSET: u32 = 0x10;
/// How an integer of the image extends to that of the result. All have 32 bits.
const EXTENDS: u32 = 0x3000;

/// These operands, which come in the order of their bits.
struct ImageOperands<'a> {
    mask: u32,
    rest: &'a [u32],
}
impl<'a> ImageOperands<'a> {
    fn new(words: &'a [u32]) -> Self {
        let (mask, rest) = words.split_first().unwrap_or((&0, &[]));
        Self {
            mask: mask & !EXTENDS,
            rest,
        }
    }
    /// The ids that belong to `bit`, if it is there.
    fn many(&mut self, bit: u32) -> Result<Option<&'a [u32]>> {
        if self.mask & bit == 0 {
            return Ok(None);
        }
        self.mask &= !bit;
        let count = if bit == GRAD { 2 } else { 1 };
        let missing = || error(1, "missing SPIR-V image operand");
        let (ids, rest) = self.rest.split_at_checked(count).ok_or_else(missing)?;
        self.rest = rest;
        Ok(Some(ids))
    }
    fn one(&mut self, bit: u32) -> Result<Option<u32>> {
        Ok(self.many(bit)?.map(|ids| ids[0]))
    }
    /// Fail if `what` has more than what has been asked for.
    fn end(self, what: &'static str) -> Result<()> {
        match self.mask == 0 && self.rest.is_empty() {
            true => Ok(()),
            false => Err(error(
                1,
                match what {
                    "OpImageFetch" => "unsupported operands of OpImageFetch",
                    _ => "unsupported operands of a texture lookup",
                },
            )),
        }
    }
}

struct Emitter<'a> {
    m: &'a SpvModule,
    structs: StructDecls,
    ubo_plans: BTreeMap<u32, UboPlan>, // global var_id -> plan
    samplers: Vec<SpirvSampler>,
    /// The images with the kinds of those whose size is read.
    tex_sizes: BTreeMap<(u32, u32), SamplerKind>,
    /// The same for the number of their levels.
    tex_levels: BTreeMap<(u32, u32), SamplerKind>,
    next_call_id: u32,
    next_tmp: u32,
    next_id: u32,
    body: String,
    local_decls: String,
}

/// The GLSL type of a sampler.
fn sampler_type(kind: SamplerKind, texels: TexelClass) -> String {
    let sign = match texels {
        TexelClass::Float => "",
        TexelClass::Sint => "i",
        TexelClass::Uint => "u",
    };
    let name = match kind {
        SamplerKind::Tex2D => "sampler2D",
        SamplerKind::Tex2DArray => "sampler2DArray",
        SamplerKind::Cube => "samplerCube",
        SamplerKind::Tex3D => "sampler3D",
        SamplerKind::Tex2DShadow => "sampler2DShadow",
        SamplerKind::Tex2DArrayShadow => "sampler2DArrayShadow",
        SamplerKind::CubeShadow => "samplerCubeShadow",
        SamplerKind::Tex2DMS => "sampler2DMS",
        SamplerKind::Buffer => "samplerBuffer",
    };
    format!("{sign}{name}")
}

const COMP_CHARS: [char; 4] = ['x', 'y', 'z', 'w'];

impl<'a> Emitter<'a> {
    fn new(m: &'a SpvModule) -> Result<Self> {
        let mut ubo_plans = BTreeMap::new();
        // Scan all functions to detect dynamic indexing into each UBO.
        let mut ubo_dynamic: HashSet<u32> = HashSet::new();
        for g in &m.globals {
            // Uniform buffers and push constants.
            if matches!(g.sc, 2 | 9) {
                let d = m.dec(g.id).cloned().unwrap_or_default();
                let (set, binding) = if g.sc == 9 {
                    (PUSH_SET, 0)
                } else {
                    (d.set.unwrap_or(0), d.binding.unwrap_or(0))
                };
                let bytes = m.type_size_bytes(g.pointee)?;
                let total_vec4 = bytes.div_ceil(16).max(1);
                let mut inner = g.pointee;
                let mut inner_mat_layout: Option<MatLayout> = None;
                while let Some(Ty::Struct(fields)) = m.types.get(&inner)
                    && fields.len() == 1
                    && m.dec(inner)
                        .and_then(|dd| dd.member_offset.get(&0).copied())
                        .unwrap_or(0)
                        == 0
                {
                    if let Some(ml) = m.member_mat_layout(inner, 0) {
                        inner_mat_layout = Some(ml);
                    }
                    inner = fields[0];
                }
                let mat_array = if let Some(&Ty::Array { elem, len }) = m.types.get(&inner)
                    && let Some(&Ty::Mat(ct, cols)) = m.types.get(&elem)
                    && cols == 4
                    && !inner_mat_layout.is_some_and(|ml| ml.row_major || ml.stride != 16)
                    && matches!(m.types.get(&ct), Some(&Ty::Vec(et, 4)) if matches!(m.types.get(&et), Some(Ty::Scalar(ScalarTy::Float(32)))))
                    && m.dec(inner).and_then(|dd| dd.array_stride).unwrap_or(64) == 64
                {
                    Some((len, cols))
                } else {
                    None
                };
                ubo_plans.insert(
                    g.id,
                    UboPlan {
                        set,
                        binding,
                        total_vec4,
                        mat_array,
                        use_push: total_vec4 <= 12 && mat_array.is_none(),
                        push_slots: BTreeSet::new(),
                    },
                );
            }
        }
        // Conservative check for dynamic indices in OpAccessChain targeting a UBO.
        for f in m.funcs.values() {
            let mut ptr_to_ubo: HashMap<u32, u32> = HashMap::new();
            for &id in ubo_plans.keys() {
                ptr_to_ubo.insert(id, id);
            }
            for b in &f.blocks {
                for ins in &b.insns {
                    if matches!(ins.op, 65 | 66) && ins.words.len() >= 3 {
                        let base = ins.words[2];
                        if let Some(&ubo_id) = ptr_to_ubo.get(&base) {
                            ptr_to_ubo.insert(ins.words[1], ubo_id);
                            for &idx_id in &ins.words[3..] {
                                if m.const_u32(idx_id).is_none() {
                                    ubo_dynamic.insert(ubo_id);
                                }
                            }
                        }
                    }
                }
            }
        }
        for id in ubo_dynamic {
            if let Some(p) = ubo_plans.get_mut(&id) {
                p.use_push = false;
            }
        }
        Ok(Self {
            m,
            structs: StructDecls::default(),
            ubo_plans,
            samplers: Vec::new(),
            tex_sizes: BTreeMap::new(),
            tex_levels: BTreeMap::new(),
            next_call_id: 0,
            next_tmp: 0,
            next_id: m.next_id,
            body: String::new(),
            local_decls: String::new(),
        })
    }

    /// The stages may declare a buffer with different members, or the push
    /// constants up to the last one that each of them needs. The linked
    /// program has one block for both, so give them the same.
    fn share_blocks(&mut self, other: &mut Self) {
        for a in self.ubo_plans.values_mut().filter(|p| !p.use_push) {
            for b in other.ubo_plans.values_mut().filter(|p| !p.use_push) {
                if (a.set, a.binding) == (b.set, b.binding)
                    && (a.total_vec4, a.mat_array) != (b.total_vec4, b.mat_array)
                {
                    let total = a.total_vec4.max(b.total_vec4);
                    for plan in [&mut *a, b] {
                        plan.total_vec4 = total;
                        plan.mat_array = None;
                    }
                }
            }
        }
    }

    /// The name of a sampler. Both stages have the same one for the same
    /// descriptors, so that they share it.
    fn get_sampler(
        &mut self,
        img_set: u32,
        img_binding: u32,
        source: SampleSource,
        kind: SamplerKind,
        texels: TexelClass,
    ) -> String {
        let mut name = format!("_{}_{img_set}_{img_binding}", sampler_type(kind, texels));
        let (smp_set, smp_binding, has_sampler, input_attachment) = match source {
            SampleSource::Sampler(set, binding) => {
                let _ = write!(name, "_{set}_{binding}");
                (set, binding, true, None)
            }
            SampleSource::Fetch => (0, 0, false, None),
            SampleSource::Input(index) => {
                let _ = write!(name, "_i{index}");
                (0, 0, false, Some(index))
            }
        };
        if !self.samplers.iter().any(|s| s.name == name) {
            self.samplers.push(SpirvSampler {
                img_set,
                img_binding,
                smp_set,
                smp_binding,
                has_sampler,
                input_attachment,
                kind,
                texels,
                name: name.clone(),
            });
        }
        name
    }

    fn ubo_vec4_expr(&mut self, var_id: u32, base_vec4: u32, dyn_vec4: &[String]) -> String {
        let plan = self.ubo_plans.get_mut(&var_id).expect("ubo plan");
        if plan.use_push && dyn_vec4.is_empty() {
            plan.push_slots.insert(base_vec4);
            format!("_u{}_{}_{}", plan.set, plan.binding, base_vec4)
        } else {
            let mut idx = String::new();
            for d in dyn_vec4 {
                if !idx.is_empty() {
                    idx.push_str(" + ");
                }
                idx.push_str(d);
            }
            if base_vec4 != 0 || idx.is_empty() {
                if !idx.is_empty() {
                    let _ = write!(idx, " + {base_vec4}");
                } else {
                    let _ = write!(idx, "{base_vec4}");
                }
            }
            format!("_u{}_{}[{idx}]", plan.set, plan.binding)
        }
    }

    fn load_ubo(
        &mut self,
        var_id: u32,
        ty_id: u32,
        base_bytes: u32,
        dyn_vec4: &[String],
        mat_layout: Option<MatLayout>,
        vec_stride: u32,
    ) -> Result<String> {
        let ty = self
            .m
            .types
            .get(&ty_id)
            .ok_or_else(|| error(1, "missing UBO field type"))?
            .clone();
        match ty {
            Ty::Scalar(s) => {
                let v4 = self.ubo_vec4_expr(var_id, base_bytes / 16, dyn_vec4);
                let c = COMP_CHARS[((base_bytes % 16) / 4) as usize];
                let raw = format!("{v4}.{c}");
                Ok(match s {
                    ScalarTy::Float(32) => raw,
                    ScalarTy::Int(32, true) => format!("floatBitsToInt({raw})"),
                    ScalarTy::Int(32, false) => format!("floatBitsToUint({raw})"),
                    ScalarTy::Bool => format!("(floatBitsToUint({raw}) != 0u)"),
                    _ => return Err(error(1, "unsupported scalar UBO load")),
                })
            }
            Ty::Vec(et, n) => {
                let start = ((base_bytes % 16) / 4) as usize;
                let contiguous_in_vec4 = vec_stride == 4 && start + n as usize <= 4;
                if !contiguous_in_vec4 {
                    let mut comps = Vec::with_capacity(n as usize);
                    for k in 0..n {
                        comps.push(self.load_ubo(
                            var_id,
                            et,
                            base_bytes + k * vec_stride,
                            dyn_vec4,
                            None,
                            4,
                        )?);
                    }
                    let vt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    return Ok(format!("{vt}({})", comps.join(", ")));
                }
                let v4 = self.ubo_vec4_expr(var_id, base_bytes / 16, dyn_vec4);
                let swiz: String = (start..start + n as usize).map(|k| COMP_CHARS[k]).collect();
                let raw = if start == 0 && n == 4 {
                    v4
                } else {
                    format!("{v4}.{swiz}")
                };
                Ok(match self.m.types.get(&et) {
                    Some(Ty::Scalar(ScalarTy::Float(32))) => raw,
                    Some(Ty::Scalar(ScalarTy::Int(32, true))) => {
                        let comps: Vec<String> = swiz
                            .chars()
                            .map(|c| {
                                format!(
                                    "floatBitsToInt({}.{})",
                                    self.ubo_vec4_expr(var_id, base_bytes / 16, dyn_vec4),
                                    c
                                )
                            })
                            .collect();
                        format!("ivec{n}({})", comps.join(", "))
                    }
                    Some(Ty::Scalar(ScalarTy::Int(32, false))) => {
                        let comps: Vec<String> = swiz
                            .chars()
                            .map(|c| {
                                format!(
                                    "floatBitsToUint({}.{})",
                                    self.ubo_vec4_expr(var_id, base_bytes / 16, dyn_vec4),
                                    c
                                )
                            })
                            .collect();
                        format!("uvec{n}({})", comps.join(", "))
                    }
                    _ => return Err(error(1, "unsupported vec UBO load")),
                })
            }
            Ty::Mat(ct, cols) => {
                let row_major = mat_layout.is_some_and(|ml| ml.row_major);
                let stride = mat_layout.map_or(16, |ml| ml.stride);
                if let Some(plan) = self.ubo_plans.get(&var_id)
                    && plan.mat_array.is_some()
                    && !row_major
                    && stride == 16
                    && cols == 4
                    && !self.m.is_non_square_mat(ty_id)
                    && base_bytes.is_multiple_of(64)
                {
                    let (set, binding) = (plan.set, plan.binding);
                    let mut idx_parts: Vec<String> = Vec::new();
                    let mut ok = true;
                    for d in dyn_vec4 {
                        if let Some(inner) =
                            d.strip_prefix('(').and_then(|s| s.strip_suffix(" * 4)"))
                        {
                            idx_parts.push(inner.to_string());
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let base_m = base_bytes / 64;
                        if base_m != 0 || idx_parts.is_empty() {
                            idx_parts.push(base_m.to_string());
                        }
                        return Ok(format!("_u{set}_{binding}[{}]", idx_parts.join(" + ")));
                    }
                }
                let mut parts = Vec::with_capacity(cols as usize);
                for c in 0..cols {
                    if row_major {
                        parts.push(self.load_ubo(
                            var_id,
                            ct,
                            base_bytes + c * 4,
                            dyn_vec4,
                            None,
                            stride,
                        )?);
                    } else {
                        parts.push(self.load_ubo(
                            var_id,
                            ct,
                            base_bytes + c * stride,
                            dyn_vec4,
                            None,
                            4,
                        )?);
                    }
                }
                let mt = self.m.glsl_type(ty_id, &mut self.structs)?;
                Ok(format!("{mt}({})", parts.join(", ")))
            }
            Ty::Struct(fields) => {
                let mut parts = Vec::with_capacity(fields.len());
                for (fi, &ft) in fields.iter().enumerate() {
                    let off = self
                        .m
                        .dec(ty_id)
                        .and_then(|d| d.member_offset.get(&(fi as u32)).copied())
                        .unwrap_or(0);
                    let ml = self.m.member_mat_layout(ty_id, fi as u32);
                    parts.push(self.load_ubo(var_id, ft, base_bytes + off, dyn_vec4, ml, 4)?);
                }
                let st = self.m.glsl_type(ty_id, &mut self.structs)?;
                Ok(format!("{st}({})", parts.join(", ")))
            }
            _ => Err(error(1, "unsupported aggregate UBO load")),
        }
    }

    fn resolve_val(&mut self, id: u32, env: &HashMap<u32, Val>) -> Result<Val> {
        if let Some(v) = env.get(&id) {
            return Ok(v.clone());
        }
        if let Some((ty_id, _)) = self.m.consts.get(&id) {
            let expr = self.m.const_expr(id, &mut self.structs)?;
            return Ok(Val::Expr(expr, *ty_id));
        }
        if let Some(&gi) = self.m.global_by_id.get(&id) {
            let g = &self.m.globals[gi];
            let d = self.m.dec(g.id).cloned().unwrap_or_default();
            return Ok(Val::Addr(match g.sc {
                0 => match self.m.types.get(&g.pointee) {
                    Some(Ty::Subpass) => Addr::Input(InputAttachment {
                        set: d.set.ok_or(error(1, "missing input attachment set"))?,
                        binding: d
                            .binding
                            .ok_or(error(1, "missing input attachment binding"))?,
                        index: d
                            .input_attachment
                            .ok_or(error(1, "missing InputAttachmentIndex"))?,
                    }),
                    Some(Ty::Image { .. }) => Addr::ImageVar {
                        set: d.set.unwrap_or(0),
                        binding: d.binding.unwrap_or(0),
                        kind: self.m.image_kind(g.pointee)?,
                    },
                    Some(Ty::SampledImage(img_ty)) => Addr::SampledImageVar {
                        set: d.set.unwrap_or(0),
                        binding: d.binding.unwrap_or(0),
                        kind: self.m.image_kind(*img_ty)?,
                    },
                    Some(Ty::Sampler) => Addr::SamplerVar {
                        set: d.set.unwrap_or(0),
                        binding: d.binding.unwrap_or(0),
                    },
                    _ => return Err(error(1, "unsupported UniformConstant global")),
                },
                1 => {
                    if let Some(bi) = d.builtin {
                        let unsigned = self.m.is_int_or_ivec(g.pointee) == Some(false);
                        let name: String = match bi {
                            15 => "gl_FragCoord".into(),
                            16 => "gl_PointCoord".into(),
                            17 => "gl_FrontFacing".into(),
                            42 if unsigned => "uint(gl_VertexID)".into(),
                            42 => "gl_VertexID".into(),
                            43 if unsigned => "uint(gl_InstanceID)".into(),
                            43 => "gl_InstanceID".into(),
                            _ => return Err(error(1, "unsupported input BuiltIn")),
                        };
                        Addr::Expr(name, g.pointee)
                    } else if self.m.is_per_vertex(g.pointee) {
                        Addr::PerVertex(g.pointee)
                    } else {
                        let loc = d.location.unwrap_or(0);
                        let name = match self.m.stage {
                            Stage::Vertex => format!("_a{loc}"),
                            _ => format!("_v{loc}"),
                        };
                        Addr::Expr(name, g.pointee)
                    }
                }
                2 | 9 => Addr::Ubo {
                    var_id: g.id,
                    pointee_ty: g.pointee,
                    base_bytes: 0,
                    dyn_vec4: Vec::new(),
                    mat_layout: None,
                    vec_stride: 4,
                },
                3 => {
                    if d.builtin == Some(0) {
                        Addr::Expr("_pos".into(), g.pointee)
                    } else if d.builtin == Some(1) {
                        Addr::Expr("gl_PointSize".into(), g.pointee)
                    } else if d.builtin == Some(22) {
                        Addr::Expr("gl_FragDepth".into(), g.pointee)
                    } else if self.m.is_per_vertex(g.pointee) {
                        Addr::PerVertex(g.pointee)
                    } else {
                        let loc = d.location.unwrap_or(0);
                        let name = match self.m.stage {
                            Stage::Vertex => format!("_v{loc}"),
                            _ => match d.index.unwrap_or(0) {
                                0 => format!("_o{loc}"),
                                idx => format!("_o{loc}_{idx}"),
                            },
                        };
                        Addr::Expr(name, g.pointee)
                    }
                }
                6 => Addr::Expr(format!("_p{}", g.id), g.pointee),
                _ => return Err(error(1, "unsupported global storage class")),
            }));
        }
        Err(error(1, "unresolved SPIR-V SSA id"))
    }

    fn val_expr(&mut self, id: u32, env: &HashMap<u32, Val>) -> Result<(String, u32)> {
        match self.resolve_val(id, env)? {
            Val::Expr(e, t) => Ok((e, t)),
            Val::UboVal {
                var_id,
                ty_id,
                base_bytes,
                dyn_vec4,
                mat_layout,
                vec_stride,
            } => {
                let e =
                    self.load_ubo(var_id, ty_id, base_bytes, &dyn_vec4, mat_layout, vec_stride)?;
                Ok((e, ty_id))
            }
            _ => Err(error(1, "expected value expression for SPIR-V id")),
        }
    }

    /// An id that the module does not have.
    fn fresh_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("_{prefix}{id}")
    }

    fn emit_init_assign(
        &mut self,
        name: &str,
        ty_id: u32,
        init_id: u32,
        indent: &str,
    ) -> Result<()> {
        if let Some(Ty::Array { elem, len }) = self.m.types.get(&ty_id).cloned() {
            match self.m.consts.get(&init_id).cloned() {
                Some((_, ConstVal::Composite(elems))) => {
                    for (k, eid) in elems.into_iter().enumerate() {
                        let iv = self.m.const_expr(eid, &mut self.structs)?;
                        let _ = writeln!(self.body, "{indent}{name}[{k}] = {iv};");
                    }
                }
                _ => {
                    let zv = self.m.zero_expr(elem, &mut self.structs)?;
                    for k in 0..len {
                        let _ = writeln!(self.body, "{indent}{name}[{k}] = {zv};");
                    }
                }
            }
        } else {
            let iv = self.m.const_expr(init_id, &mut self.structs)?;
            let _ = writeln!(self.body, "{indent}{name} = {iv};");
        }
        Ok(())
    }

    fn emit_call(
        &mut self,
        func_id: u32,
        arg_ids: &[u32],
        caller_env: &HashMap<u32, Val>,
        ret_slot: Option<String>,
        indent: &str,
        in_loop: bool,
    ) -> Result<()> {
        let f = self
            .m
            .funcs
            .get(&func_id)
            .ok_or_else(|| error(1, "missing SPIR-V function"))?;
        let call_id = self.next_call_id;
        self.next_call_id += 1;
        if call_id > 128 {
            return Err(error(1, "SPIR-V function call limit exceeded"));
        }
        let mut env: HashMap<u32, Val> = HashMap::new();
        for (&(_, pid), &aid) in f.params.iter().zip(arg_ids) {
            let v = self.resolve_val(aid, caller_env)?;
            env.insert(pid, v);
        }
        for &(pointee, lid, init) in &f.locals {
            let name = format!("_l{call_id}_{lid}");
            let decl = self.m.glsl_var_decl(pointee, &name, &mut self.structs)?;
            let is_arr = matches!(self.m.types.get(&pointee), Some(Ty::Array { .. }));
            if in_loop {
                let _ = writeln!(self.local_decls, "    {decl};");
                if let Some(init_id) = init {
                    self.emit_init_assign(&name, pointee, init_id, indent)?;
                }
            } else if is_arr {
                let _ = writeln!(self.body, "{indent}{decl};");
                if let Some(init_id) = init {
                    self.emit_init_assign(&name, pointee, init_id, indent)?;
                }
            } else if let Some(init_id) = init {
                let iv = self.m.const_expr(init_id, &mut self.structs)?;
                let _ = writeln!(self.body, "{indent}{decl} = {iv};");
            } else {
                let _ = writeln!(self.body, "{indent}{decl};");
            }
            env.insert(lid, Val::Addr(Addr::Expr(name, pointee)));
        }
        let mut phi_edges: PhiEdgeMap = HashMap::new();
        for b in &f.blocks {
            for ins in &b.insns {
                if ins.op == 245 && ins.words.len() >= 4 && ins.words.len().is_multiple_of(2) {
                    let (ty_id, res_id) = (ins.words[0], ins.words[1]);
                    let name = format!("_phi{call_id}_{res_id}");
                    let decl = self.m.glsl_var_decl(ty_id, &name, &mut self.structs)?;
                    if in_loop {
                        let _ = writeln!(self.local_decls, "    {decl};");
                    } else {
                        let _ = writeln!(self.body, "{indent}{decl};");
                    }
                    env.insert(res_id, Val::Expr(name.clone(), ty_id));
                    for &[val_id, pred_lbl] in ins.words[2..].as_chunks::<2>().0 {
                        let list = phi_edges.entry((pred_lbl, b.label)).or_default();
                        if !list.iter().any(|(n, _, _)| n == &name) {
                            list.push((name.clone(), ty_id, val_id));
                        }
                    }
                }
            }
        }
        let is_entry = func_id == self.m.entry_id;
        let ret_flag = if !is_entry && f.ret_count > 1 {
            let rf = format!("_rf{call_id}");
            let _ = writeln!(self.body, "{indent}bool {rf} = false;");
            Some(rf)
        } else {
            None
        };
        let mut ctx = Ctx {
            f,
            call_id,
            env,
            phi_edges,
            ret_slot,
            ret_flag,
            loop_stack: Vec::new(),
            frag_coord_ids: HashSet::new(),
            frag_coord_z_ptrs: HashSet::new(),
            frag_coord_z_ids: HashSet::new(),
        };
        self.emit_region(&mut ctx, f.entry_label, None, indent)?;
        Ok(())
    }

    fn emit_phi_edge(&mut self, ctx: &Ctx<'a>, pred: u32, succ: u32, indent: &str) -> Result<()> {
        let Some(entries) = ctx.phi_edges.get(&(pred, succ)) else {
            return Ok(());
        };
        let mut resolved: Vec<(&str, u32, String)> = Vec::with_capacity(entries.len());
        for (var_name, ty_id, val_id) in entries {
            let (expr, _) = self.val_expr(*val_id, &ctx.env)?;
            if expr != *var_name {
                resolved.push((var_name.as_str(), *ty_id, expr));
            }
        }
        if resolved.is_empty() {
            return Ok(());
        }
        let mut has_conflict = false;
        for i in 1..resolved.len() {
            let rhs = &resolved[i].2;
            if resolved[..i]
                .iter()
                .any(|(lhs, _, _)| expr_mentions_ident(rhs, lhs))
            {
                has_conflict = true;
                break;
            }
        }
        if !has_conflict {
            for (lhs, _, rhs) in resolved {
                let _ = writeln!(self.body, "{indent}{lhs} = {rhs};");
            }
        } else {
            let _ = writeln!(self.body, "{indent}{{");
            let inner = format!("{indent}    ");
            let mut tmps = Vec::with_capacity(resolved.len());
            for (lhs, ty_id, rhs) in resolved {
                let t = self.fresh_tmp("pt");
                let decl = self.m.glsl_var_decl(ty_id, &t, &mut self.structs)?;
                let _ = writeln!(self.body, "{inner}{decl} = {rhs};");
                tmps.push((lhs, t));
            }
            for (lhs, t) in tmps {
                let _ = writeln!(self.body, "{inner}{lhs} = {t};");
            }
            let _ = writeln!(self.body, "{indent}}}");
        }
        Ok(())
    }

    fn emit_continue_block(
        &mut self,
        ctx: &mut Ctx<'a>,
        l_cont: u32,
        header_lbl: u32,
        l_merge: u32,
        is_tail: bool,
        indent: &str,
    ) -> Result<()> {
        if l_cont == header_lbl {
            if !is_tail {
                let _ = writeln!(self.body, "{indent}continue;");
            }
            return Ok(());
        }
        if let Some(&cidx) = ctx.f.block_idx.get(&l_cont) {
            let cblk = &ctx.f.blocks[cidx];
            self.emit_block_insns(ctx, cblk, indent)?;
            match cblk.term {
                Term::Branch(next) => {
                    self.emit_phi_edge(ctx, l_cont, next, indent)?;
                    if !is_tail {
                        let _ = writeln!(self.body, "{indent}continue;");
                    }
                }
                Term::BranchCond(cid, t_lbl, f_lbl)
                    if (t_lbl == header_lbl && f_lbl == l_merge)
                        || (f_lbl == header_lbl && t_lbl == l_merge) =>
                {
                    let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                    let inner = format!("{indent}    ");
                    if t_lbl == header_lbl {
                        let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                        self.emit_phi_edge(ctx, l_cont, header_lbl, &inner)?;
                        if !is_tail {
                            let _ = writeln!(self.body, "{inner}continue;");
                        }
                        let _ = writeln!(self.body, "{indent}}} else {{");
                        self.emit_phi_edge(ctx, l_cont, l_merge, &inner)?;
                        let _ = writeln!(self.body, "{inner}break;");
                        let _ = writeln!(self.body, "{indent}}}");
                    } else {
                        let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                        self.emit_phi_edge(ctx, l_cont, l_merge, &inner)?;
                        let _ = writeln!(self.body, "{inner}break;");
                        let _ = writeln!(self.body, "{indent}}} else {{");
                        self.emit_phi_edge(ctx, l_cont, header_lbl, &inner)?;
                        if !is_tail {
                            let _ = writeln!(self.body, "{inner}continue;");
                        }
                        let _ = writeln!(self.body, "{indent}}}");
                    }
                }
                _ => {
                    self.emit_phi_edge(ctx, l_cont, header_lbl, indent)?;
                    if !is_tail {
                        let _ = writeln!(self.body, "{indent}continue;");
                    }
                }
            }
        } else if !is_tail {
            let _ = writeln!(self.body, "{indent}continue;");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_switch(
        &mut self,
        ctx: &mut Ctx<'a>,
        blk: &Block,
        selector: u32,
        default: u32,
        targets: &[(u32, u32)],
        stop: Option<u32>,
        in_loop_body: bool,
        indent: &str,
    ) -> Result<Option<u32>> {
        let (sel_e, sel_ty) = self.val_expr(selector, &ctx.env)?;
        let unsigned = self.m.is_int_or_ivec(sel_ty) == Some(false);
        let l_merge = blk.merge_sel;
        let branch_stop = l_merge.or(stop);

        // Group case literals pointing to the same target label, letting targets
        // identical to `default` fall through to the `else` branch.
        let mut groups: Vec<(u32, Vec<u32>)> = Vec::new();
        for &(lit, tgt) in targets {
            if tgt == default {
                continue;
            }
            if let Some(g) = groups.iter_mut().find(|(t, _)| *t == tgt) {
                if !g.1.contains(&lit) {
                    g.1.push(lit);
                }
            } else {
                groups.push((tgt, vec![lit]));
            }
        }

        let inner = format!("{indent}    ");
        if groups.is_empty() {
            self.emit_phi_edge(ctx, blk.label, default, indent)?;
            if Some(default) != branch_stop {
                self.emit_region(ctx, default, branch_stop, indent)?;
            }
        } else {
            for (gi, (tgt, lits)) in groups.iter().enumerate() {
                let cond = lits
                    .iter()
                    .map(|&lit| {
                        let ls = if unsigned {
                            format!("{lit}u")
                        } else {
                            fmt_i32(lit as i32)
                        };
                        format!("({sel_e} == {ls})")
                    })
                    .collect::<Vec<_>>()
                    .join(" || ");
                if gi == 0 {
                    let _ = writeln!(self.body, "{indent}if ({cond}) {{");
                } else {
                    let _ = writeln!(self.body, "{indent}}} else if ({cond}) {{");
                }
                self.emit_phi_edge(ctx, blk.label, *tgt, &inner)?;
                if Some(*tgt) != branch_stop {
                    self.emit_region(ctx, *tgt, branch_stop, &inner)?;
                }
            }
            let emit_default = Some(default) != branch_stop || ctx.has_phi_edge(blk.label, default);
            if emit_default {
                let _ = writeln!(self.body, "{indent}}} else {{");
                self.emit_phi_edge(ctx, blk.label, default, &inner)?;
                if Some(default) != branch_stop {
                    self.emit_region(ctx, default, branch_stop, &inner)?;
                }
            }
            let _ = writeln!(self.body, "{indent}}}");
        }

        if let Some(m_lbl) = l_merge {
            if !in_loop_body
                && let Some(rf) = ctx.ret_flag.clone()
                && Some(m_lbl) != stop
            {
                let _ = writeln!(self.body, "{indent}if (!{rf}) {{");
                let guard_in = format!("{indent}    ");
                self.emit_region(ctx, m_lbl, stop, &guard_in)?;
                let _ = writeln!(self.body, "{indent}}}");
                return Ok(None);
            }
            Ok(Some(m_lbl))
        } else {
            Ok(None)
        }
    }

    fn emit_region(
        &mut self,
        ctx: &mut Ctx<'a>,
        mut label: u32,
        stop: Option<u32>,
        indent: &str,
    ) -> Result<()> {
        let mut steps = 0usize;
        while Some(label) != stop {
            steps += 1;
            if steps > 4096 {
                return Err(error(1, "SPIR-V CFG region limit exceeded"));
            }
            if let Some(&(l_head, l_merge, l_cont)) = ctx.loop_stack.last() {
                if label == l_merge {
                    let _ = writeln!(self.body, "{indent}break;");
                    return Ok(());
                }
                if label == l_cont {
                    self.emit_continue_block(ctx, l_cont, l_head, l_merge, false, indent)?;
                    return Ok(());
                }
            }
            let &bidx = ctx
                .f
                .block_idx
                .get(&label)
                .ok_or_else(|| error(1, "missing SPIR-V block label"))?;
            let blk = &ctx.f.blocks[bidx];

            // Structured loop header.
            if let Some((l_merge, l_cont)) = blk.merge_loop {
                let has_non_phi = blk.insns.iter().any(|ins| ins.op != 245);
                let mut while_cond: Option<String> = None;
                let mut start_body: u32;
                let mut emit_header_in_loop = false;
                let mut cond_check_block: Option<u32> = None;

                match blk.term {
                    Term::Branch(body_lbl) => {
                        start_body = body_lbl;
                        if !has_non_phi && !ctx.has_phi_edge(blk.label, body_lbl) {
                            if let Some(&bi) = ctx.f.block_idx.get(&body_lbl) {
                                let bblk = &ctx.f.blocks[bi];
                                let pure = is_pure_cond_block(bblk);
                                if pure
                                    && let Some(after) = bblk.merge_sel
                                    && let Term::BranchCond(cid, t_lbl, f_lbl) = bblk.term
                                {
                                    if f_lbl == after
                                        && !ctx.has_phi_edge(body_lbl, t_lbl)
                                        && !ctx.has_phi_edge(body_lbl, after)
                                        && cond_block_results_only_local(ctx.f, bblk)
                                        && self.is_empty_jump_to(ctx, t_lbl, l_merge)
                                        && let Some(cond_str) =
                                            self.try_emit_pure_cond(ctx, bblk, cid, true)?
                                    {
                                        while_cond = Some(cond_str);
                                        start_body = after;
                                        cond_check_block = Some(body_lbl);
                                    } else if t_lbl == after
                                        && !ctx.has_phi_edge(body_lbl, f_lbl)
                                        && !ctx.has_phi_edge(body_lbl, after)
                                        && cond_block_results_only_local(ctx.f, bblk)
                                        && self.is_empty_jump_to(ctx, f_lbl, l_merge)
                                        && let Some(cond_str) =
                                            self.try_emit_pure_cond(ctx, bblk, cid, false)?
                                    {
                                        while_cond = Some(cond_str);
                                        start_body = after;
                                        cond_check_block = Some(body_lbl);
                                    }
                                } else if pure
                                    && bblk.merge_sel.is_none()
                                    && let Term::BranchCond(cid, t_lbl, f_lbl) = bblk.term
                                    && (t_lbl == l_merge || f_lbl == l_merge)
                                    && !ctx.has_phi_edge(body_lbl, t_lbl)
                                    && !ctx.has_phi_edge(body_lbl, f_lbl)
                                    && cond_block_results_only_local(ctx.f, bblk)
                                {
                                    let negate = t_lbl == l_merge;
                                    if let Some(cond_str) =
                                        self.try_emit_pure_cond(ctx, bblk, cid, negate)?
                                    {
                                        while_cond = Some(cond_str);
                                        start_body = if negate { f_lbl } else { t_lbl };
                                        cond_check_block = Some(body_lbl);
                                    }
                                }
                            }
                        } else {
                            emit_header_in_loop = true;
                        }
                    }
                    Term::BranchCond(cid, t_lbl, f_lbl) if t_lbl == l_merge || f_lbl == l_merge => {
                        let negate = t_lbl == l_merge;
                        start_body = if negate { f_lbl } else { t_lbl };
                        if is_pure_cond_block(blk)
                            && !ctx.has_phi_edge(blk.label, l_merge)
                            && !ctx.has_phi_edge(blk.label, start_body)
                            && cond_block_results_only_local(ctx.f, blk)
                            && let Some(cond_str) =
                                self.try_emit_pure_cond(ctx, blk, cid, negate)?
                        {
                            while_cond = Some(cond_str);
                        } else {
                            emit_header_in_loop = true;
                        }
                    }
                    _ => return Err(error(1, "unsupported terminator after OpLoopMerge")),
                }

                let cond_text = while_cond.unwrap_or_else(|| "true".to_string());
                let _ = writeln!(self.body, "{indent}while ({cond_text}) {{");
                let inner = format!("{indent}    ");
                // Sink SPIR-V entry-block locals that are only accessed inside this
                // single loop and defined at top level before any read.
                let mut loop_blocks: HashSet<u32> = HashSet::new();
                let mut work = vec![start_body];
                while let Some(bl) = work.pop() {
                    if bl == l_merge || bl == blk.label || !loop_blocks.insert(bl) {
                        continue;
                    }
                    if let Some(&idx) = ctx.f.block_idx.get(&bl) {
                        let b = &ctx.f.blocks[idx];
                        match &b.term {
                            Term::Branch(t) => work.push(*t),
                            Term::BranchCond(_, t, f) => {
                                work.push(*t);
                                work.push(*f);
                            }
                            Term::Switch {
                                default, targets, ..
                            } => {
                                work.push(*default);
                                for &(_, t) in targets {
                                    work.push(t);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut sunk: Vec<(u32, Val)> = Vec::new();
                if ctx.loop_stack.is_empty() && !emit_header_in_loop {
                    for &(pointee, lid, _) in &ctx.f.locals {
                        if matches!(self.m.types.get(&pointee), Some(Ty::Array { .. })) {
                            continue;
                        }
                        let used_outside = ctx.f.blocks.iter().any(|b| {
                            !loop_blocks.contains(&b.label)
                                && b.insns.iter().any(|ins| ins.words.contains(&lid))
                        });
                        if used_outside {
                            continue;
                        }
                        let used_in_cond = blk.insns.iter().any(|ins| ins.words.contains(&lid))
                            || cond_check_block.is_some_and(|cb| {
                                ctx.f.block_idx.get(&cb).is_some_and(|&bi| {
                                    ctx.f.blocks[bi]
                                        .insns
                                        .iter()
                                        .any(|ins| ins.words.contains(&lid))
                                })
                            });
                        if used_in_cond {
                            continue;
                        }
                        // Require an unconditional whole-variable `OpStore` in the loop entry
                        // spine before any other reference so loop-carried state is never sunk.
                        let mut stored_first = false;
                        let mut cur_s = start_body;
                        'spine: for _ in 0..32 {
                            let Some(&bi) = ctx.f.block_idx.get(&cur_s) else {
                                break;
                            };
                            let b = &ctx.f.blocks[bi];
                            for ins in &b.insns {
                                if ins.op == 62 && ins.words.first() == Some(&lid) {
                                    stored_first = true;
                                    break 'spine;
                                }
                                if ins.words.contains(&lid) {
                                    break 'spine;
                                }
                            }
                            if b.merge_sel.is_some() || b.merge_loop.is_some() {
                                break;
                            }
                            match b.term {
                                Term::Branch(nxt) if nxt != l_merge && nxt != l_cont => cur_s = nxt,
                                _ => break,
                            }
                        }
                        if stored_first && let Some(prev) = ctx.env.get(&lid).cloned() {
                            let sname = format!("_sl{}_{}", ctx.call_id, lid);
                            let decl = self.m.glsl_var_decl(pointee, &sname, &mut self.structs)?;
                            let _ = writeln!(self.body, "{inner}{decl};");
                            ctx.env.insert(lid, Val::Addr(Addr::Expr(sname, pointee)));
                            sunk.push((lid, prev));
                        }
                    }
                }
                ctx.loop_stack.push((blk.label, l_merge, l_cont));
                if emit_header_in_loop {
                    self.emit_block_insns(ctx, blk, &inner)?;
                    match blk.term {
                        Term::Branch(body_lbl) => {
                            self.emit_phi_edge(ctx, blk.label, body_lbl, &inner)?;
                        }
                        Term::BranchCond(cid, t_lbl, _f_lbl) => {
                            let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                            let br_in = format!("{inner}    ");
                            if t_lbl == l_merge {
                                let _ = writeln!(self.body, "{inner}if ({cond_e}) {{");
                            } else {
                                let _ = writeln!(self.body, "{inner}if (!({cond_e})) {{");
                            }
                            self.emit_phi_edge(ctx, blk.label, l_merge, &br_in)?;
                            let _ = writeln!(self.body, "{br_in}break;");
                            let _ = writeln!(self.body, "{inner}}}");
                            self.emit_phi_edge(ctx, blk.label, start_body, &inner)?;
                        }
                        _ => unreachable!(),
                    }
                }
                self.emit_loop_body(ctx, start_body, l_cont, &inner)?;
                ctx.loop_stack.pop();
                // Emit continue block at loop tail.
                self.emit_continue_block(ctx, l_cont, blk.label, l_merge, true, &inner)?;
                for (lid, prev) in sunk {
                    ctx.env.insert(lid, prev);
                }
                let _ = writeln!(self.body, "{indent}}}");
                label = l_merge;
                continue;
            }

            // Emit normal block instructions.
            self.emit_block_insns(ctx, blk, indent)?;

            // Structured selection merge (BranchCond).
            if let Some(l_merge) = blk.merge_sel
                && let Term::BranchCond(cid, t_lbl, f_lbl) = blk.term
            {
                let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                let inner = format!("{indent}    ");
                let has_f_phi = ctx.has_phi_edge(blk.label, f_lbl);
                let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                self.emit_phi_edge(ctx, blk.label, t_lbl, &inner)?;
                if t_lbl != l_merge {
                    self.emit_region(ctx, t_lbl, Some(l_merge), &inner)?;
                }
                if f_lbl != l_merge || has_f_phi {
                    let _ = writeln!(self.body, "{indent}}} else {{");
                    self.emit_phi_edge(ctx, blk.label, f_lbl, &inner)?;
                    if f_lbl != l_merge {
                        self.emit_region(ctx, f_lbl, Some(l_merge), &inner)?;
                    }
                }
                let _ = writeln!(self.body, "{indent}}}");
                if let Some(rf) = ctx.ret_flag.clone()
                    && Some(l_merge) != stop
                {
                    let _ = writeln!(self.body, "{indent}if (!{rf}) {{");
                    let guard_in = format!("{indent}    ");
                    self.emit_region(ctx, l_merge, stop, &guard_in)?;
                    let _ = writeln!(self.body, "{indent}}}");
                    return Ok(());
                }
                label = l_merge;
                continue;
            }

            match &blk.term {
                Term::Branch(next) => {
                    let next = *next;
                    self.emit_phi_edge(ctx, blk.label, next, indent)?;
                    label = next;
                }
                Term::BranchCond(cid, t_lbl, f_lbl) => {
                    let (cid, t_lbl, f_lbl) = (*cid, *t_lbl, *f_lbl);
                    let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                    let inner = format!("{indent}    ");
                    let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                    self.emit_phi_edge(ctx, blk.label, t_lbl, &inner)?;
                    if Some(t_lbl) != stop {
                        self.emit_region(ctx, t_lbl, stop, &inner)?;
                    }
                    let _ = writeln!(self.body, "{indent}}} else {{");
                    self.emit_phi_edge(ctx, blk.label, f_lbl, &inner)?;
                    if Some(f_lbl) != stop {
                        self.emit_region(ctx, f_lbl, stop, &inner)?;
                    }
                    let _ = writeln!(self.body, "{indent}}}");
                    return Ok(());
                }
                Term::Switch {
                    selector,
                    default,
                    targets,
                } => {
                    if let Some(next_lbl) = self
                        .emit_switch(ctx, blk, *selector, *default, targets, stop, false, indent)?
                    {
                        label = next_lbl;
                        continue;
                    }
                    return Ok(());
                }
                Term::Kill => {
                    let _ = writeln!(self.body, "{indent}discard;");
                    return Ok(());
                }
                Term::Return => {
                    if let Some(rf) = &ctx.ret_flag {
                        let _ = writeln!(self.body, "{indent}{rf} = true;");
                    }
                    return Ok(());
                }
                Term::ReturnVal(vid) => {
                    let (ve, _) = self.val_expr(*vid, &ctx.env)?;
                    if let Some(slot) = &ctx.ret_slot {
                        let _ = writeln!(self.body, "{indent}{slot} = {ve};");
                    }
                    if let Some(rf) = &ctx.ret_flag {
                        let _ = writeln!(self.body, "{indent}{rf} = true;");
                    }
                    return Ok(());
                }
                Term::Unreachable => return Ok(()),
            }
        }
        Ok(())
    }

    fn emit_loop_body(
        &mut self,
        ctx: &mut Ctx<'a>,
        start: u32,
        l_cont: u32,
        indent: &str,
    ) -> Result<()> {
        // Same as `emit_region`, stopping cleanly when control reaches `l_cont` at top level.
        let mut label = start;
        let mut steps = 0usize;
        while label != l_cont {
            steps += 1;
            if steps > 4096 {
                return Err(error(1, "SPIR-V loop body limit exceeded"));
            }
            let l_merge_cur = ctx.loop_stack.last().map(|&(_, m, _)| m);
            if Some(label) == l_merge_cur {
                let _ = writeln!(self.body, "{indent}break;");
                return Ok(());
            }
            let &bidx = ctx
                .f
                .block_idx
                .get(&label)
                .ok_or_else(|| error(1, "missing SPIR-V block label in loop"))?;
            let blk = &ctx.f.blocks[bidx];
            if blk.merge_loop.is_some() {
                self.emit_region(ctx, label, Some(l_cont), indent)?;
                return Ok(());
            }
            self.emit_block_insns(ctx, blk, indent)?;
            if let Some(l_merge) = blk.merge_sel
                && let Term::BranchCond(cid, t_lbl, f_lbl) = blk.term
            {
                let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                let inner = format!("{indent}    ");
                let has_f_phi = ctx.has_phi_edge(blk.label, f_lbl);
                let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                self.emit_phi_edge(ctx, blk.label, t_lbl, &inner)?;
                if t_lbl != l_merge {
                    self.emit_region(ctx, t_lbl, Some(l_merge), &inner)?;
                }
                if f_lbl != l_merge || has_f_phi {
                    let _ = writeln!(self.body, "{indent}}} else {{");
                    self.emit_phi_edge(ctx, blk.label, f_lbl, &inner)?;
                    if f_lbl != l_merge {
                        self.emit_region(ctx, f_lbl, Some(l_merge), &inner)?;
                    }
                }
                let _ = writeln!(self.body, "{indent}}}");
                label = l_merge;
                continue;
            }
            match &blk.term {
                Term::Branch(next) => {
                    let next = *next;
                    self.emit_phi_edge(ctx, blk.label, next, indent)?;
                    label = next;
                }
                Term::BranchCond(cid, t_lbl, f_lbl) => {
                    let (cid, t_lbl, f_lbl) = (*cid, *t_lbl, *f_lbl);
                    let (cond_e, _) = self.val_expr(cid, &ctx.env)?;
                    let inner = format!("{indent}    ");
                    if Some(t_lbl) == l_merge_cur {
                        let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                        self.emit_phi_edge(ctx, blk.label, t_lbl, &inner)?;
                        let _ = writeln!(self.body, "{inner}break;");
                        let _ = writeln!(self.body, "{indent}}}");
                        self.emit_phi_edge(ctx, blk.label, f_lbl, indent)?;
                        label = f_lbl;
                    } else if Some(f_lbl) == l_merge_cur {
                        let _ = writeln!(self.body, "{indent}if (!({cond_e})) {{");
                        self.emit_phi_edge(ctx, blk.label, f_lbl, &inner)?;
                        let _ = writeln!(self.body, "{inner}break;");
                        let _ = writeln!(self.body, "{indent}}}");
                        self.emit_phi_edge(ctx, blk.label, t_lbl, indent)?;
                        label = t_lbl;
                    } else {
                        let _ = writeln!(self.body, "{indent}if ({cond_e}) {{");
                        self.emit_phi_edge(ctx, blk.label, t_lbl, &inner)?;
                        if t_lbl != l_cont {
                            self.emit_region(ctx, t_lbl, Some(l_cont), &inner)?;
                        }
                        let _ = writeln!(self.body, "{indent}}} else {{");
                        self.emit_phi_edge(ctx, blk.label, f_lbl, &inner)?;
                        if f_lbl != l_cont {
                            self.emit_region(ctx, f_lbl, Some(l_cont), &inner)?;
                        }
                        let _ = writeln!(self.body, "{indent}}}");
                        return Ok(());
                    }
                }
                Term::Switch {
                    selector,
                    default,
                    targets,
                } => {
                    if let Some(next_lbl) = self.emit_switch(
                        ctx,
                        blk,
                        *selector,
                        *default,
                        targets,
                        Some(l_cont),
                        true,
                        indent,
                    )? {
                        label = next_lbl;
                        continue;
                    }
                    return Ok(());
                }
                Term::Kill => {
                    let _ = writeln!(self.body, "{indent}discard;");
                    return Ok(());
                }
                Term::Return => {
                    if let Some(rf) = &ctx.ret_flag {
                        let _ = writeln!(self.body, "{indent}{rf} = true;");
                    }
                    let _ = writeln!(self.body, "{indent}break;");
                    return Ok(());
                }
                Term::ReturnVal(vid) => {
                    let (ve, _) = self.val_expr(*vid, &ctx.env)?;
                    if let Some(slot) = &ctx.ret_slot {
                        let _ = writeln!(self.body, "{indent}{slot} = {ve};");
                    }
                    if let Some(rf) = &ctx.ret_flag {
                        let _ = writeln!(self.body, "{indent}{rf} = true;");
                    }
                    let _ = writeln!(self.body, "{indent}break;");
                    return Ok(());
                }
                Term::Unreachable => return Ok(()),
            }
        }
        Ok(())
    }

    fn is_empty_jump_to(&self, ctx: &Ctx<'a>, mut label: u32, target: u32) -> bool {
        for _ in 0..8 {
            if label == target {
                return true;
            }
            let Some(&bi) = ctx.f.block_idx.get(&label) else {
                return false;
            };
            let b = &ctx.f.blocks[bi];
            if !b.insns.is_empty() || b.merge_sel.is_some() || b.merge_loop.is_some() {
                return false;
            }
            match b.term {
                Term::Branch(next) => {
                    if ctx.has_phi_edge(label, next) {
                        return false;
                    }
                    label = next;
                }
                _ => return false,
            }
        }
        false
    }

    fn try_emit_pure_cond(
        &mut self,
        ctx: &Ctx<'a>,
        blk: &Block,
        cid: u32,
        negate: bool,
    ) -> Result<Option<String>> {
        let mut local: HashMap<u32, (String, u32)> = HashMap::new();
        let mut load_var = |id: u32, local: &HashMap<u32, (String, u32)>| -> Option<String> {
            if let Some((s, _)) = local.get(&id) {
                return Some(s.clone());
            }
            if let Some(Val::Expr(e, _)) = ctx.env.get(&id) {
                return Some(e.clone());
            }
            if self.m.consts.contains_key(&id) {
                return self.m.const_expr(id, &mut self.structs).ok();
            }
            None
        };
        let mut last_cmp: Option<(u32, u16, String, String)> = None;
        let mut last_not: Option<(u32, u32)> = None;
        for ins in &blk.insns {
            match ins.op {
                245 => {} // OpPhi in loop header
                61 if ins.words.len() >= 3 => {
                    let Some(Val::Addr(Addr::Expr(name, _))) = ctx.env.get(&ins.words[2]) else {
                        return Ok(None);
                    };
                    local.insert(ins.words[1], (name.clone(), ins.words[0]));
                }
                168 if ins.words.len() == 3 => {
                    let Some(x) = load_var(ins.words[2], &local) else {
                        return Ok(None);
                    };
                    last_not = Some((ins.words[1], ins.words[2]));
                    local.insert(ins.words[1], (format!("(!({x}))"), ins.words[0]));
                }
                170..=191 if ins.words.len() == 4 => {
                    if (172..=179).contains(&ins.op) {
                        let want_signed = matches!(ins.op, 173 | 175 | 177 | 179);
                        let lhs_ty = local
                            .get(&ins.words[2])
                            .map(|(_, t)| *t)
                            .or_else(|| {
                                ctx.env.get(&ins.words[2]).and_then(|v| match v {
                                    Val::Expr(_, t) => Some(*t),
                                    _ => None,
                                })
                            })
                            .or_else(|| self.m.consts.get(&ins.words[2]).map(|(t, _)| *t));
                        let rhs_ty = local
                            .get(&ins.words[3])
                            .map(|(_, t)| *t)
                            .or_else(|| {
                                ctx.env.get(&ins.words[3]).and_then(|v| match v {
                                    Val::Expr(_, t) => Some(*t),
                                    _ => None,
                                })
                            })
                            .or_else(|| self.m.consts.get(&ins.words[3]).map(|(t, _)| *t));
                        if lhs_ty.and_then(|t| self.m.is_int_or_ivec(t)) != Some(want_signed)
                            || rhs_ty.and_then(|t| self.m.is_int_or_ivec(t)) != Some(want_signed)
                        {
                            return Ok(None);
                        }
                    }
                    let (Some(a), Some(b)) = (
                        load_var(ins.words[2], &local),
                        load_var(ins.words[3], &local),
                    ) else {
                        return Ok(None);
                    };
                    if let Some(sym) = cmp_sym(ins.op) {
                        local.insert(ins.words[1], (format!("({a} {sym} {b})"), ins.words[0]));
                        last_cmp = Some((ins.words[1], ins.op, a, b));
                    } else {
                        return Ok(None);
                    }
                }
                _ => return Ok(None),
            }
        }
        if !negate {
            return Ok(load_var(cid, &local));
        }
        // `exit_cond = !(keep_cond)` -> return `keep_cond` directly!
        if let Some((nid, inner)) = last_not
            && nid == cid
            && let Some(keep) = load_var(inner, &local)
        {
            return Ok(Some(keep));
        }
        // `exit_cond = (a >= b)` -> return `(a < b)` directly!
        if let Some((cmp_id, op, a, b)) = last_cmp
            && cmp_id == cid
            && let Some(inv) = inv_cmp_sym(op)
        {
            return Ok(Some(format!("({a} {inv} {b})")));
        }
        Ok(load_var(cid, &local).map(|s| format!("(!({s}))")))
    }

    fn emit_block_insns(&mut self, ctx: &mut Ctx<'a>, blk: &Block, indent: &str) -> Result<()> {
        let in_loop = !ctx.loop_stack.is_empty();
        for ins in &blk.insns {
            let w = &ins.words;
            match ins.op {
                245 => {
                    // OpPhi: pre-allocated at function entry and assigned on predecessor edges.
                }
                5380 => {
                    // OpDemoteToHelperInvocation
                    let _ = writeln!(self.body, "{indent}discard;");
                }
                83 if w.len() == 3 => {
                    // OpCopyObject
                    let (ty_id, res, src_id) = (w[0], w[1], w[2]);
                    if ctx.frag_coord_ids.contains(&src_id) {
                        ctx.frag_coord_ids.insert(res);
                    }
                    if ctx.frag_coord_z_ids.contains(&src_id) {
                        ctx.frag_coord_z_ids.insert(res);
                    }
                    match self.resolve_val(src_id, &ctx.env)? {
                        Val::Expr(e, _) => {
                            if matches!(self.m.types.get(&ty_id), Some(Ty::Array { .. }))
                                || is_inline_const(&e)
                            {
                                ctx.env.insert(res, Val::Expr(e, ty_id));
                            } else {
                                let t = format!("_e{}_{}", ctx.call_id, res);
                                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                                let _ = writeln!(self.body, "{indent}{dt} {t} = {e};");
                                ctx.env.insert(res, Val::Expr(t, ty_id));
                            }
                        }
                        other => {
                            ctx.env.insert(res, other);
                        }
                    }
                }
                61 if w.len() >= 3 => {
                    // OpLoad
                    let (ty_id, res, ptr_id) = (w[0], w[1], w[2]);
                    if self.m.is_frag_coord_var(ptr_id) {
                        ctx.frag_coord_ids.insert(res);
                    }
                    if ctx.frag_coord_z_ptrs.contains(&ptr_id) {
                        ctx.frag_coord_z_ids.insert(res);
                    }
                    let val = match self.resolve_val(ptr_id, &ctx.env)? {
                        Val::Addr(Addr::Expr(name, _)) => {
                            // Snapshot mutable local/global into a temp so later stores don't alias.
                            if let Some(Ty::Array { .. }) = self.m.types.get(&ty_id) {
                                Val::Expr(name, ty_id)
                            } else {
                                let t = self.fresh_tmp("t");
                                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                                let _ = writeln!(self.body, "{indent}{dt} {t} = {name};");
                                Val::Expr(t, ty_id)
                            }
                        }
                        Val::Addr(Addr::NonSquareDynCol {
                            base,
                            cols,
                            idx_expr,
                            lane,
                            ..
                        }) => {
                            let mut expr = String::new();
                            let suffix = lane.as_ref().map(|(l, _)| l.as_str()).unwrap_or("");
                            for c in (0..cols).rev() {
                                let col_e = format!("{base}._c{c}{suffix}");
                                if expr.is_empty() {
                                    expr = col_e;
                                } else {
                                    expr = format!("((int({idx_expr}) == {c}) ? {col_e} : {expr})");
                                }
                            }
                            let t = self.fresh_tmp("t");
                            let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                            let _ = writeln!(self.body, "{indent}{dt} {t} = {expr};");
                            Val::Expr(t, ty_id)
                        }
                        Val::Addr(Addr::Ubo {
                            var_id,
                            pointee_ty,
                            base_bytes,
                            dyn_vec4,
                            mat_layout,
                            vec_stride,
                        }) => {
                            if matches!(
                                self.m.types.get(&pointee_ty),
                                Some(Ty::Struct(_) | Ty::Array { .. })
                            ) {
                                Val::UboVal {
                                    var_id,
                                    ty_id: pointee_ty,
                                    base_bytes,
                                    dyn_vec4,
                                    mat_layout,
                                    vec_stride,
                                }
                            } else {
                                let e = self.load_ubo(
                                    var_id, pointee_ty, base_bytes, &dyn_vec4, mat_layout,
                                    vec_stride,
                                )?;
                                let t = self.fresh_tmp("t");
                                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                                let _ = writeln!(self.body, "{indent}{dt} {t} = {e};");
                                Val::Expr(t, ty_id)
                            }
                        }
                        Val::Addr(Addr::Input(input)) => Val::Input(input),
                        Val::Addr(Addr::ImageVar { set, binding, kind }) => {
                            Val::Image { set, binding, kind }
                        }
                        Val::Addr(Addr::SampledImageVar { set, binding, kind }) => Val::Sampled {
                            img_set: set,
                            img_binding: binding,
                            smp_set: set,
                            smp_binding: binding,
                            kind,
                        },
                        Val::Addr(Addr::SamplerVar { set, binding }) => {
                            Val::Sampler { set, binding }
                        }
                        _ => return Err(error(1, "unsupported OpLoad pointer")),
                    };
                    ctx.env.insert(res, val);
                }
                62 if w.len() >= 2 => {
                    // OpStore
                    let (ptr_id, obj_id) = (w[0], w[1]);
                    let to = self.resolve_val(ptr_id, &ctx.env)?;
                    if matches!(&to, Val::Addr(Addr::Expr(name, _)) if name == "gl_FragDepth")
                        && self.m.is_depth_unchanged()
                        && ctx.frag_coord_z_ids.contains(&obj_id)
                    {
                        // Elide redundant `gl_FragDepth = gl_FragCoord.z;` under DepthUnchanged.
                        continue;
                    }
                    let (value, _) = self.val_expr(obj_id, &ctx.env)?;
                    self.store(to, &value, indent)?;
                }
                63 if w.len() >= 2 => {
                    // OpCopyMemory: a load and a store
                    let Val::Addr(Addr::Expr(_, ty) | Addr::Ubo { pointee_ty: ty, .. }) =
                        self.resolve_val(w[1], &ctx.env)?
                    else {
                        return Err(error(1, "unsupported OpCopyMemory pointer"));
                    };
                    let copy = self.fresh_id();
                    let insn = |op, words| Insn { op, words };
                    let both = Block {
                        insns: vec![insn(61, vec![ty, copy, w[1]]), insn(62, vec![w[0], copy])],
                        ..blk.clone()
                    };
                    self.emit_block_insns(ctx, &both, indent)?;
                }
                149..=152 if w.len() == 4 => self.emit_two_results(ins, ctx, indent)?,
                12 if has_two_results(ins) && Some(w[2]) == self.m.glsl450 => {
                    self.emit_two_results(ins, ctx, indent)?;
                }
                65 | 66 if w.len() >= 3 => {
                    // OpAccessChain / OpInBoundsAccessChain
                    let (res, base_id, idxs) = (w[1], w[2], &w[3..]);
                    if self.m.is_frag_coord_var(base_id)
                        && idxs.len() == 1
                        && self.m.const_u32(idxs[0]) == Some(2)
                    {
                        ctx.frag_coord_z_ptrs.insert(res);
                    }
                    let mut addr = match self.resolve_val(base_id, &ctx.env)? {
                        Val::Addr(a) => a,
                        _ => return Err(error(1, "OpAccessChain on non-pointer")),
                    };
                    for &idx_id in idxs {
                        addr = match addr {
                            Addr::PerVertex(st_ty) => {
                                let fi = self
                                    .m
                                    .const_u32(idx_id)
                                    .ok_or_else(|| error(1, "non-const PerVertex index"))?;
                                let ft = match self.m.types.get(&st_ty) {
                                    Some(Ty::Struct(fields)) => *fields
                                        .get(fi as usize)
                                        .ok_or_else(|| error(1, "PerVertex index out of bounds"))?,
                                    _ => match self.m.types.get(&w[0]) {
                                        Some(Ty::Pointer { pointee, .. }) => *pointee,
                                        _ => return Err(error(1, "bad PerVertex pointer")),
                                    },
                                };
                                match self.m.dec(st_ty).and_then(|d| d.member_builtin.get(&fi)) {
                                    Some(&0) => Addr::Expr("_pos".into(), ft),
                                    Some(&1) => Addr::Expr("gl_PointSize".into(), ft),
                                    _ => Addr::Expr("_pos".into(), ft),
                                }
                            }
                            Addr::NonSquareDynCol {
                                base,
                                col_ty,
                                cols,
                                idx_expr,
                                lane: None,
                            } => match self.m.types.get(&col_ty) {
                                Some(Ty::Vec(et, _)) => {
                                    let lane_suffix = if let Some(c) = self.m.const_u32(idx_id) {
                                        format!(".{}", COMP_CHARS[c as usize])
                                    } else {
                                        let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                        format!("[{ie}]")
                                    };
                                    Addr::NonSquareDynCol {
                                        base,
                                        col_ty,
                                        cols,
                                        idx_expr,
                                        lane: Some((lane_suffix, *et)),
                                    }
                                }
                                _ => {
                                    return Err(error(
                                        1,
                                        "unsupported dynamic non-square matrix OpAccessChain",
                                    ));
                                }
                            },
                            Addr::Expr(mut base, cur_ty) => match self.m.types.get(&cur_ty) {
                                Some(Ty::Struct(fields)) => {
                                    let fi = self
                                        .m
                                        .const_u32(idx_id)
                                        .ok_or_else(|| error(1, "non-const struct index"))?
                                        as usize;
                                    let ft = *fields
                                        .get(fi)
                                        .ok_or_else(|| error(1, "struct index out of bounds"))?;
                                    match self
                                        .m
                                        .dec(cur_ty)
                                        .and_then(|d| d.member_builtin.get(&(fi as u32)))
                                    {
                                        Some(&0) => Addr::Expr("_pos".into(), ft),
                                        Some(&1) => Addr::Expr("gl_PointSize".into(), ft),
                                        _ => {
                                            let _ = write!(base, "._m{fi}");
                                            Addr::Expr(base, ft)
                                        }
                                    }
                                }
                                Some(Ty::Array { elem, .. }) => {
                                    let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                    let _ = write!(base, "[{ie}]");
                                    Addr::Expr(base, *elem)
                                }
                                Some(Ty::Mat(ct, cols)) => {
                                    if self.m.is_non_square_mat(cur_ty) {
                                        if let Some(c) = self.m.const_u32(idx_id) {
                                            let _ = write!(base, "._c{c}");
                                            Addr::Expr(base, *ct)
                                        } else {
                                            let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                            Addr::NonSquareDynCol {
                                                base,
                                                col_ty: *ct,
                                                cols: *cols,
                                                idx_expr: ie,
                                                lane: None,
                                            }
                                        }
                                    } else {
                                        let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                        let _ = write!(base, "[{ie}]");
                                        Addr::Expr(base, *ct)
                                    }
                                }
                                Some(Ty::Vec(et, _)) => {
                                    if let Some(c) = self.m.const_u32(idx_id) {
                                        let ch = COMP_CHARS[c as usize];
                                        let _ = write!(base, ".{ch}");
                                    } else {
                                        let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                        let _ = write!(base, "[{ie}]");
                                    }
                                    Addr::Expr(base, *et)
                                }
                                _ => return Err(error(1, "unsupported OpAccessChain base")),
                            },
                            Addr::Ubo {
                                var_id,
                                pointee_ty,
                                mut base_bytes,
                                mut dyn_vec4,
                                mat_layout,
                                vec_stride,
                            } => match self.m.types.get(&pointee_ty) {
                                Some(Ty::Struct(fields)) => {
                                    let fi = self
                                        .m
                                        .const_u32(idx_id)
                                        .ok_or_else(|| error(1, "non-const UBO struct index"))?;
                                    let off = self
                                        .m
                                        .dec(pointee_ty)
                                        .and_then(|d| d.member_offset.get(&fi).copied())
                                        .unwrap_or(0);
                                    let ft = fields[fi as usize];
                                    let ml = self.m.member_mat_layout(pointee_ty, fi);
                                    base_bytes += off;
                                    Addr::Ubo {
                                        var_id,
                                        pointee_ty: ft,
                                        base_bytes,
                                        dyn_vec4,
                                        mat_layout: ml,
                                        vec_stride: 4,
                                    }
                                }
                                Some(Ty::Array { elem, .. }) => {
                                    let stride = self
                                        .m
                                        .dec(pointee_ty)
                                        .and_then(|d| d.array_stride)
                                        .unwrap_or(16);
                                    if let Some(c) = self.m.const_u32(idx_id) {
                                        base_bytes += c * stride;
                                    } else {
                                        if !stride.is_multiple_of(16) {
                                            return Err(error(
                                                1,
                                                "dynamic UBO array stride must be a multiple of 16",
                                            ));
                                        }
                                        let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                        let sv = stride / 16;
                                        if sv == 1 {
                                            dyn_vec4.push(format!("int({ie})"));
                                        } else {
                                            dyn_vec4.push(format!("(int({ie}) * {sv})"));
                                        }
                                    }
                                    Addr::Ubo {
                                        var_id,
                                        pointee_ty: *elem,
                                        base_bytes,
                                        dyn_vec4,
                                        mat_layout,
                                        vec_stride: 4,
                                    }
                                }
                                Some(Ty::Mat(ct, _)) => {
                                    let stride = mat_layout.map_or(16, |ml| ml.stride);
                                    let row_major = mat_layout.is_some_and(|ml| ml.row_major);
                                    if row_major {
                                        let c = self.m.const_u32(idx_id).ok_or_else(|| {
                                            error(1, "dynamic column index on row-major UBO matrix")
                                        })?;
                                        base_bytes += c * 4;
                                        Addr::Ubo {
                                            var_id,
                                            pointee_ty: *ct,
                                            base_bytes,
                                            dyn_vec4,
                                            mat_layout: None,
                                            vec_stride: stride,
                                        }
                                    } else {
                                        if let Some(c) = self.m.const_u32(idx_id) {
                                            base_bytes += c * stride;
                                        } else {
                                            if !stride.is_multiple_of(16) {
                                                return Err(error(
                                                    1,
                                                    "dynamic UBO matrix stride must be a multiple of 16",
                                                ));
                                            }
                                            let (ie, _) = self.val_expr(idx_id, &ctx.env)?;
                                            let sv = stride / 16;
                                            if sv == 1 {
                                                dyn_vec4.push(format!("int({ie})"));
                                            } else {
                                                dyn_vec4.push(format!("(int({ie}) * {sv})"));
                                            }
                                        }
                                        Addr::Ubo {
                                            var_id,
                                            pointee_ty: *ct,
                                            base_bytes,
                                            dyn_vec4,
                                            mat_layout: None,
                                            vec_stride: 4,
                                        }
                                    }
                                }
                                Some(Ty::Vec(et, _)) => {
                                    let c = self
                                        .m
                                        .const_u32(idx_id)
                                        .ok_or_else(|| error(1, "dynamic UBO vector lane"))?;
                                    base_bytes += c * vec_stride;
                                    Addr::Ubo {
                                        var_id,
                                        pointee_ty: *et,
                                        base_bytes,
                                        dyn_vec4,
                                        mat_layout: None,
                                        vec_stride: 4,
                                    }
                                }
                                _ => return Err(error(1, "unsupported UBO OpAccessChain")),
                            },
                            _ => return Err(error(1, "invalid OpAccessChain target")),
                        };
                    }
                    ctx.env.insert(res, Val::Addr(addr));
                }
                57 if w.len() >= 3 => {
                    // OpFunctionCall
                    let (ret_ty, res, callee, args) = (w[0], w[1], w[2], &w[3..]);
                    let ret_slot =
                        if matches!(self.m.types.get(&ret_ty), Some(Ty::Scalar(ScalarTy::Void))) {
                            None
                        } else {
                            let slot = self.fresh_tmp("r");
                            let decl = self.m.glsl_var_decl(ret_ty, &slot, &mut self.structs)?;
                            if in_loop {
                                let _ = writeln!(self.local_decls, "    {decl};");
                            } else {
                                let _ = writeln!(self.body, "{indent}{decl};");
                            }
                            ctx.env.insert(res, Val::Expr(slot.clone(), ret_ty));
                            Some(slot)
                        };
                    self.emit_call(callee, args, &ctx.env, ret_slot, indent, in_loop)?;
                }
                86 if w.len() == 4 => {
                    // OpSampledImage
                    let img = self.resolve_val(w[2], &ctx.env)?;
                    let smp = self.resolve_val(w[3], &ctx.env)?;
                    match (img, smp) {
                        (
                            Val::Image {
                                set: is,
                                binding: ib,
                                kind,
                            },
                            Val::Sampler {
                                set: ss,
                                binding: sb,
                            },
                        ) => {
                            ctx.env.insert(
                                w[1],
                                Val::Sampled {
                                    img_set: is,
                                    img_binding: ib,
                                    smp_set: ss,
                                    smp_binding: sb,
                                    kind,
                                },
                            );
                        }
                        _ => return Err(error(1, "invalid OpSampledImage operands")),
                    }
                }
                100 if w.len() == 3 => {
                    // OpImage: unwrap sampled image to underlying image
                    match self.resolve_val(w[2], &ctx.env)? {
                        Val::Sampled {
                            img_set,
                            img_binding,
                            kind,
                            ..
                        } => {
                            ctx.env.insert(
                                w[1],
                                Val::Image {
                                    set: img_set,
                                    binding: img_binding,
                                    kind,
                                },
                            );
                        }
                        Val::Image { set, binding, kind } => {
                            ctx.env.insert(w[1], Val::Image { set, binding, kind });
                        }
                        _ => return Err(error(1, "expected sampled image in OpImage")),
                    }
                }
                103 | 104 if w.len() >= 3 => {
                    // OpImageQuerySizeLod (103) / OpImageQuerySize (104)
                    let (ty_id, res, img_id) = (w[0], w[1], w[2]);
                    let (set, binding, kind) = match self.resolve_val(img_id, &ctx.env)? {
                        Val::Image { set, binding, kind } => (set, binding, kind),
                        Val::Sampled {
                            img_set,
                            img_binding,
                            kind,
                            ..
                        } => (img_set, img_binding, kind),
                        _ => return Err(error(1, "expected image in OpImageQuerySize")),
                    };
                    self.tex_sizes.insert((set, binding), kind);
                    let ts = format!("_ts{set}_{binding}");
                    let signed = self.m.is_int_or_ivec(ty_id) != Some(false);
                    let lod_expr = if ins.op == 103 && w.len() >= 4 {
                        if self.m.const_u32(w[3]) == Some(0) {
                            None
                        } else {
                            Some(self.val_expr(w[3], &ctx.env)?.0)
                        }
                    } else {
                        None
                    };
                    let dim_comp = |ch: char, apply_lod: bool| -> String {
                        if apply_lod && let Some(ref lod) = lod_expr {
                            if signed {
                                format!("max(1, int({ts}.{ch} >> uint({lod})))")
                            } else {
                                format!("max(1u, ({ts}.{ch} >> uint({lod})))")
                            }
                        } else if signed {
                            format!("int({ts}.{ch})")
                        } else {
                            format!("{ts}.{ch}")
                        }
                    };
                    let n = self.m.vec_len(ty_id);
                    let pfx = if signed { "i" } else { "u" };
                    let expr = match n {
                        1 => dim_comp('x', true),
                        2 => format!(
                            "{pfx}vec2({}, {})",
                            dim_comp('x', true),
                            dim_comp('y', true)
                        ),
                        3 => format!(
                            "{pfx}vec3({}, {}, {})",
                            dim_comp('x', true),
                            dim_comp('y', true),
                            dim_comp('z', kind != SamplerKind::Tex2DArray)
                        ),
                        _ => return Err(error(1, "unsupported OpImageQuerySize result length")),
                    };
                    let t = format!("_e{}_{}", ctx.call_id, res);
                    let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let _ = writeln!(self.body, "{indent}{dt} {t} = {expr};");
                    ctx.env.insert(res, Val::Expr(t, ty_id));
                }
                87..=94 | 96 | 97 if w.len() >= 4 => self.emit_sample(ins, ctx, indent)?,
                105 if w.len() == 4 => {
                    // OpImageQueryLod
                    let (ty_id, res) = (w[0], w[1]);
                    let (sampler, kind) = self.sampler_of(w[2], false, ty_id, &ctx.env)?;
                    // The layer is not there, and the vector can be larger.
                    let need = match kind {
                        SamplerKind::Cube | SamplerKind::Tex3D => 3,
                        _ => 2,
                    };
                    let (position, ty) = self.val_expr(w[3], &ctx.env)?;
                    if self.m.vec_len(ty) < need {
                        return Err(error(1, "wrong number of texture coordinates"));
                    }
                    let place = format!("({position}).{}", &"xyz"[..need as usize]);
                    let t = self.fresh_tmp("tx");
                    let _ = writeln!(
                        self.body,
                        "{indent}vec2 {t} = textureQueryLod({sampler}, {place});"
                    );
                    ctx.env.insert(res, Val::Expr(t, ty_id));
                }
                106 if w.len() == 3 => {
                    // OpImageQueryLevels
                    let (ty_id, res, img_id) = (w[0], w[1], w[2]);
                    let (set, binding, kind) = match self.resolve_val(img_id, &ctx.env)? {
                        Val::Image { set, binding, kind } => (set, binding, kind),
                        Val::Sampled {
                            img_set,
                            img_binding,
                            kind,
                            ..
                        } => (img_set, img_binding, kind),
                        _ => return Err(error(1, "expected image in OpImageQueryLevels")),
                    };
                    self.tex_levels.insert((set, binding), kind);
                    let ty = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let expr = format!("{ty}(_tl{set}_{binding})");
                    ctx.env.insert(res, Val::Expr(expr, ty_id));
                }
                98 if w.len() == 4 || (w.len() == 5 && w[4] == 0) => {
                    // OpImageRead on a single-sample SubpassData image uses the
                    // current framebuffer pixel plus a mandatory zero coordinate.
                    let Val::Input(input) = self.resolve_val(w[2], &ctx.env)? else {
                        return Err(error(1, "unsupported OpImageRead source"));
                    };
                    if !self.m.subpass_coord(w[3])
                        || self.m.glsl_type(w[0], &mut self.structs)? != "vec4"
                    {
                        return Err(error(1, "unsupported subpass read operands"));
                    }
                    let sampler = self.get_sampler(
                        input.set,
                        input.binding,
                        SampleSource::Input(input.index),
                        SamplerKind::Tex2D,
                        TexelClass::Float,
                    );
                    let t = self.fresh_tmp("tx");
                    let _ = writeln!(
                        self.body,
                        "{indent}vec4 {t} = texelFetch({sampler}, ivec2(gl_FragCoord.xy), 0);"
                    );
                    ctx.env.insert(w[1], Val::Expr(t, w[0]));
                }
                95 if w.len() >= 4 => {
                    // OpImageFetch
                    let (ty_id, res, img_id, coord_id) = (w[0], w[1], w[2], w[3]);
                    let texels = self.m.texels(ty_id);
                    let (sname, kind) = match self.resolve_val(img_id, &ctx.env)? {
                        Val::Image { set, binding, kind } => {
                            let source = SampleSource::Fetch;
                            (self.get_sampler(set, binding, source, kind, texels), kind)
                        }
                        Val::Sampled {
                            img_set,
                            img_binding,
                            smp_set,
                            smp_binding,
                            kind,
                        } => {
                            let source = SampleSource::Sampler(smp_set, smp_binding);
                            let name = self.get_sampler(img_set, img_binding, source, kind, texels);
                            (name, kind)
                        }
                        _ => return Err(error(1, "expected image in OpImageFetch")),
                    };
                    let (coord, _) = self.val_expr(coord_id, &ctx.env)?;
                    // A level, and texels that never change.
                    let mut operands = ImageOperands::new(&w[4..]);
                    let (lod, offset) = (operands.one(LOD)?, operands.one(CONST_OFFSET)?);
                    operands.end("OpImageFetch")?;
                    let lod = match lod {
                        Some(id) => self.val_expr(id, &ctx.env)?.0,
                        None => "0".into(),
                    };
                    let t = self.fresh_tmp("tx");
                    let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let call = match offset {
                        _ if kind == SamplerKind::Buffer => {
                            format!("texelFetch({sname}, {coord})")
                        }
                        Some(id) => {
                            let (offset, _) = self.val_expr(id, &ctx.env)?;
                            format!("texelFetchOffset({sname}, {coord}, {lod}, {offset})")
                        }
                        None => format!("texelFetch({sname}, {coord}, {lod})"),
                    };
                    let _ = writeln!(self.body, "{indent}{dt} {t} = {call};");
                    ctx.env.insert(res, Val::Expr(t, ty_id));
                }
                81 if w.len() >= 4 => {
                    // OpCompositeExtract — keep UBO aggregates lazy.
                    let (ty_id, res) = (w[0], w[1]);
                    if ctx.frag_coord_ids.contains(&w[2]) && w[3..] == [2] {
                        ctx.frag_coord_z_ids.insert(res);
                    }
                    if let Val::UboVal {
                        var_id,
                        ty_id: mut ct,
                        mut base_bytes,
                        dyn_vec4,
                        mut mat_layout,
                        mut vec_stride,
                    } = self.resolve_val(w[2], &ctx.env)?
                    {
                        for &idx in &w[3..] {
                            match self.m.types.get(&ct).cloned() {
                                Some(Ty::Struct(fields)) => {
                                    let off = self
                                        .m
                                        .dec(ct)
                                        .and_then(|d| d.member_offset.get(&idx).copied())
                                        .unwrap_or(0);
                                    mat_layout = self.m.member_mat_layout(ct, idx);
                                    vec_stride = 4;
                                    base_bytes += off;
                                    ct = fields[idx as usize];
                                }
                                Some(Ty::Array { elem, .. }) => {
                                    let stride =
                                        self.m.dec(ct).and_then(|d| d.array_stride).unwrap_or(16);
                                    base_bytes += idx * stride;
                                    vec_stride = 4;
                                    ct = elem;
                                }
                                Some(Ty::Mat(col, _)) => {
                                    let stride = mat_layout.map_or(16, |ml| ml.stride);
                                    let row_major = mat_layout.is_some_and(|ml| ml.row_major);
                                    if row_major {
                                        base_bytes += idx * 4;
                                        vec_stride = stride;
                                    } else {
                                        base_bytes += idx * stride;
                                        vec_stride = 4;
                                    }
                                    mat_layout = None;
                                    ct = col;
                                }
                                Some(Ty::Vec(et, _)) => {
                                    base_bytes += idx * vec_stride;
                                    mat_layout = None;
                                    vec_stride = 4;
                                    ct = et;
                                }
                                _ => return Err(error(1, "unsupported UBO OpCompositeExtract")),
                            }
                        }
                        if matches!(
                            self.m.types.get(&ct),
                            Some(Ty::Struct(_) | Ty::Array { .. })
                        ) {
                            ctx.env.insert(
                                res,
                                Val::UboVal {
                                    var_id,
                                    ty_id: ct,
                                    base_bytes,
                                    dyn_vec4,
                                    mat_layout,
                                    vec_stride,
                                },
                            );
                        } else {
                            let e = self.load_ubo(
                                var_id, ct, base_bytes, &dyn_vec4, mat_layout, vec_stride,
                            )?;
                            let t = format!("_e{}_{}", ctx.call_id, res);
                            let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                            let _ = writeln!(self.body, "{indent}{dt} {t} = {e};");
                            ctx.env.insert(res, Val::Expr(t, ty_id));
                        }
                    } else {
                        let (ty_id, res, expr) = self.emit_value_insn(ins, &ctx.env)?;
                        if matches!(self.m.types.get(&ty_id), Some(Ty::Array { .. })) {
                            ctx.env.insert(res, Val::Expr(expr, ty_id));
                        } else {
                            let t = format!("_e{}_{}", ctx.call_id, res);
                            let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                            let _ = writeln!(self.body, "{indent}{dt} {t} = {expr};");
                            ctx.env.insert(res, Val::Expr(t, ty_id));
                        }
                    }
                }
                _ => {
                    let (ty_id, res, expr) = self.emit_value_insn(ins, &ctx.env)?;
                    // Bind non-trivial/multi-use expressions to a temp so GLSL doesn't re-evaluate.
                    if matches!(self.m.types.get(&ty_id), Some(Ty::Array { .. }))
                        || is_inline_const(&expr)
                    {
                        ctx.env.insert(res, Val::Expr(expr, ty_id));
                    } else {
                        let t = format!("_e{}_{}", ctx.call_id, res);
                        let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                        let _ = writeln!(self.body, "{indent}{dt} {t} = {expr};");
                        ctx.env.insert(res, Val::Expr(t, ty_id));
                    }
                }
            }
        }
        Ok(())
    }

    fn store(&mut self, to: Val, value: &str, indent: &str) -> Result<()> {
        match to {
            Val::Addr(Addr::Expr(name, _)) => {
                let _ = writeln!(self.body, "{indent}{name} = {value};");
            }
            Val::Addr(Addr::NonSquareDynCol {
                base,
                cols,
                idx_expr,
                lane,
                ..
            }) => {
                let suffix = lane.as_ref().map(|(l, _)| l.as_str()).unwrap_or("");
                for c in 0..cols {
                    let kw = if c == 0 { "if" } else { "} else if" };
                    let _ = writeln!(self.body, "{indent}{kw} (int({idx_expr}) == {c}) {{");
                    let _ = writeln!(self.body, "{indent}    {base}._c{c}{suffix} = {value};");
                }
                let _ = writeln!(self.body, "{indent}}}");
            }
            _ => return Err(error(1, "unsupported OpStore pointer")),
        }
        Ok(())
    }

    /// An integer, or a vector of them, with or without a sign as `signed` says.
    fn integers(&mut self, id: u32, signed: bool, env: &HashMap<u32, Val>) -> Result<String> {
        let (value, ty) = self.val_expr(id, env)?;
        Ok(match self.m.is_int_or_ivec(ty) == Some(signed) {
            true => value,
            false => int_cast(&value, self.m.vec_len(ty), signed),
        })
    }

    /// Such integers as a value of type `ty`.
    fn to_integers(&self, value: String, signed: bool, ty: u32) -> String {
        match self.m.is_int_or_ivec(ty) {
            Some(wanted) if wanted != signed => int_cast(&value, self.m.vec_len(ty), wanted),
            _ => value,
        }
    }

    /// OpIAddCarry, OpISubBorrow, OpUMulExtended, OpSMulExtended (149..=152), and
    /// Modf, ModfStruct, Frexp and FrexpStruct of GLSL.std.450. The second result
    /// is in the same structure, or it goes to a pointer.
    fn emit_two_results(&mut self, ins: &Insn, ctx: &mut Ctx<'_>, indent: &str) -> Result<()> {
        let w = &ins.words;
        let (ty, res) = (w[0], w[1]);
        let operands = if ins.op == 12 { &w[4..] } else { &w[2..] };
        let (_, from) = self.val_expr(operands[0], &ctx.env)?;
        let n = self.m.vec_len(from);
        let [first, second] = [self.fresh_tmp("p"), self.fresh_tmp("p")];
        // The class of the operands, if they are integers, and of the second
        // result.
        let signed = (ins.op != 12).then_some(ins.op == 152);
        let exponent = ins.op == 12 && matches!(w[3], 51 | 52);
        let kind = |signed: Option<bool>| match (signed, n) {
            (None, 1) => "float".into(),
            (None, n) => format!("vec{n}"),
            (Some(signed), n) => String::from(int_cast("", n, signed).trim_end_matches("()")),
        };
        let of_second = if exponent { Some(true) } else { signed };
        let mut args = Vec::with_capacity(2);
        for &id in operands {
            match signed {
                Some(signed) => args.push(self.integers(id, signed, &ctx.env)?),
                None if args.is_empty() => args.push(self.val_expr(id, &ctx.env)?.0),
                // The pointer.
                None => {}
            }
        }
        let args = args.join(", ");
        let _ = writeln!(self.body, "{indent}{} {first};", kind(signed));
        let _ = writeln!(self.body, "{indent}{} {second};", kind(of_second));
        let call = match ins.op {
            149 => format!("{first} = uaddCarry({args}, {second})"),
            150 => format!("{first} = usubBorrow({args}, {second})"),
            // The low half comes first in the structure.
            151 => format!("umulExtended({args}, {second}, {first})"),
            152 => format!("imulExtended({args}, {second}, {first})"),
            _ if exponent => format!("{first} = frexp({args}, {second})"),
            _ => format!("{first} = modf({args}, {second})"),
        };
        let _ = writeln!(self.body, "{indent}{call};");
        let cast = |this: &Self, value: String, class: Option<bool>, ty| match class {
            Some(signed) => this.to_integers(value, signed, ty),
            None => value,
        };
        if let Some(&pointer) = operands.get(1).filter(|_| ins.op == 12) {
            let to = self.resolve_val(pointer, &ctx.env)?;
            let Val::Addr(Addr::Expr(_, pointee)) = to else {
                return Err(error(1, "unsupported pointer for a second result"));
            };
            let value = cast(self, second, of_second, pointee);
            self.store(to, &value, indent)?;
            ctx.env.insert(res, Val::Expr(first, ty));
            return Ok(());
        }
        let Some(Ty::Struct(members)) = self.m.types.get(&ty).cloned() else {
            return Err(error(1, "expected a structure for two results"));
        };
        let [a, b] = members[..] else {
            return Err(error(1, "expected a structure for two results"));
        };
        let values = [
            cast(self, first, signed, a),
            cast(self, second, of_second, b),
        ];
        let both = self.fresh_tmp("p");
        let ty_name = self.m.glsl_type(ty, &mut self.structs)?;
        let _ = writeln!(
            self.body,
            "{indent}{ty_name} {both} = {ty_name}({});",
            values.join(", ")
        );
        ctx.env.insert(res, Val::Expr(both, ty));
        Ok(())
    }

    /// The name and the kind of the sampler for an OpSampledImage, whose texels
    /// have the type `ty`.
    fn sampler_of(
        &mut self,
        image: u32,
        compares: bool,
        ty: u32,
        env: &HashMap<u32, Val>,
    ) -> Result<(String, SamplerKind)> {
        let Val::Sampled {
            img_set,
            img_binding,
            smp_set,
            smp_binding,
            kind,
        } = self.resolve_val(image, env)?
        else {
            return Err(error(1, "expected OpSampledImage"));
        };
        // The type of an image may leave open whether it has depths. It is the
        // instruction that compares.
        let kind = match (compares, kind) {
            (false, SamplerKind::Buffer | SamplerKind::Tex2DMS) => {
                return Err(error(1, "an image that cannot be sampled"));
            }
            (false, kind) => kind,
            (true, SamplerKind::Tex2D) => SamplerKind::Tex2DShadow,
            (true, SamplerKind::Tex2DArray) => SamplerKind::Tex2DArrayShadow,
            (true, SamplerKind::Cube) => SamplerKind::CubeShadow,
            (true, _) => return Err(error(1, "a depth comparison with this image")),
        };
        let source = SampleSource::Sampler(smp_set, smp_binding);
        let texels = self.m.texels(ty);
        let sampler = self.get_sampler(img_set, img_binding, source, kind, texels);
        Ok((sampler, kind))
    }

    /// OpImageSample{,Proj}{,Dref}{Implicit,Explicit}Lod (87..=94), OpImageGather
    /// (96) and OpImageDrefGather (97) as calls of the functions with all of
    /// their operands.
    fn emit_sample(&mut self, ins: &Insn, ctx: &mut Ctx<'_>, indent: &str) -> Result<()> {
        let (op, w) = (ins.op, &ins.words);
        let (ty_id, res, image, position) = (w[0], w[1], w[2], w[3]);
        let gathers = matches!(op, 96 | 97);
        let projects = matches!(op, 91..=94);
        let compares = matches!(op, 89 | 90 | 93 | 94 | 97);
        let (sampler, kind) = self.sampler_of(image, compares, ty_id, &ctx.env)?;

        // The vector can be larger than needed. What is behind the last
        // coordinate divides them all.
        let (position, position_ty) = self.val_expr(position, &ctx.env)?;
        let (have, need) = (self.m.vec_len(position_ty), kind.coordinates() as u32);
        let arrays = matches!(
            kind,
            SamplerKind::Tex2DArray | SamplerKind::Tex2DArrayShadow
        );
        let cubes = matches!(kind, SamplerKind::Cube | SamplerKind::CubeShadow);
        if have < need + u32::from(projects) || projects && (arrays || cubes) {
            return Err(error(1, "wrong number of texture coordinates"));
        }
        let mut place = match have == need {
            true => position.clone(),
            false => format!("({position}).{}", &"xyzw"[..need as usize]),
        };
        let mut operands = &w[4..];
        let divide = |value: String| match projects {
            true => format!("({value} / ({position}).{})", COMP_CHARS[need as usize]),
            false => value,
        };
        place = divide(place);
        let mut reference = None;
        if compares {
            let (&id, rest) = operands
                .split_first()
                .ok_or_else(|| error(1, "missing depth to compare with"))?;
            operands = rest;
            reference = Some(divide(format!("({})", self.val_expr(id, &ctx.env)?.0)));
        }
        let mut component = None;
        if op == 96 {
            let (&id, rest) = operands
                .split_first()
                .ok_or_else(|| error(1, "missing component of a gather"))?;
            operands = rest;
            component = Some(self.val_expr(id, &ctx.env)?.0);
        }

        let mut operands = ImageOperands::new(operands);
        let values = |this: &mut Self, ids: Option<&[u32]>| -> Result<Vec<String>> {
            let ids = ids.unwrap_or(&[]).iter();
            ids.map(|&id| Ok(this.val_expr(id, &ctx.env)?.0)).collect()
        };
        let bias = values(self, operands.many(BIAS)?)?;
        let level = values(self, operands.many(LOD)?)?;
        let steps = values(self, operands.many(GRAD)?)?;
        let moved = operands.many(CONST_OFFSET)?;
        // Only a gather can have texels that are not constant, but the ones
        // that are look the same.
        let moved = match (moved, gathers) {
            (None, true) => operands.many(OFFSET)?,
            _ => moved,
        };
        let moved = values(self, moved)?;
        operands.end("a lookup")?;

        let mut name = String::from("texture");
        let mut args = vec![sampler];
        if gathers {
            name.push_str("Gather");
            args.push(place);
            args.extend(reference);
        } else {
            args.push(match reference {
                Some(reference) => format!("vec{}({place}, {reference})", need + 1),
                None => place,
            });
        }
        // A level that is not there stands for the first one.
        if !steps.is_empty() {
            name.push_str("Grad");
        } else if !level.is_empty() {
            name.push_str("Lod");
        }
        args.extend(level.into_iter().chain(steps));
        if !moved.is_empty() {
            name.push_str("Offset");
        }
        args.extend(moved.into_iter().chain(bias).chain(component));
        let t = self.fresh_tmp("tx");
        let ty = self.m.glsl_type(ty_id, &mut self.structs)?;
        let _ = writeln!(self.body, "{indent}{ty} {t} = {name}({});", args.join(", "));
        ctx.env.insert(res, Val::Expr(t, ty_id));
        Ok(())
    }

    fn emit_value_insn(
        &mut self,
        ins: &Insn,
        env: &HashMap<u32, Val>,
    ) -> Result<(u32, u32, String)> {
        let w = &ins.words;
        let (ty_id, res) = (w[0], w[1]);
        let expr = match ins.op {
            12 if w.len() >= 4 && Some(w[2]) == self.m.glsl450 => {
                // OpExtInst GLSL.std.450
                let ext = w[3];
                let args: Vec<String> = w[4..]
                    .iter()
                    .map(|&a| Ok(self.val_expr(a, env)?.0))
                    .collect::<Result<_>>()?;
                match ext {
                    1 | 2 => format!("round({})", args[0]),
                    3 => format!("(sign({0}) * floor(abs({0})))", args[0]),
                    4 | 5 => format!("abs({})", args[0]),
                    6 | 7 => format!("sign({})", args[0]),
                    8 => format!("floor({})", args[0]),
                    9 => format!("(-floor(-({})))", args[0]),
                    10 => format!("fract({})", args[0]),
                    11 => format!("(({}) * 0.017453292519943295)", args[0]),
                    12 => format!("(({}) * 57.29577951308232)", args[0]),
                    13 => format!("sin({})", args[0]),
                    14 => format!("cos({})", args[0]),
                    15 => format!("(sin({0}) / cos({0}))", args[0]),
                    16 => format!("asin({})", args[0]),
                    17 => format!("acos({})", args[0]),
                    18 => format!("atan({})", args[0]),
                    19..=24 => {
                        let name = ["sinh", "cosh", "tanh", "asinh", "acosh", "atanh"];
                        format!("{}({})", name[ext as usize - 19], args[0])
                    }
                    25 => format!("atan({}, {})", args[0], args[1]),
                    26 => format!("pow({}, {})", args[0], args[1]),
                    27 => format!("exp({})", args[0]),
                    28 => format!("log({})", args[0]),
                    29 => format!("exp2({})", args[0]),
                    30 => format!("log2({})", args[0]),
                    31 => format!("sqrt({})", args[0]),
                    32 => format!("inversesqrt({})", args[0]),
                    33 => format!("determinant({})", args[0]),
                    34 => format!("inverse({})", args[0]),
                    37..=39 | 79 => format!("min({}, {})", args[0], args[1]),
                    40..=42 | 80 => format!("max({}, {})", args[0], args[1]),
                    43..=45 | 81 => format!("clamp({}, {}, {})", args[0], args[1], args[2]),
                    46 => format!("mix({}, {}, {})", args[0], args[1], args[2]),
                    48 => format!("step({}, {})", args[0], args[1]),
                    49 => format!("smoothstep({}, {}, {})", args[0], args[1], args[2]),
                    50 => format!("((({}) * ({})) + ({}))", args[0], args[1], args[2]),
                    53 => {
                        let exponent = self.integers(w[5], true, env)?;
                        format!("ldexp({}, {exponent})", args[0])
                    }
                    54 => format!("packSnorm4x8({})", args[0]),
                    55 => format!("packUnorm4x8({})", args[0]),
                    56 => format!("packSnorm2x16({})", args[0]),
                    57 => format!("packUnorm2x16({})", args[0]),
                    58 => format!("packHalf2x16({})", args[0]),
                    60..=64 => {
                        let name = ["Snorm2x16", "Unorm2x16", "Half2x16", "Snorm4x8", "Unorm4x8"];
                        let word = self.integers(w[4], false, env)?;
                        format!("unpack{}({word})", name[ext as usize - 60])
                    }
                    66 => format!("length({})", args[0]),
                    67 => format!("distance({}, {})", args[0], args[1]),
                    68 => format!("cross({}, {})", args[0], args[1]),
                    69 => format!("normalize({})", args[0]),
                    70 => format!(
                        "(dot({2}, {1}) < 0.0 ? ({0}) : (-({0})))",
                        args[0], args[1], args[2]
                    ),
                    71 => format!("(({0}) - (2.0 * dot({1}, {0}) * ({1})))", args[0], args[1]),
                    72 => format!("refract({}, {}, {})", args[0], args[1], args[2]),
                    73..=75 => {
                        // FindILsb, FindSMsb and FindUMsb
                        let bits = self.integers(w[4], ext == 74, env)?;
                        let name = if ext == 73 { "findLSB" } else { "findMSB" };
                        self.to_integers(format!("{name}({bits})"), true, ty_id)
                    }
                    _ => return Err(error(ext as usize, "unsupported GLSL.std.450 opcode")),
                }
            }
            77 if w.len() == 4 => {
                // OpVectorExtractDynamic
                let (v, vt) = self.val_expr(w[2], env)?;
                let (idx, _) = self.val_expr(w[3], env)?;
                let n = self.m.vec_len(vt);
                let mut expr = format!("({v}).{}", COMP_CHARS[(n - 1) as usize]);
                for k in (0..n - 1).rev() {
                    expr = format!(
                        "((int({idx}) == {k}) ? ({v}).{} : {expr})",
                        COMP_CHARS[k as usize]
                    );
                }
                expr
            }
            78 if w.len() == 5 => {
                // OpVectorInsertDynamic
                let (v, _) = self.val_expr(w[2], env)?;
                let (comp, _) = self.val_expr(w[3], env)?;
                let (idx, _) = self.val_expr(w[4], env)?;
                let n = self.m.vec_len(ty_id);
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let parts: Vec<String> = (0..n as usize)
                    .map(|k| format!("((int({idx}) == {k}) ? ({comp}) : ({v}).{})", COMP_CHARS[k]))
                    .collect();
                format!("{dt}({})", parts.join(", "))
            }
            79 if w.len() >= 4 => {
                // OpVectorShuffle
                let (v1, t1) = self.val_expr(w[2], env)?;
                let (v2, _) = self.val_expr(w[3], env)?;
                let n1 = self.m.vec_len(t1);
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let mut parts = Vec::with_capacity(w.len() - 4);
                for &idx in &w[4..] {
                    if idx == u32::MAX {
                        parts.push(format!("{v1}.x"));
                    } else if idx < n1 {
                        parts.push(format!("{v1}.{}", COMP_CHARS[idx as usize]));
                    } else {
                        parts.push(format!("{v2}.{}", COMP_CHARS[(idx - n1) as usize]));
                    }
                }
                format!("{dt}({})", parts.join(", "))
            }
            80 => {
                // OpCompositeConstruct
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let parts: Vec<String> = w[2..]
                    .iter()
                    .map(|&a| Ok(self.val_expr(a, env)?.0))
                    .collect::<Result<_>>()?;
                format!("{dt}({})", parts.join(", "))
            }
            81 if w.len() >= 4 => {
                // OpCompositeExtract
                let (mut cur, mut ct) = self.val_expr(w[2], env)?;
                for &idx in &w[3..] {
                    match self.m.types.get(&ct).cloned() {
                        Some(Ty::Vec(et, _)) => {
                            let _ = write!(cur, ".{}", COMP_CHARS[idx as usize]);
                            ct = et;
                        }
                        Some(Ty::Mat(col, _)) => {
                            if self.m.is_non_square_mat(ct) {
                                let _ = write!(cur, "._c{idx}");
                            } else {
                                let _ = write!(cur, "[{idx}]");
                            }
                            ct = col;
                        }
                        Some(Ty::Struct(fields)) => {
                            let _ = write!(cur, "._m{idx}");
                            ct = fields[idx as usize];
                        }
                        Some(Ty::Array { elem, .. }) => {
                            let _ = write!(cur, "[{idx}]");
                            ct = elem;
                        }
                        _ => return Err(error(1, "unsupported OpCompositeExtract")),
                    }
                }
                cur
            }
            82 if w.len() >= 5 => {
                // OpCompositeInsert
                let (obj, _) = self.val_expr(w[2], env)?;
                let (comp, _) = self.val_expr(w[3], env)?;
                let idxs = &w[4..];
                self.emit_composite_insert(ty_id, &comp, &obj, idxs)?
            }
            84 if w.len() == 3 => {
                // OpTranspose
                let (m, mt) = self.val_expr(w[2], env)?;
                let Some((cols, rows)) = self.m.mat_dims(mt) else {
                    return Err(error(1, "OpTranspose expects matrix operand"));
                };
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let out_cols: Vec<String> = (0..rows)
                    .map(|r| {
                        let ch = COMP_CHARS[r as usize];
                        let elems: Vec<String> = (0..cols)
                            .map(|c| format!("{}.{ch}", mat_col_access(&m, cols, rows, c)))
                            .collect();
                        format!("vec{cols}({})", elems.join(", "))
                    })
                    .collect();
                format!("{dt}({})", out_cols.join(", "))
            }
            116 if w.len() == 3 => {
                // OpQuantizeToF16. What is too small for a normal number is zero.
                let (x, _) = self.val_expr(w[2], env)?;
                let one = |x: &str| {
                    let half = format!("unpackHalf2x16(packHalf2x16(vec2({x}, 0.0))).x");
                    let zero = format!("uintBitsToFloat(floatBitsToUint({x}) & 0x80000000u)");
                    format!("((abs({x}) < 6.103515625e-5) ? {zero} : {half})")
                };
                match self.m.vec_len(ty_id) {
                    1 => one(&x),
                    n => {
                        let lanes = COMP_CHARS[..n as usize].iter();
                        let lanes: Vec<_> = lanes.map(|c| one(&format!("({x}).{c}"))).collect();
                        format!("vec{n}({})", lanes.join(", "))
                    }
                }
            }
            109..=112 => {
                let (x, _) = self.val_expr(w[2], env)?;
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                format!("{dt}({x})")
            }
            124 => {
                // OpBitcast
                let (x, st) = self.val_expr(w[2], env)?;
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let src_int = self.m.is_int_or_ivec(st);
                let dst_int = self.m.is_int_or_ivec(ty_id);
                match (src_int, dst_int) {
                    (None, Some(false)) => format!("floatBitsToUint({x})"),
                    (None, Some(true)) => format!("floatBitsToInt({x})"),
                    (Some(false), None) => format!("uintBitsToFloat({x})"),
                    (Some(true), None) => format!("intBitsToFloat({x})"),
                    (Some(_), Some(_)) => format!("{dt}({x})"),
                    _ => x,
                }
            }
            126 | 127 => {
                let (x, _) = self.val_expr(w[2], env)?;
                format!("(-({x}))")
            }
            128 | 130 | 132 | 134 | 135 | 137 | 138 => {
                // Integer arithmetic: normalize signedness if SPIR-V mixes int/uint.
                let (mut a, at) = self.val_expr(w[2], env)?;
                let (mut b, bt) = self.val_expr(w[3], env)?;
                let want_signed = match ins.op {
                    134 | 137 => Some(false),
                    135 | 138 => Some(true),
                    _ => self.m.is_int_or_ivec(ty_id),
                };
                if let Some(ws) = want_signed {
                    if self.m.is_int_or_ivec(at) != Some(ws) {
                        a = int_cast(&a, self.m.vec_len(at), ws);
                    }
                    if self.m.is_int_or_ivec(bt) != Some(ws) {
                        b = int_cast(&b, self.m.vec_len(bt), ws);
                    }
                }
                let sym = match ins.op {
                    128 => "+",
                    130 => "-",
                    132 => "*",
                    134 | 135 => "/",
                    137 | 138 => "%",
                    _ => unreachable!(),
                };
                let mut res_e = format!("({a} {sym} {b})");
                if let (Some(ws), Some(ds)) = (want_signed, self.m.is_int_or_ivec(ty_id))
                    && ws != ds
                {
                    res_e = int_cast(&res_e, self.m.vec_len(ty_id), ds);
                }
                res_e
            }
            139 => {
                // OpSMod: the result has the sign of the divisor, while `%`
                // here gives that of the dividend.
                let (mut a, at) = self.val_expr(w[2], env)?;
                let (mut b, bt) = self.val_expr(w[3], env)?;
                if self.m.is_int_or_ivec(at) != Some(true) {
                    a = int_cast(&a, self.m.vec_len(at), true);
                }
                if self.m.is_int_or_ivec(bt) != Some(true) {
                    b = int_cast(&b, self.m.vec_len(bt), true);
                }
                let rem = format!("({a} % {b})");
                let res_e = match self.m.const_u32(w[3]).map(|d| d as i32) {
                    Some(d) if d > 0 && d.count_ones() == 1 => format!("({a} & {})", d - 1),
                    Some(d) if d > 0 => format!("({rem} + ({b} & ({rem} >> 31u)))"),
                    _ => format!("({rem} + ({b} & ((({rem} ^ {b}) & ({rem} | (-{rem}))) >> 31u)))"),
                };
                if self.m.is_int_or_ivec(ty_id) == Some(false) {
                    int_cast(&res_e, self.m.vec_len(ty_id), false)
                } else {
                    res_e
                }
            }
            129 | 131 | 133 | 136 | 142 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                let sym = match ins.op {
                    129 => "+",
                    131 => "-",
                    133 | 142 => "*",
                    136 => "/",
                    _ => unreachable!(),
                };
                format!("({a} {sym} {b})")
            }
            140 => {
                // OpFRem: a - b * trunc(a / b)
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                format!("(({a}) - ({b}) * (sign(({a}) / ({b})) * floor(abs(({a}) / ({b})))))")
            }
            143 => {
                // OpMatrixTimesScalar
                let (a, at) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let (cols, rows) = self.m.mat_dims(at).unwrap_or((4, 4));
                let parts: Vec<String> = (0..cols)
                    .map(|c| format!("({} * {b})", mat_col_access(&a, cols, rows, c)))
                    .collect();
                format!("{dt}({})", parts.join(", "))
            }
            144 => {
                // OpVectorTimesMatrix: vecR * matCxR -> vecC
                let (v, _) = self.val_expr(w[2], env)?;
                let (m, mt) = self.val_expr(w[3], env)?;
                if let Some((cols, rows)) = self.m.mat_dims(mt)
                    && cols != rows
                {
                    let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let parts: Vec<String> = (0..cols)
                        .map(|c| format!("dot({v}, ({m})._c{c})"))
                        .collect();
                    format!("{dt}({})", parts.join(", "))
                } else {
                    format!("({v} * {m})")
                }
            }
            145 => {
                // OpMatrixTimesVector: matCxR * vecC -> vecR
                let (m, mt) = self.val_expr(w[2], env)?;
                let (v, _) = self.val_expr(w[3], env)?;
                if let Some((cols, rows)) = self.m.mat_dims(mt)
                    && cols != rows
                {
                    let terms: Vec<String> = (0..cols as usize)
                        .map(|c| format!("(({m})._c{c} * ({v}).{})", COMP_CHARS[c]))
                        .collect();
                    format!("({})", terms.join(" + "))
                } else {
                    format!("({m} * {v})")
                }
            }
            146 => {
                // OpMatrixTimesMatrix: matKxR * matCxK -> matCxR
                let (a, at) = self.val_expr(w[2], env)?;
                let (b, bt) = self.val_expr(w[3], env)?;
                let a_dims = self.m.mat_dims(at);
                let b_dims = self.m.mat_dims(bt);
                if let (Some((a_cols, a_rows)), Some((b_cols, b_rows))) = (a_dims, b_dims)
                    && (a_cols != a_rows || b_cols != b_rows || self.m.is_non_square_mat(ty_id))
                {
                    let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let out_cols: Vec<String> = (0..b_cols)
                        .map(|c| {
                            let bcol = mat_col_access(&b, b_cols, b_rows, c);
                            let terms: Vec<String> = (0..a_cols as usize)
                                .map(|k| {
                                    let acol = mat_col_access(&a, a_cols, a_rows, k as u32);
                                    format!("({acol} * ({bcol}).{})", COMP_CHARS[k])
                                })
                                .collect();
                            format!("({})", terms.join(" + "))
                        })
                        .collect();
                    format!("{dt}({})", out_cols.join(", "))
                } else {
                    format!("({a} * {b})")
                }
            }
            147 => {
                // OpOuterProduct: vecR x vecC -> matCxR
                let (u, _) = self.val_expr(w[2], env)?;
                let (v, _) = self.val_expr(w[3], env)?;
                let Some((cols, _)) = self.m.mat_dims(ty_id) else {
                    return Err(error(1, "OpOuterProduct expects matrix result type"));
                };
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let parts: Vec<String> = (0..cols as usize)
                    .map(|c| format!("(({u}) * ({v}).{})", COMP_CHARS[c]))
                    .collect();
                format!("{dt}({})", parts.join(", "))
            }
            141 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                format!("mod({a}, {b})")
            }
            148 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                format!("dot({a}, {b})")
            }
            154 => format!("any({})", self.val_expr(w[2], env)?.0),
            155 => format!("all({})", self.val_expr(w[2], env)?.0),
            156 | 157 => {
                // OpIsNan (156) / OpIsInf (157) via exact IEEE-754 bit pattern.
                let (x, xt) = self.val_expr(w[2], env)?;
                let n = self.m.vec_len(xt);
                let op_sym = if ins.op == 156 { ">" } else { "==" };
                if n == 1 {
                    format!("((floatBitsToUint({x}) & 0x7fffffffu) {op_sym} 0x7f800000u)")
                } else {
                    let lanes: Vec<String> = (0..n as usize)
                        .map(|k| {
                            let ch = COMP_CHARS[k];
                            format!(
                                "((floatBitsToUint(({x}).{ch}) & 0x7fffffffu) {op_sym} 0x7f800000u)"
                            )
                        })
                        .collect();
                    format!("bvec{n}({})", lanes.join(", "))
                }
            }
            164 | 165 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                if self.m.vec_len(ty_id) > 1 {
                    let fn_name = if ins.op == 164 { "equal" } else { "notEqual" };
                    format!("{fn_name}({a}, {b})")
                } else if let (Some(ab), Some(bb)) = (parse_const_bool(&a), parse_const_bool(&b)) {
                    let r = if ins.op == 164 { ab == bb } else { ab != bb };
                    if r { "true" } else { "false" }.to_string()
                } else {
                    let sym = if ins.op == 164 { "==" } else { "!=" };
                    format!("({a} {sym} {b})")
                }
            }
            // SPIR-V logical operations on vectors are component-wise.
            // GLSL && and || take scalars, including in division guards.
            166 | 167 if self.m.vec_len(ty_id) > 1 => {
                let [_, _, lhs, rhs] = w.as_slice() else {
                    return Err(error(1, "invalid vector logical operands"));
                };
                let (a, at) = self.val_expr(*lhs, env)?;
                let (b, bt) = self.val_expr(*rhs, env)?;
                let n = self.m.vec_len(ty_id) as usize;
                if at != ty_id
                    || bt != ty_id
                    || n > COMP_CHARS.len()
                    || !matches!(self.m.types.get(&ty_id), Some(Ty::Vec(t, _))
                        if matches!(self.m.types.get(t), Some(Ty::Scalar(ScalarTy::Bool))))
                {
                    return Err(error(1, "invalid vector logical type"));
                }
                let op = if ins.op == 166 { "||" } else { "&&" };
                let lanes = COMP_CHARS[..n]
                    .iter()
                    .map(|ch| format!("(({a}).{ch} {op} ({b}).{ch})"))
                    .collect::<Vec<_>>();
                format!("bvec{n}({})", lanes.join(", "))
            }
            166 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                match (parse_const_bool(&a), parse_const_bool(&b)) {
                    (Some(true), _) | (_, Some(true)) => "true".to_string(),
                    (Some(false), _) => b,
                    (_, Some(false)) => a,
                    _ => format!("({a} || {b})"),
                }
            }
            167 => {
                let (a, _) = self.val_expr(w[2], env)?;
                let (b, _) = self.val_expr(w[3], env)?;
                match (parse_const_bool(&a), parse_const_bool(&b)) {
                    (Some(false), _) | (_, Some(false)) => "false".to_string(),
                    (Some(true), _) => b,
                    (_, Some(true)) => a,
                    _ => format!("({a} && {b})"),
                }
            }
            168 => {
                let (a, _) = self.val_expr(w[2], env)?;
                if self.m.vec_len(ty_id) > 1 {
                    format!("not({a})")
                } else {
                    match parse_const_bool(&a) {
                        Some(v) => if !v { "true" } else { "false" }.to_string(),
                        None => format!("(!({a}))"),
                    }
                }
            }
            169 => {
                // OpSelect (scalar or component-wise vector)
                let (c, ct) = self.val_expr(w[2], env)?;
                let (y, _) = self.val_expr(w[3], env)?;
                let (n, _) = self.val_expr(w[4], env)?;
                let cl = self.m.vec_len(ct);
                if cl == 1 {
                    match parse_const_bool(&c) {
                        Some(true) => y,
                        Some(false) => n,
                        None if y == n => y,
                        None => format!("({c} ? {y} : {n})"),
                    }
                } else {
                    let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                    let parts: Vec<String> = (0..cl as usize)
                        .map(|k| {
                            let ch = COMP_CHARS[k];
                            format!("({c}.{ch} ? {y}.{ch} : {n}.{ch})")
                        })
                        .collect();
                    format!("{dt}({})", parts.join(", "))
                }
            }
            170..=191 => {
                let (mut a, at) = self.val_expr(w[2], env)?;
                let (mut b, bt) = self.val_expr(w[3], env)?;
                if (170..=179).contains(&ins.op) {
                    let want_signed = match ins.op {
                        172 | 174 | 176 | 178 => Some(false),
                        173 | 175 | 177 | 179 => Some(true),
                        _ => self.m.is_int_or_ivec(at).or(self.m.is_int_or_ivec(bt)),
                    };
                    if let Some(ws) = want_signed {
                        if self.m.is_int_or_ivec(at) != Some(ws) {
                            a = int_cast(&a, self.m.vec_len(at), ws);
                        }
                        if self.m.is_int_or_ivec(bt) != Some(ws) {
                            b = int_cast(&b, self.m.vec_len(bt), ws);
                        }
                    }
                }
                if self.m.vec_len(at) > 1 {
                    let fn_name = match ins.op {
                        170 | 180 | 181 => "equal",
                        171 | 182 | 183 => "notEqual",
                        172 | 173 | 186 | 187 => "greaterThan",
                        174 | 175 | 190 | 191 => "greaterThanEqual",
                        176 | 177 | 184 | 185 => "lessThan",
                        178 | 179 | 188 | 189 => "lessThanEqual",
                        _ => unreachable!(),
                    };
                    format!("{fn_name}({a}, {b})")
                } else if (170..=179).contains(&ins.op)
                    && let (Some(ai), Some(bi)) = (parse_const_i64(&a), parse_const_i64(&b))
                {
                    let (as_, bs) = (ai as i32, bi as i32);
                    let (au, bu) = (ai as u32, bi as u32);
                    let r = match ins.op {
                        170 => au == bu,
                        171 => au != bu,
                        172 => au > bu,
                        173 => as_ > bs,
                        174 => au >= bu,
                        175 => as_ >= bs,
                        176 => au < bu,
                        177 => as_ < bs,
                        178 => au <= bu,
                        179 => as_ <= bs,
                        _ => unreachable!(),
                    };
                    if r { "true" } else { "false" }.to_string()
                } else {
                    let sym = cmp_sym(ins.op).ok_or_else(|| error(1, "unsupported compare"))?;
                    format!("({a} {sym} {b})")
                }
            }
            194 => {
                // OpShiftRightLogical
                let (a, at) = self.val_expr(w[2], env)?;
                let (b, bt) = self.val_expr(w[3], env)?;
                let n = self.m.vec_len(ty_id);
                let bu = int_cast(&b, self.m.vec_len(bt), false);
                let au = if self.m.is_int_or_ivec(at) == Some(false) {
                    a
                } else {
                    int_cast(&a, n, false)
                };
                let shifted = format!("({au} >> {bu})");
                if self.m.is_int_or_ivec(ty_id) == Some(true) {
                    int_cast(&shifted, n, true)
                } else {
                    shifted
                }
            }
            195 => {
                // OpShiftRightArithmetic
                let (a, at) = self.val_expr(w[2], env)?;
                let (b, bt) = self.val_expr(w[3], env)?;
                let n = self.m.vec_len(ty_id);
                let bu = int_cast(&b, self.m.vec_len(bt), false);
                let ai = if self.m.is_int_or_ivec(at) == Some(true) {
                    a
                } else {
                    int_cast(&a, n, true)
                };
                let shifted = format!("({ai} >> {bu})");
                if self.m.is_int_or_ivec(ty_id) == Some(false) {
                    int_cast(&shifted, n, false)
                } else {
                    shifted
                }
            }
            196 => {
                // OpShiftLeftLogical
                let (mut a, at) = self.val_expr(w[2], env)?;
                let (b, bt) = self.val_expr(w[3], env)?;
                let n = self.m.vec_len(ty_id);
                let bu = int_cast(&b, self.m.vec_len(bt), false);
                if let Some(ds) = self.m.is_int_or_ivec(ty_id)
                    && self.m.is_int_or_ivec(at) != Some(ds)
                {
                    a = int_cast(&a, n, ds);
                }
                format!("({a} << {bu})")
            }
            197..=199 => {
                let (mut a, at) = self.val_expr(w[2], env)?;
                let (mut b, bt) = self.val_expr(w[3], env)?;
                if let Some(ds) = self.m.is_int_or_ivec(ty_id) {
                    if self.m.is_int_or_ivec(at) != Some(ds) {
                        a = int_cast(&a, self.m.vec_len(at), ds);
                    }
                    if self.m.is_int_or_ivec(bt) != Some(ds) {
                        b = int_cast(&b, self.m.vec_len(bt), ds);
                    }
                }
                let sym = match ins.op {
                    197 => "|",
                    198 => "^",
                    199 => "&",
                    _ => unreachable!(),
                };
                format!("({a} {sym} {b})")
            }
            200 => {
                // OpNot
                let (a, at) = self.val_expr(w[2], env)?;
                let n = self.m.vec_len(ty_id);
                let au = if self.m.is_int_or_ivec(at) == Some(false) {
                    a
                } else {
                    int_cast(&a, n, false)
                };
                let flipped = if n == 1 {
                    format!("({au} ^ 0xFFFFFFFFu)")
                } else {
                    format!("({au} ^ uvec{n}(0xFFFFFFFFu))")
                };
                if self.m.is_int_or_ivec(ty_id) == Some(true) {
                    int_cast(&flipped, n, true)
                } else {
                    flipped
                }
            }
            201 if w.len() == 6 => {
                // OpBitFieldInsert
                let signed = self.m.is_int_or_ivec(ty_id) == Some(true);
                let base = self.integers(w[2], signed, env)?;
                let insert = self.integers(w[3], signed, env)?;
                let offset = self.integers(w[4], true, env)?;
                let count = self.integers(w[5], true, env)?;
                format!("bitfieldInsert({base}, {insert}, {offset}, {count})")
            }
            202 | 203 if w.len() == 5 => {
                // OpBitFieldSExtract, OpBitFieldUExtract
                let signed = ins.op == 202;
                let base = self.integers(w[2], signed, env)?;
                let offset = self.integers(w[3], true, env)?;
                let count = self.integers(w[4], true, env)?;
                let bits = format!("bitfieldExtract({base}, {offset}, {count})");
                self.to_integers(bits, signed, ty_id)
            }
            204 if w.len() == 3 => {
                // OpBitReverse
                let signed = self.m.is_int_or_ivec(ty_id) == Some(true);
                format!("bitfieldReverse({})", self.integers(w[2], signed, env)?)
            }
            205 if w.len() == 3 => {
                // OpBitCount
                let count = format!("bitCount({})", self.integers(w[2], false, env)?);
                self.to_integers(count, true, ty_id)
            }
            // Four pixels at a time have their differences, each row and column
            // its own. That is fine enough for OpDPdxFine (210) and the others,
            // and the coarse ones (213..=215) leave it open.
            207 | 210 | 213 => format!("dFdx({})", self.val_expr(w[2], env)?.0),
            208 | 211 | 214 => format!("dFdy({})", self.val_expr(w[2], env)?.0),
            209 | 212 | 215 => format!("fwidth({})", self.val_expr(w[2], env)?.0),
            other => return Err(error(other as usize, "unsupported SPIR-V opcode")),
        };
        Ok((ty_id, res, expr))
    }

    fn emit_composite_insert(
        &mut self,
        ty_id: u32,
        comp: &str,
        obj: &str,
        idxs: &[u32],
    ) -> Result<String> {
        let Some((&first, rest)) = idxs.split_first() else {
            return Ok(obj.to_string());
        };
        match self.m.types.get(&ty_id).cloned() {
            Some(Ty::Vec(_, n)) => {
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let parts: Vec<String> = (0..n)
                    .map(|k| {
                        if k == first {
                            obj.to_string()
                        } else {
                            format!("({comp}).{}", COMP_CHARS[k as usize])
                        }
                    })
                    .collect();
                Ok(format!("{dt}({})", parts.join(", ")))
            }
            Some(Ty::Mat(ct, cols)) => {
                let rows = self.m.vec_len(ct);
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let mut parts = Vec::with_capacity(cols as usize);
                for c in 0..cols {
                    let cur_col = mat_col_access(comp, cols, rows, c);
                    if c == first {
                        if rest.is_empty() {
                            parts.push(obj.to_string());
                        } else {
                            parts.push(self.emit_composite_insert(ct, &cur_col, obj, rest)?);
                        }
                    } else {
                        parts.push(cur_col);
                    }
                }
                Ok(format!("{dt}({})", parts.join(", ")))
            }
            Some(Ty::Struct(fields)) => {
                let dt = self.m.glsl_type(ty_id, &mut self.structs)?;
                let mut parts = Vec::with_capacity(fields.len());
                for (fi, &ft) in fields.iter().enumerate() {
                    let cur_f = format!("({comp})._m{fi}");
                    if fi as u32 == first {
                        if rest.is_empty() {
                            parts.push(obj.to_string());
                        } else {
                            parts.push(self.emit_composite_insert(ft, &cur_f, obj, rest)?);
                        }
                    } else {
                        parts.push(cur_f);
                    }
                }
                Ok(format!("{dt}({})", parts.join(", ")))
            }
            _ => Err(error(1, "unsupported OpCompositeInsert type")),
        }
    }

    /// The shader without the line that has its version.
    #[allow(clippy::type_complexity)]
    fn finish(
        mut self,
    ) -> Result<(
        String,
        Vec<SpirvSampler>,
        BTreeMap<(u32, u32), SamplerKind>,
        Vec<(u32, u8, bool)>,
    )> {
        // Initialize all Private globals as `main()` locals.
        let mut priv_decls = String::new();
        for g in &self.m.globals {
            if g.sc == 6 {
                let name = format!("_p{}", g.id);
                let decl = self.m.glsl_var_decl(g.pointee, &name, &mut self.structs)?;
                if matches!(self.m.types.get(&g.pointee), Some(Ty::Array { .. })) {
                    let _ = writeln!(priv_decls, "    {decl};");
                    if let Some(init_id) = g.init {
                        let saved = std::mem::take(&mut self.body);
                        self.emit_init_assign(&name, g.pointee, init_id, "    ")?;
                        priv_decls.push_str(&self.body);
                        self.body = saved;
                    }
                } else if let Some(init_id) = g.init {
                    let iv = self.m.const_expr(init_id, &mut self.structs)?;
                    let _ = writeln!(priv_decls, "    {decl} = {iv};");
                } else {
                    let _ = writeln!(priv_decls, "    {decl};");
                }
            }
        }
        let empty = HashMap::new();
        self.emit_call(self.m.entry_id, &[], &empty, None, "    ", false)?;

        let mut out = String::new();
        if self.m.stage == Stage::Fragment
            && self
                .m
                .globals
                .iter()
                .any(|g| g.sc == 3 && self.m.dec(g.id).is_some_and(|d| d.index.is_some()))
        {
            out.push_str("#extension GL_EXT_blend_func_extended : require\n");
        }
        out.push_str("precision highp float;\nprecision highp int;\n");
        for s in self.structs.mat_structs.values() {
            out.push_str(s);
        }
        for s in self.structs.user_structs.values() {
            out.push_str(s);
        }
        // Emit texture-size sysval uniforms for OpImageQuerySizeLod / OpImageQuerySize.
        for &(set, binding) in self.tex_sizes.keys() {
            let _ = writeln!(out, "uniform uvec3 _ts{set}_{binding};");
        }
        for &(set, binding) in self.tex_levels.keys() {
            let _ = writeln!(out, "uniform uint _tl{set}_{binding};");
        }
        // Emit UBO declarations.
        for plan in self.ubo_plans.values() {
            if plan.use_push {
                for &slot in &plan.push_slots {
                    let _ = writeln!(
                        out,
                        "uniform vec4 _u{}_{}_{};",
                        plan.set, plan.binding, slot
                    );
                }
            } else if let Some((mat_len, mat_cols)) = plan.mat_array {
                let _ = writeln!(
                    out,
                    "layout(std140) uniform _U{}_{} {{ mat{} _u{}_{}[{}]; }};",
                    plan.set, plan.binding, mat_cols, plan.set, plan.binding, mat_len
                );
            } else {
                let _ = writeln!(
                    out,
                    "layout(std140) uniform _U{}_{} {{ vec4 _u{}_{}[{}]; }};",
                    plan.set, plan.binding, plan.set, plan.binding, plan.total_vec4
                );
            }
        }
        // Emit sampler declarations.
        for s in &self.samplers {
            let ty = sampler_type(s.kind, s.texels);
            let _ = writeln!(out, "uniform highp {ty} {};", s.name);
        }
        // Emit inputs and outputs.
        let mut inputs = Vec::new();
        for g in &self.m.globals {
            let d = self.m.dec(g.id).cloned().unwrap_or_default();
            if d.builtin.is_some() || self.m.is_per_vertex(g.pointee) {
                continue;
            }
            if g.sc == 1 {
                let loc = d.location.unwrap_or(0);
                let flat = if d.flat { "flat " } else { "" };
                let t = self.m.glsl_type(g.pointee, &mut self.structs)?;
                let name = match self.m.stage {
                    Stage::Vertex => {
                        let comps = self.m.vec_len(g.pointee) as u8;
                        let is_int = self.m.is_int_or_ivec(g.pointee).is_some();
                        inputs.push((loc, comps, is_int));
                        format!("_a{loc}")
                    }
                    _ => format!("_v{loc}"),
                };
                // Only what a fragment shader reads can be stored with fewer bits.
                let coarse = d.relaxed && !d.flat && self.m.stage == Stage::Fragment;
                let precision = if coarse { "mediump " } else { "" };
                let _ = writeln!(
                    out,
                    "layout(location = {loc}) {flat}in {precision}{t} {name};"
                );
            } else if g.sc == 3 {
                let loc = d.location.unwrap_or(0);
                let flat = if d.flat { "flat " } else { "" };
                let t = self.m.glsl_type(g.pointee, &mut self.structs)?;
                let idx = d.index.unwrap_or(0);
                let name = match self.m.stage {
                    Stage::Vertex => format!("_v{loc}"),
                    _ if idx == 0 => format!("_o{loc}"),
                    _ => format!("_o{loc}_{idx}"),
                };
                if self.m.stage == Stage::Fragment && d.index.is_some() {
                    let _ = writeln!(
                        out,
                        "layout(location = {loc}, index = {idx}) {flat}out {t} {name};"
                    );
                } else {
                    let _ = writeln!(out, "layout(location = {loc}) {flat}out {t} {name};");
                }
            }
        }
        out.push_str("void main() {\n");
        if self.m.stage == Stage::Vertex {
            out.push_str("    vec4 _pos = vec4(0.0, 0.0, 0.0, 1.0);\n");
        }
        out.push_str(&priv_decls);
        out.push_str(&self.local_decls);
        out.push_str(&self.body);
        if self.m.stage == Stage::Vertex {
            // Map Vulkan clip-space Z [0, w] -> GLES [-w, w] so the shared viewport
            // depth transform `0.5 * z_ndc + 0.5` yields exact Vulkan [0, 1] depth.
            out.push_str(
                "    gl_Position = vec4(_pos.x, _pos.y, _pos.z * 2.0 - _pos.w, _pos.w);\n",
            );
        }
        out.push_str("}\n");
        inputs.sort_by_key(|&(loc, _, _)| loc);
        let mut sized = self.tex_sizes;
        sized.extend(self.tex_levels);
        Ok((out, self.samplers, sized, inputs))
    }
}

type PhiEdgeMap = HashMap<(u32, u32), Vec<(String, u32, u32)>>;

struct Ctx<'a> {
    f: &'a Function,
    call_id: u32,
    env: HashMap<u32, Val>,
    phi_edges: PhiEdgeMap,
    ret_slot: Option<String>,
    ret_flag: Option<String>,
    loop_stack: Vec<(u32, u32, u32)>, // (header, merge, continue)
    frag_coord_ids: HashSet<u32>,
    frag_coord_z_ptrs: HashSet<u32>,
    frag_coord_z_ids: HashSet<u32>,
}

impl Ctx<'_> {
    fn has_phi_edge(&self, pred: u32, succ: u32) -> bool {
        self.phi_edges
            .get(&(pred, succ))
            .is_some_and(|v| !v.is_empty())
    }
}

fn is_pure_cond_block(b: &Block) -> bool {
    b.insns.iter().all(|ins| {
        !matches!(
            ins.op,
            57 | 62 | 63 | 87..=98 | 105 | 149..=152 | 207..=215 | 252 | 4416 | 5380
        ) && !has_two_results(ins)
    })
}

/// Modf, ModfStruct, Frexp and FrexpStruct, if this is one of GLSL.std.450.
fn has_two_results(ins: &Insn) -> bool {
    ins.op == 12 && matches!(ins.words.get(3), Some(35 | 36 | 51 | 52))
}

fn cond_block_results_only_local(f: &Function, cond_blk: &Block) -> bool {
    let defs: HashSet<u32> = cond_blk
        .insns
        .iter()
        .filter(|i| i.op != 245 && i.words.len() >= 2)
        .map(|i| i.words[1])
        .collect();
    if defs.is_empty() {
        return true;
    }
    for b in &f.blocks {
        if b.label == cond_blk.label {
            continue;
        }
        for ins in &b.insns {
            if ins.words.iter().any(|w| defs.contains(w)) {
                return false;
            }
        }
        match &b.term {
            Term::BranchCond(c, _, _) if defs.contains(c) => return false,
            Term::Switch { selector, .. } if defs.contains(selector) => return false,
            Term::ReturnVal(v) if defs.contains(v) => return false,
            _ => {}
        }
    }
    true
}

fn expr_mentions_ident(expr: &str, ident: &str) -> bool {
    let bytes = expr.as_bytes();
    let ilen = ident.len();
    let mut at = 0usize;
    while let Some(pos) = expr[at..].find(ident) {
        let start = at + pos;
        let end = start + ilen;
        let left_ok =
            start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let right_ok =
            end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if left_ok && right_ok {
            return true;
        }
        at = start + 1;
    }
    false
}

fn mat_col_access(expr: &str, cols: u32, rows: u32, col: u32) -> String {
    if cols == rows {
        format!("({expr})[{col}]")
    } else {
        format!("({expr})._c{col}")
    }
}

fn int_cast(expr: &str, len: u32, signed: bool) -> String {
    match (len, signed) {
        (1, true) => format!("int({expr})"),
        (1, false) => format!("uint({expr})"),
        (n, true) => format!("ivec{n}({expr})"),
        (n, false) => format!("uvec{n}({expr})"),
    }
}

fn parse_const_bool(s: &str) -> Option<bool> {
    match s.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn parse_const_i64(s: &str) -> Option<i64> {
    let mut t = s.trim();
    while let Some(inner) = t.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        t = inner.trim();
    }
    if t == "-2147483647 - 1" {
        return Some(i64::from(i32::MIN));
    }
    let t = t.strip_suffix('u').unwrap_or(t);
    t.parse::<i64>().ok()
}

fn is_inline_const(s: &str) -> bool {
    parse_const_bool(s).is_some() || parse_const_i64(s).is_some()
}

fn cmp_sym(op: u16) -> Option<&'static str> {
    Some(match op {
        170 | 180 | 181 => "==",
        171 | 182 | 183 => "!=",
        172 | 173 | 186 | 187 => ">",
        174 | 175 | 190 | 191 => ">=",
        176 | 177 | 184 | 185 => "<",
        178 | 179 | 188 | 189 => "<=",
        _ => return None,
    })
}

fn inv_cmp_sym(op: u16) -> Option<&'static str> {
    Some(match op {
        170 | 180 => "!=",
        171 | 182 => "==",
        172 | 173 | 186 => "<=",
        174 | 175 | 190 => "<",
        176 | 177 | 184 => ">=",
        178 | 179 | 188 => ">",
        _ => return None,
    })
}

/// Compile and link a general Vulkan SPIR-V 1.0+ vertex/fragment pair through
/// the general GLSL ES 3.00 optimizing compiler and Bifrost v7 scheduler.
pub fn link_spirv_general(
    vertex: &[u32],
    vertex_entry: &str,
    fragment: &[u32],
    fragment_entry: &str,
) -> Result<SpirvProgram> {
    let vm = parse_spv(Stage::Vertex, vertex, vertex_entry)?;
    let fm = parse_spv(Stage::Fragment, fragment, fragment_entry)?;
    let mut vertex = Emitter::new(&vm)?;
    let mut fragment = Emitter::new(&fm)?;
    vertex.share_blocks(&mut fragment);
    let (vs_glsl, mut declared, mut sized, raw_inputs) = vertex.finish()?;
    let (fs_glsl, fs_samplers, fs_sized, _) = fragment.finish()?;
    declared.extend(fs_samplers);
    sized.extend(fs_sized);
    // The last version has all functions that the translation uses.
    let [vs_glsl, fs_glsl] = [vs_glsl, fs_glsl].map(|s| format!("#version 320 es\n{s}"));

    let mut vs = super::general::compile_translated(Stage::Vertex, &vs_glsl)?;
    let mut fs = super::general::compile_translated(Stage::Fragment, &fs_glsl)?;
    vs.enable_fast_opt();
    fs.enable_fast_opt();

    // Link with all 8 MRT slots enabled so `layout(location = k)` outputs bind cleanly.
    let program = emit::link_with_indexed_targets(&vs, &fs, 0, &[], 0xff)?;

    // Build uniform copy table from reflected push uniforms (`_u{s}_{b}_{slot}`)
    // and `std140` uniform block declarations (`_U{s}_{b}`).
    let mut copies: Vec<SpirvUniformCopy> = Vec::new();
    let mut texture_sizes: Vec<SpirvTextureSize> = Vec::new();
    for u in program.uniforms() {
        if let Some(rest) = u.name.strip_prefix("_u") {
            let mut it = rest.split('_');
            if let (Some(ss), Some(bs), Some(ks), None) =
                (it.next(), it.next(), it.next(), it.next())
                && let (Ok(set), Ok(binding), Ok(slot)) =
                    (ss.parse::<u32>(), bs.parse::<u32>(), ks.parse::<u32>())
            {
                copies.push(SpirvUniformCopy {
                    set,
                    binding,
                    src_word: slot * 4,
                    dst_word: u32::from(u.word),
                    words: u32::from(u.components) * u32::from(u.array_len),
                });
            }
        } else if let Some((rest, levels)) = {
            let levels = u.name.strip_prefix("_tl").map(|rest| (rest, true));
            levels.or_else(|| u.name.strip_prefix("_ts").map(|rest| (rest, false)))
        } {
            let mut it = rest.split('_');
            if let (Some(ss), Some(bs), None) = (it.next(), it.next(), it.next())
                && let (Ok(img_set), Ok(img_binding)) = (ss.parse::<u32>(), bs.parse::<u32>())
            {
                texture_sizes.push(SpirvTextureSize {
                    img_set,
                    img_binding,
                    dst_word: u32::from(u.word),
                    components: u.components,
                    levels,
                });
            }
        }
    }
    texture_sizes.sort_by_key(|t| (t.img_set, t.img_binding, t.dst_word));
    let blocks = program.blocks();
    if !blocks.words.is_empty() {
        let ubo_base_word = program.uniform_words().saturating_sub(blocks.words.len());
        let block_sb: Vec<Option<(u32, u32)>> = blocks
            .blocks
            .iter()
            .map(|blk| {
                let rest = blk.name.strip_prefix("_U")?;
                let mut it = rest.split('_');
                let (ss, bs, None) = (it.next()?, it.next()?, it.next()) else {
                    return None;
                };
                Some((ss.parse().ok()?, bs.parse().ok()?))
            })
            .collect();
        for (wi, w) in blocks.words.iter().enumerate() {
            if let Some(Some((set, binding))) = block_sb.get(w.block) {
                copies.push(SpirvUniformCopy {
                    set: *set,
                    binding: *binding,
                    src_word: w.offset / 4,
                    dst_word: (ubo_base_word + wi) as u32,
                    words: 1,
                });
            }
        }
    }
    // Coalesce adjacent copies for the same (set, binding).
    copies.sort_by_key(|c| (c.set, c.binding, c.dst_word, c.src_word));
    let mut coalesced: Vec<SpirvUniformCopy> = Vec::with_capacity(copies.len());
    for c in copies {
        if let Some(last) = coalesced.last_mut()
            && last.set == c.set
            && last.binding == c.binding
            && last.dst_word + last.words == c.dst_word
            && last.src_word + last.words == c.src_word
        {
            last.words += c.words;
        } else {
            coalesced.push(c);
        }
    }

    // Order samplers to match `Program::sampler_at(slot)`.
    let mut ordered_samplers = Vec::with_capacity(program.sampler_count());
    for slot in 0..program.sampler_count() {
        let sname = program
            .sampler_at(slot)
            .ok_or_else(|| error(1, "missing linked sampler slot"))?;
        let found = declared
            .iter()
            .find(|s| s.name == sname)
            .ok_or_else(|| error(1, "unmatched linked SPIR-V sampler"))?
            .clone();
        ordered_samplers.push(found);
    }
    // The size of an image that no lookup reads comes with its view as well.
    for size in &texture_sizes {
        let place = (size.img_set, size.img_binding);
        let same = |s: &SpirvSampler| (s.img_set, s.img_binding) == place;
        if !ordered_samplers.iter().any(same)
            && let Some(&kind) = sized.get(&place)
        {
            ordered_samplers.push(SpirvSampler {
                img_set: size.img_set,
                img_binding: size.img_binding,
                smp_set: 0,
                smp_binding: 0,
                has_sampler: false,
                input_attachment: None,
                kind,
                texels: TexelClass::Float,
                name: String::new(),
            });
        }
    }

    // Map vertex inputs `(location, comps, is_int)` to hardware stream indices.
    let mut inputs = Vec::new();
    for (hw_idx, attribute) in program.general_attributes().iter().enumerate() {
        let name = &attribute.name;
        if matches!(name.as_str(), VERTEX_ID | NO_ATTRIBUTE) {
            inputs.push((VERTEX_INDEX, hw_idx as u8, 1, false));
            continue;
        }
        let loc = attribute
            .location
            .map(u32::from)
            .or_else(|| name.strip_prefix("_a").and_then(|s| s.parse().ok()))
            .unwrap_or(hw_idx as u32);
        let (_, comps, is_int) = raw_inputs
            .iter()
            .copied()
            .find(|&(l, _, _)| l == loc)
            .unwrap_or((loc, attribute.components, false));
        inputs.push((loc, hw_idx as u8, comps, is_int));
    }

    let variants = variants::Variants::new(&program);
    let retain = cfg!(any(test, debug_assertions)) || variants.enabled();
    Ok(SpirvProgram {
        variants,
        program,
        samplers: ordered_samplers,
        uniform_copies: coalesced,
        texture_sizes,
        inputs,
        vertex_glsl: if retain { vs_glsl } else { String::new() },
        fragment_glsl: if retain { fs_glsl } else { String::new() },
    })
}

#[cfg(test)]
mod tests;
