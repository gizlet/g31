//! One std430 scalar store, a one-dimensional runtime-array store, or
//! an atomic update with an optional per-invocation old-value stream.
mod atomic;
mod vector;
mod word;
use super::*;
use crate::{compile, compile_indexed};
pub use atomic::{AtomicKernel, AtomicModule};
pub use vector::{VectorModule, VectorUniform};
pub use word::{WordCoordinates, WordModule, WordStream};

const SLOTS: usize = g31_bifrost::isa::MAX_INPUT_WORDS as usize;

struct Declaration<'a> {
    node: usize,
    name: &'a str,
    ty: Type,
    location: Option<u8>,
}

struct Storage<'a> {
    binding: u32,
    block: &'a str,
    member: &'a str,
    instance: Option<&'a str>,
    indexed: bool,
    write_only: bool,
    ty: Type,
}

impl Storage<'_> {
    fn exposed(&self) -> &str {
        self.instance.unwrap_or(self.member)
    }
}

struct Interface<'a> {
    declarations: Vec<Declaration<'a>>,
    occupied: u64,
    storage: Option<Storage<'a>>,
    image: Option<word::Declaration<'a>>,
    local_size: [u32; 3],
}

impl<'a> Parser<'a> {
    pub(super) fn workgroup(&mut self, axes: usize) -> Result<[u32; 3]> {
        let line = self.current().line;
        let mut dimensions = [None; 3];
        loop {
            let key = self.take()?;
            let axis = match key.text {
                "local_size_x" => 0,
                "local_size_y" => 1,
                "local_size_z" => 2,
                _ => return Err(error(key.line, "unsupported workgroup qualifier")),
            };
            self.expect("=")?;
            let size = self.decimal()?;
            if dimensions[axis].replace(size).is_some() {
                return Err(error(key.line, "duplicate local size axis"));
            }
            if !(1..=64).contains(&size) || (axis >= axes && size != 1) {
                return Err(error(key.line, "unsupported local workgroup dimension"));
            }
            if !self.eat(",") {
                break;
            }
        }
        self.expect(")")?;
        self.expect("in")?;
        self.expect(";")?;
        let shape = [
            dimensions[0].unwrap_or(1),
            dimensions[1].unwrap_or(1),
            dimensions[2].unwrap_or(1),
        ];
        if shape.iter().product::<u32>() > 64 {
            return Err(error(line, "more than 64 local invocations"));
        }
        Ok(shape)
    }

    fn storage(&mut self) -> Result<Storage<'a>> {
        let mut std430 = false;
        let mut binding = None;
        loop {
            let key = self.take()?;
            match key.text {
                "std430" if !std430 => std430 = true,
                "binding" if binding.is_none() => {
                    self.expect("=")?;
                    binding = Some(self.decimal()?);
                }
                _ => {
                    return Err(error(
                        key.line,
                        "unsupported or duplicate storage qualifier",
                    ));
                }
            }
            if !self.eat(",") {
                break;
            }
        }
        if !std430 {
            return Err(error(self.current().line, "expected std430 storage"));
        }
        self.expect(")")?;
        // Atomic operations require a readable and writable member.
        self.eat("coherent");
        let write_only = self.eat("writeonly");
        self.expect("buffer")?;
        let block = compute_identifier(self)?;
        self.expect("{")?;
        self.eat("coherent");
        let ty = self.ty()?;
        let member = compute_identifier(self)?;
        let indexed = self.eat("[");
        if indexed && !self.eat("]") {
            return Err(error(
                self.current().line,
                "expected an unsized storage array",
            ));
        }
        self.expect(";")?;
        self.expect("}")?;
        let instance = if self.eat(";") {
            None
        } else {
            let name = compute_identifier(self)?;
            self.expect(";")?;
            Some(name)
        };
        Ok(Storage {
            binding: binding.unwrap_or(0),
            block,
            member,
            instance,
            indexed,
            write_only,
            ty,
        })
    }

    fn interface(&mut self, allow_image: bool) -> Result<Interface<'a>> {
        let mut declarations = reserve(SLOTS).map_err(|_| error(1, "uniform allocation failed"))?;
        let mut occupied = 0u64;
        let mut storage = None;
        let mut image = None;
        let mut high_image = word::Precision::default();
        let mut local = None;
        while self.current().text != "void" {
            let line = self.current().line;
            if self.eat("precision") {
                self.expect("highp")?;
                if allow_image && self.eat("uimage2D") {
                    high_image.unsigned = true;
                } else if allow_image && self.eat("iimage2D") {
                    high_image.signed = true;
                } else if !self.eat("int") && !self.eat("float") {
                    return Err(error(line, "expected an int or float default precision"));
                }
                self.expect(";")?;
                continue;
            }
            let mut location = None;
            if self.eat("layout") {
                self.expect("(")?;
                if allow_image
                    && self.tokens[self.at..]
                        .iter()
                        .take_while(|t| t.text != ")")
                        .any(|t| matches!(t.text, "r32ui" | "r32i"))
                {
                    if image.is_some() {
                        return Err(error(line, "only one integer image is supported"));
                    }
                    image = Some(word::declaration(self, &mut occupied, high_image)?);
                    continue;
                }
                match self.current().text {
                    "local_size_x" | "local_size_y" | "local_size_z" => {
                        if local.is_some() {
                            return Err(error(line, "duplicate workgroup declaration"));
                        }
                        local = Some(self.workgroup(1)?);
                        continue;
                    }
                    "std430" | "binding" => {
                        if storage.is_some() {
                            return Err(error(line, "only one storage block is supported"));
                        }
                        storage = Some(self.storage()?);
                        continue;
                    }
                    "location" => {
                        self.take()?;
                        self.expect("=")?;
                        let loc = self.decimal()?;
                        if loc as usize >= SLOTS || occupied & (1u64 << loc) != 0 {
                            return Err(error(line, "duplicate or unsupported location"));
                        }
                        occupied |= 1u64 << loc;
                        location = Some(loc as u8);
                        self.expect(")")?;
                    }
                    _ => return Err(error(line, "unexpected compute layout")),
                }
            }
            self.expect("uniform")?;
            if declarations.len() == SLOTS {
                return Err(error(line, "uniform limit"));
            }
            let ty = self.ty()?;
            let name = compute_identifier(self)?;
            self.expect(";")?;
            // A temporary input index is replaced after all explicit
            // locations and live expression dependencies have been seen.
            let node = self.push(Expr::Input(ty, declarations.len() as u16), line)?;
            self.define(name, node, line)?;
            declarations.push(Declaration {
                node,
                name,
                ty,
                location,
            });
        }
        let line = self.current().line;
        if !allow_image && storage.is_none() {
            return Err(error(line, "missing std430 output block"));
        }
        let local_size = local.ok_or(error(line, "missing workgroup size"))?;
        if storage.as_ref().is_some_and(|s| {
            s.block == s.exposed()
                || declarations
                    .iter()
                    .any(|d| d.name == s.exposed() || d.name == s.block)
        }) {
            return Err(error(line, "conflicting storage declaration"));
        }
        Ok(Interface {
            image,
            declarations,
            occupied,
            storage,
            local_size,
        })
    }

    // Explicit int/uint constructors preserve all 32 bits. Every legal
    // global X and X+1 in this one-dimensional subset fits in either type.
    fn index_base(&self, mut i: usize) -> Expr {
        while let Expr::ToSigned(j) | Expr::ToUnsigned(j) = self.nodes[i] {
            i = j;
        }
        self.nodes[i]
    }

    fn live(&self, roots: &[usize]) -> [bool; MAX_NODES] {
        let mut live = [false; MAX_NODES];
        for &root in roots {
            live[root] = true;
        }
        for (i, e) in self.nodes.iter().enumerate().rev() {
            if live[i] {
                for child in e.sources() {
                    live[child] = true;
                }
            }
        }
        live
    }

    fn assign(
        &mut self,
        interface: &Interface<'a>,
        live: &[bool; MAX_NODES],
    ) -> Result<Vec<Uniform<'a>>> {
        let mut used = interface.occupied;
        let mut uniforms =
            reserve(interface.declarations.len()).map_err(|_| error(1, "out of memory"))?;
        // Reserve every explicit slot first. Live implicit declarations
        // precede unused ones, so dead names do not increase input_words.
        // Even dead nodes need unique, typed slots during SSA validation.
        for active in [true, false] {
            for d in interface
                .declarations
                .iter()
                .filter(|d| live[d.node] == active)
            {
                let location = if let Some(n) = d.location {
                    n
                } else {
                    let n = used.trailing_ones();
                    if n as usize >= SLOTS {
                        return Err(error(self.lines[d.node], "uniform limit"));
                    }
                    used |= 1u64 << n;
                    n as u8
                };
                self.nodes[d.node] = Expr::Input(d.ty, location.into());
                if active {
                    uniforms.push(Uniform {
                        name: d.name,
                        location,
                        ty: d.ty,
                    });
                }
            }
        }
        Ok(uniforms)
    }

    // Stop just before an atomic local initializer. It is a side effect,
    // never a dead arithmetic node, even if its old value goes unused.
    fn prologue(
        &mut self,
        output: Option<&Storage<'a>>,
        result_type: Type,
    ) -> Result<Option<&'a str>> {
        self.expect("void")?;
        self.expect("main")?;
        self.expect("(")?;
        self.eat("void");
        self.expect(")")?;
        self.expect("{")?;
        while matches!(
            self.current().text,
            "highp" | "mediump" | "lowp" | "uint" | "float" | "int"
        ) {
            let line = self.current().line;
            let ty = self.ty()?;
            let name = compute_identifier(self)?;
            if output.is_some_and(|s| name == s.exposed() || name == s.block) {
                return Err(error(line, "storage shadowing unsupported"));
            }
            self.expect("=")?;
            if atomic::call_here(self) || word::call_here(self) {
                if ty != result_type || self.names.iter().any(|&(n, _)| n == name) {
                    return Err(error(line, "invalid atomic result variable"));
                }
                return Ok(Some(name));
            }
            let index = self.expr(0, 0)?;
            self.expect(";")?;
            if self.nodes[index].ty() != ty {
                return Err(error(line, "initializer type mismatch"));
            }
            if self.names.len() >= MAX_NODES {
                return Err(error(line, "local name limit"));
            }
            self.define(name, index, line)?;
        }
        Ok(None)
    }

    fn storage_name(&mut self, output: &Storage<'_>) -> Result<usize> {
        let target = self.take()?;
        if target.text != output.exposed() {
            return Err(error(target.line, "unknown storage output"));
        }
        if output.instance.is_some() {
            self.expect(".")?;
            if self.take()?.text != output.member {
                return Err(error(target.line, "unknown storage output"));
            }
        }
        Ok(target.line)
    }

    fn body(&mut self, output: &Storage<'a>) -> Result<(usize, usize)> {
        if self.prologue(Some(output), output.ty)?.is_some() {
            return Err(error(
                self.current().line,
                "atomic operation requires atomic lowering",
            ));
        }
        let target_line = self.storage_name(output)?;
        if output.indexed {
            self.expect("[")?;
            let line = self.current().line;
            let index = self.expr(0, 0)?;
            if self.index_base(index) != Expr::GlobalInvocationX {
                return Err(error(
                    line,
                    "expected gl_GlobalInvocationID.x as the exact output index",
                ));
            }
            self.expect("]")?;
        }
        self.expect("=")?;
        let root = self.expr(0, 0)?;
        self.expect(";")?;
        self.expect("}")?;
        if !self.current().text.is_empty() {
            return Err(error(self.current().line, "extra tokens after main"));
        }
        if self.nodes[root].ty() != output.ty {
            return Err(error(target_line, "storage output type mismatch"));
        }
        if !output.indexed
            && let Some(i) = self
                .nodes
                .iter()
                .position(|e| *e == Expr::GlobalInvocationX)
        {
            return Err(error(
                self.lines[i],
                "invocation ID requires indexed output",
            ));
        }
        Ok((root, target_line))
    }

    fn version(&mut self) -> Result<()> {
        let line = self.current().line;
        self.expect("#")?;
        self.expect("version")?;
        let version = self.decimal()?;
        if !matches!(version, 310 | 320) {
            return Err(error(line, "unsupported ES compute version"));
        }
        self.version = version as u16;
        self.expect("es")?;
        if self.tokens[self.at - 1].line != line || self.current().line == line {
            return Err(error(line, "malformed version directive"));
        }
        Ok(())
    }

    fn parse(mut self) -> Result<Module<'a>> {
        let interface = self.interface(false)?;
        let block = interface
            .storage
            .as_ref()
            .ok_or(error(self.current().line, "missing storage block"))?;
        if !block.indexed && interface.local_size[0] != 1 {
            return Err(error(
                self.current().line,
                "scalar output requires one invocation",
            ));
        }
        let (root, line) = self.body(block)?;
        let uniforms = self.assign(&interface, &self.live(&[root]))?;
        let lower = if block.indexed {
            compile_indexed
        } else {
            compile
        };
        let kernel = lower(&self.nodes, root).map_err(|e| {
            let line = match e {
                Error::TypeMismatch { node } | Error::RegisterPressure { node } => {
                    self.lines.get(node).copied().unwrap_or(line)
                }
                _ => line,
            };
            Diagnostic {
                line,
                reason: "compute lowering failed",
                lowering: Some(e),
            }
        })?;
        Ok(Module {
            kernel,
            version: self.version,
            uniforms,
            binding: block.binding,
            block: block.block,
            member: block.member,
            instance: block.instance,
            local_size: interface.local_size,
            indexed: block.indexed,
            member_type: block.ty,
        })
    }
}

/// Compile a highp ES compute shader with a single std430 destination.
/// Dispatch scalar kernels exactly once. For indexed kernels, pass the
/// reflected X size to job_1d and bind at least 4 bytes per invocation.
pub fn compile_compute(source: &str) -> Result<Module<'_>> {
    parser(source)?.parse()
}

#[derive(Debug)]
pub enum ComputeStage<'a> {
    Storage(Box<Module<'a>>),
    Atomic(Box<AtomicModule<'a>>),
    Image(ImageStore<'a>),
    Word(Box<WordModule<'a>>),
    Vector(Box<VectorModule<'a>>),
}

/// Parse the version and tokenize only once. Each supported output
/// interface owns its own layout and address validation.
pub fn compile_compute_stage(source: &str) -> Result<ComputeStage<'_>> {
    let p = parser(source)?;
    if p.tokens.iter().any(|t| t.text == "buffer") && p.tokens.iter().any(|t| t.text == "vec4") {
        vector::compile(p).map(Box::new).map(ComputeStage::Vector)
    } else if p.tokens.iter().any(|t| t.text == "image2D") {
        super::image::compile(p).map(ComputeStage::Image)
    } else if p
        .tokens
        .iter()
        .any(|t| matches!(t.text, "uimage2D" | "iimage2D"))
    {
        word::compile(p).map(Box::new).map(ComputeStage::Word)
    } else if atomic::has_call(&p) {
        atomic::compile(p).map(Box::new).map(ComputeStage::Atomic)
    } else {
        p.parse().map(Box::new).map(ComputeStage::Storage)
    }
}

fn parser(source: &str) -> Result<Parser<'_>> {
    let tokens = lex(source)?;
    let budget = tokens.len().min(MAX_NODES);
    let alloc = |_| error(1, "out of memory");
    let mut p = Parser {
        tokens,
        at: 0,
        version: 0,
        nodes: reserve(budget).map_err(alloc)?,
        names: reserve(budget).map_err(alloc)?,
        lines: reserve(budget).map_err(alloc)?,
        max_nodes: MAX_NODES,
    };
    p.version()?;
    Ok(p)
}
