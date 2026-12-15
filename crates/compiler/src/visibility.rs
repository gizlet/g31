//! Single-entry Logical Vulkan producer and consumer shaders. The shared
//! reader validates the SPIR-V declarations, then the symbolic interpreter
//! proves each dataflow and the exact order of the memory effects.
pub use crate::spirv::FrontendError as Error;
use crate::spirv::structured::{self, Def, FUNCTION, INPUT, Model, PUSH, STORAGE, Type};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Module {
    pub producer: bool,
    pub local_x: u32,
    pub set: u32,
    pub binding: u32,
    pub device_scope: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Invocation,
    X,
    Factor,
    Bias,
    Ticket,
    Product,
    Payload,
    Previous,
    Acquired,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    GlobalX,
    Parameter(Value),
    Data,
    Flag,
    Observed,
    Seen,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Initial,
    PublishedData,
    ReleaseBarrier,
    Released,
    NeedsAcquire,
    AcquiredFlag,
    AcquireBarrier,
    WroteSeen,
    ReadData,
    Finished,
}

type Parser<'a> = structured::Parser<'a, Value, Place>;

// SPIR-V Memory-Semantics operands. The two Make bits apply to the
// release/acquire, not to individual NonPrivatePointer loads and stores.
const RELEASE: u32 = 0x4 | 0x40 | 0x2000;
const ACQUIRE: u32 = 0x2 | 0x40 | 0x4000;
const NON_PRIVATE: u32 = 0x20;
const ALIGNED_NON_PRIVATE: u32 = 0x2 | NON_PRIVATE;

impl Parser<'_> {
    fn global_block(&self, id: u32, class: u32) -> Option<u32> {
        let Def::Global(ptr) = self.def(id)? else {
            return None;
        };
        self.pointer(ptr, class)
    }
    fn interface(&self, local_x: u32) -> Option<Module> {
        self.input?;
        let ssbo = self.storage?;
        let (set, binding) = self.descriptor(ssbo)?;
        let block = self.global_block(ssbo, STORAGE)?;
        let [array] = self.block(block, &[0], 0, 0)? else {
            return None;
        };
        let Type::Array(record) = self.ty(*array)? else {
            return None;
        };
        let fields = self.block(record, &[0, 4, 8, 12], 0, 0)?;
        if !fields.iter().all(|&t| self.ty(t) == Some(Type::Uint)) {
            return None;
        }
        if let Some(p) = self.push {
            let params = self.block(self.global_block(p, PUSH)?, &[0, 4, 8], 0, 0)?;
            if !params.iter().all(|&t| self.ty(t) == Some(Type::Uint)) {
                return None;
            }
        }
        Some(Module {
            producer: self.push.is_some(),
            local_x,
            set,
            binding,
            device_scope: self.device_scope,
        })
    }

    fn access(&self, base: u32, indices: &[u32], ptr: u32) -> Option<Place> {
        let Def::Global(p) = self.def(base)? else {
            return None;
        };
        let Type::Pointer(class, _) = self.ty(p)? else {
            return None;
        };
        let result = self.pointer(ptr, class)?;
        if self.ty(result)? != Type::Uint {
            return None;
        }
        match (class, indices) {
            (INPUT, [lane]) if self.integer(*lane, false)? == 0 => Some(Place::GlobalX),
            (PUSH, [member]) => {
                let fields = [Value::Factor, Value::Bias, Value::Ticket];
                Some(Place::Parameter(
                    *fields.get(self.integer(*member, false)? as usize)?,
                ))
            }
            // The descriptor bounds proof covers one 16-byte record
            // per global X. Never accept a biased or substituted index.
            (STORAGE, [outer, index, member])
                if self.integer(*outer, false)? == 0 && self.value(*index, result)? == Value::X =>
            {
                [Place::Data, Place::Flag, Place::Observed, Place::Seen]
                    .get(self.integer(*member, false)? as usize)
                    .copied()
            }
            _ => None,
        }
    }
    fn non_private(mask: &[u32]) -> bool {
        matches!(mask, [NON_PRIVATE] | [ALIGNED_NON_PRIVATE, 4])
    }
    fn load(&self, step: &mut Step, ty: u32, id: u32, flags: &[u32]) -> Option<Value> {
        let (ptr, storage, value) = match (self.def(id)?, flags) {
            (Def::Global(p), []) if self.input == Some(id) => (p, INPUT, Value::Invocation),
            (Def::Pointer(p, Place::GlobalX), []) => (p, INPUT, Value::X),
            (Def::Pointer(p, Place::Parameter(v)), []) => (p, PUSH, v),
            (Def::Local(p, Some(v)), []) => (p, FUNCTION, v),
            (Def::Pointer(p, Place::Data), m)
                if *step == Step::WroteSeen && Self::non_private(m) =>
            {
                *step = Step::ReadData;
                (p, STORAGE, Value::Acquired)
            }
            _ => return None,
        };
        (self.pointer(ptr, storage)? == ty).then_some(value)
    }

    fn store(&mut self, step: &mut Step, p: u32, id: u32, flags: &[u32]) -> Option<()> {
        match self.def(p)? {
            Def::Local(ptr, _) if flags.is_empty() => self.store_local(p, ptr, id),
            Def::Pointer(ptr, place) if Self::non_private(flags) => {
                let v = self.value(id, self.pointer(ptr, STORAGE)?)?;
                *step = match (*step, place, v) {
                    (Step::Initial, Place::Data, Value::Payload) if self.push.is_some() => {
                        Step::PublishedData
                    }
                    (Step::AcquiredFlag | Step::AcquireBarrier, Place::Seen, Value::Previous) => {
                        Step::WroteSeen
                    }
                    (Step::ReadData, Place::Observed, Value::Acquired) => Step::Finished,
                    _ => return None,
                };
                Some(())
            }
            _ => None,
        }
    }

    fn check_scope(&self, scope: u32) -> Option<()> {
        let expected = if self.device_scope { 1 } else { 5 };
        (self.integer(scope, false)? == expected).then_some(())
    }

    // Vulkan memory model, Synchronizes-With: a release barrier may
    // precede the atomic write, and an acquire barrier may follow the
    // atomic read. Even a relaxed atomic participates. Require matching
    // scopes and the same buffer storage class, with no intervening SSBO
    // accesses. Neither barrier is a control barrier.
    fn barrier(&self, step: &mut Step, scope: u32, semantics: u32) -> Option<()> {
        self.check_scope(scope)?;
        *step = match (*step, self.integer(semantics, false)?) {
            (Step::PublishedData, RELEASE) => Step::ReleaseBarrier,
            (Step::AcquiredFlag | Step::NeedsAcquire, ACQUIRE) => Step::AcquireBarrier,
            _ => return None,
        };
        Some(())
    }

    fn atomic(&mut self, step: &mut Step, args: &[u32]) -> Option<()> {
        let &[ty, id, p, scope, semantics, operand] = args else {
            return None;
        };
        let Def::Pointer(ptr, Place::Flag) = self.def(p)? else {
            return None;
        };
        self.check_scope(scope)?;
        if self.pointer(ptr, STORAGE)? != ty {
            return None;
        }
        let semantics = self.integer(semantics, false)?;
        if self.push.is_some() {
            if self.value(operand, ty)? != Value::Ticket {
                return None;
            }
            *step = match (*step, semantics) {
                (Step::PublishedData, RELEASE) | (Step::ReleaseBarrier, 0 | 0x44 | RELEASE) => {
                    Step::Released
                }
                _ => return None,
            };
        } else {
            let Def::Constant {
                ty: zero,
                word: 0,
                special: false,
            } = self.def(operand)?
            else {
                return None;
            };
            if zero != ty || *step != Step::Initial {
                return None;
            }
            *step = match semantics {
                ACQUIRE => Step::AcquiredFlag,
                0 | 0x42 => Step::NeedsAcquire,
                _ => return None,
            };
        }
        self.define(id, Def::Value(ty, Value::Previous))
    }

    fn interpret(&mut self, local: u32) -> Option<Module> {
        let module = self.interface(local)?;
        let mut step = Step::Initial;
        loop {
            match self.next()? {
                (65 | 66, [ptr, id, base, indices @ ..]) => {
                    let place = self.access(*base, indices, *ptr)?;
                    self.define(*id, Def::Pointer(*ptr, place))?;
                }
                (61, [ty, id, p, flags @ ..]) => {
                    let value = self.load(&mut step, *ty, *p, flags)?;
                    self.define(*id, Def::Value(*ty, value))?;
                }
                (62, [p, id, flags @ ..]) => self.store(&mut step, *p, *id, flags)?,
                (225, [scope, semantics]) => self.barrier(&mut step, *scope, *semantics)?,
                (234, args) => self.atomic(&mut step, args)?,
                (81, [ty, id, vector, 0]) => {
                    let Def::Value(t, Value::Invocation) = self.def(*vector)? else {
                        return None;
                    };
                    if self.ty(t)? != Type::Vector(*ty) {
                        return None;
                    }
                    self.define(*id, Def::Value(*ty, Value::X))?;
                }
                (83, [ty, id, src]) => self.define(*id, Def::Value(*ty, self.value(*src, *ty)?))?,
                (arith @ (128 | 132), [ty, id, a, b]) if self.ty(*ty)? == Type::Uint => {
                    use Value::*;
                    let value = match (arith, self.value(*a, *ty)?, self.value(*b, *ty)?) {
                        (132, X, Factor) | (132, Factor, X) => Product,
                        (128, Product, Bias) | (128, Bias, Product) => Payload,
                        _ => return None,
                    };
                    self.define(*id, Def::Value(*ty, value))?;
                }
                (253, []) => break,
                _ => return None,
            }
        }
        matches!(
            (module.producer, step),
            (true, Step::Released) | (false, Step::Finished)
        )
        .then_some(module)
    }
}

/// Validate one entry and reflect its storage descriptor and scope.
/// The ICD separately checks enabled device features and dispatch bounds.
pub fn compile(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    Parser::compile(words, entry, specs, Model::Logical, Parser::interpret)
}
