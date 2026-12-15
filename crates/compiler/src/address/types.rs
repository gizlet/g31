//! The referenced records must be exactly two levels deep at most.
use super::*;
impl Parser<'_> {
    // Dereference only these two finite shapes. Unsupported recursive
    // physical pointer graphs cannot trigger recursion or bypass a check.
    fn data(&self, pointer: u32, source: bool) -> Option<()> {
        let ty = self.pointer(pointer, PHYSICAL)?;
        let [field] = self.block(ty, &[0], u8::from(source), u8::from(!source))? else {
            return None;
        };
        matches!(self.ty(*field)?, Type::Array(_)).then_some(())
    }
    fn table(&self, pointer: u32, publish: bool) -> Option<(u32, u32)> {
        let ty = self.pointer(pointer, PHYSICAL)?;
        let [src, dst] = self.block(
            ty,
            &[0, 8],
            if publish { 0 } else { 3 },
            if publish { 3 } else { 0 },
        )?
        else {
            return None;
        };
        self.data(*src, true)?;
        self.data(*dst, false)?;
        Some((*src, *dst))
    }
    pub(super) fn layout(&self) -> Option<Operation> {
        let push = self.push?;
        let Def::Global(ptr) = self.def(push)? else {
            return None;
        };
        let ty = self.pointer(ptr, PUSH)?;
        if self.input.is_none() {
            let [table, src, dst] = self.block(ty, &[0, 8, 16], 0, 0)? else {
                return None;
            };
            if self.table(*table, true)? != (*src, *dst) {
                return None;
            }
            Some(Operation::Publish)
        } else {
            if let Some([src, dst, factor, bias]) = self.block(ty, &[0, 8, 16, 20], 0, 0) {
                self.data(*src, true)?;
                self.data(*dst, false)?;
                if self.ty(*factor)? == Type::Uint && self.ty(*bias)? == Type::Uint {
                    return Some(Operation::Direct);
                }
            }
            let [table, factor, bias] = self.block(ty, &[0, 8, 12], 0, 0)? else {
                return None;
            };
            self.table(*table, false)?;
            (self.ty(*factor)? == Type::Uint && self.ty(*bias)? == Type::Uint)
                .then_some(Operation::Indirect)
        }
    }
}
