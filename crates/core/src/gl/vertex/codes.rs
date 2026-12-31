//! Code of programs that run apart from draws.
use g31_compiler::graphics::Program;
use g31_linux::{Buffer, Device};

/// For the last few programs.
#[derive(Default)]
pub(super) struct Codes(Vec<(u64, u64, Buffer)>);

impl Codes {
    const MOST: usize = 16;

    /// The code of a program, which `make` brings to the GPU.
    pub fn get(
        &mut self,
        device: &Device,
        program: &Program,
        make: fn(&Device, &Program) -> std::io::Result<Buffer>,
    ) -> std::io::Result<Buffer> {
        let key = (device.id(), program.id());
        if let Some(at) = self.0.iter().position(|(d, p, _)| (*d, *p) == key) {
            // The last used one is at the end.
            self.0[at..].rotate_left(1);
            return Ok(self.0[self.0.len() - 1].2.clone());
        }
        let code = make(device, program)?;
        if self.0.len() == Self::MOST {
            self.0.remove(0);
        }
        self.0.push((key.0, key.1, code.clone()));
        Ok(code)
    }
}
