//! A buffer texture's size is a single int in texels. Each draw supplies
//! the raw count to the existing bounds check and any explicit float cast.
//! Integer locals are immutable aliases and never enter the float DAG
//! until conversion.
use super::{Expr, Reader, Result, SIZE_INPUT, Type, Value, error};

#[derive(Default)]
pub(super) struct Sizes<'a> {
    pub names: Vec<&'a str>,
    converted: Option<usize>,
}

impl Reader<'_> {
    fn size_query(&mut self) -> Result<()> {
        let line = self.p.current().line;
        self.p.expect("textureSize")?;
        self.p.expect("(")?;
        if self.buffer_sampler.is_none() || self.sampler != Some(self.p.name()?) {
            return Err(error(
                line,
                "textureSize requires the declared samplerBuffer",
            ));
        }
        // Buffer textures have no LOD argument.
        self.p.expect(")")
    }

    pub(super) fn size_local(&mut self) -> Result<bool> {
        if self.buffer_sampler.is_none() {
            return Ok(false);
        }
        let root = self.p.current();
        let precision = matches!(root.text, "highp" | "mediump" | "lowp");
        if self.p.tokens[self.p.at + usize::from(precision)].text != "int" {
            return Ok(false);
        }
        if precision {
            self.p.take()?;
        }
        self.p.expect("int")?;
        let name = self.p.name()?;
        if self.names.len() + self.sizes.names.len() >= 256
            || self.lookup(name).is_some()
            || self.language.buffer_keyword(name)
            || matches!(name, "textureSize" | "texelFetch" | "texture" | "sampler2D")
        {
            return Err(error(root.line, "invalid buffer size local"));
        }
        // This subset rejects shadowing instead of accidentally resolving
        // a size alias as an ordinary uniform or a block selector.
        self.blocks.global(name, root.line)?;
        self.p.expect("=")?;
        self.size_query()?;
        self.sizes
            .names
            .try_reserve(1)
            .map_err(|_| error(root.line, "out of memory"))?;
        self.sizes.names.push(name);
        Ok(true)
    }

    pub(super) fn size_cast(&mut self, line: usize) -> Result<Option<Value>> {
        let root = self.p.current().text;
        if self.buffer_sampler.is_none() {
            return Ok(None);
        }
        if root == "textureSize" && self.p.tokens[self.p.at + 1].text == "(" {
            self.size_query()?;
        } else if self.sizes.names.contains(&root) {
            self.p.take()?;
        } else {
            return Ok(None);
        }
        self.p.expect(")")?;
        let node = match self.sizes.converted {
            Some(node) => node,
            None => {
                let node = self.p.push(Expr::Input(Type::F32, SIZE_INPUT), line)?;
                self.sizes.converted = Some(node);
                node
            }
        };
        Ok(Some(Value::single(node)))
    }
}
