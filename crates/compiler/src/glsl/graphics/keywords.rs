//! Graphics declaration names use the active GLSL or ESSL keyword set.
//! A type can be reserved before this backend (or the language) supports it.
use super::{Language, Parser, Result, error};

impl Language {
    pub(in crate::glsl) fn identifier<'a>(self, p: &mut Parser<'a>) -> Result<&'a str> {
        let line = p.current().line;
        // `Parser::name` reserves all words of the newest languages.
        let free = match p.current().text {
            "uint" | "smooth" => matches!(self, Self::Desktop(..=120) | Self::Es(100)),
            "layout" => matches!(self, Self::Desktop(..=130) | Self::Es(100)),
            "coherent" | "restrict" | "readonly" | "writeonly" => {
                matches!(self, Self::Desktop(..=410) | Self::Es(100))
            }
            "buffer" | "shared" => matches!(self, Self::Desktop(..=420) | Self::Es(..=300)),
            "fma" => matches!(self, Self::Desktop(..=330) | Self::Es(..=310)),
            _ => false,
        };
        if free {
            return Ok(p.take()?.text);
        }
        let name = p.reserved_name()?;
        if self.type_keyword(name) {
            return Err(error(line, "reserved type name"));
        }
        if self.modern()
            && (matches!(
                name,
                "centroid"
                    | "noperspective"
                    | "common"
                    | "partition"
                    | "active"
                    | "asm"
                    | "class"
                    | "union"
                    | "enum"
                    | "typedef"
                    | "template"
                    | "this"
                    | "goto"
                    | "inline"
                    | "noinline"
                    | "public"
                    | "static"
                    | "extern"
                    | "external"
                    | "interface"
                    | "superp"
                    | "input"
                    | "output"
                    | "filter"
                    | "sizeof"
                    | "cast"
                    | "namespace"
                    | "using"
            ) || matches!(self, Self::Es(300..))
                && matches!(name, "subroutine" | "resource" | "patch" | "sample")
                || matches!(self, Self::Es(310..)) && name == "precise"
                || matches!(self, Self::Desktop(130..)) && matches!(name, "packed" | "row_major"))
        {
            return Err(error(line, "reserved declaration name"));
        }
        Ok(name)
    }

    // Section 3.6 of each supported language. Parser::name already handles
    // common scalars, vec2..4 and mat2..4. Restrict additional checks to
    // exact type spellings, including future-reserved type names.
    fn type_keyword(self, name: &str) -> bool {
        let modern = self.modern();
        let es310 = matches!(self, Self::Es(310..));
        match name {
            "long" | "short" | "unsigned" | "fixed" | "half" | "double" => return true,
            "atomic_uint" => return matches!(self, Self::Es(300..)),
            _ => (),
        }
        match name.as_bytes() {
            [
                b'i' | b'b' | b'd' | b'f' | b'h',
                b'v',
                b'e',
                b'c',
                b'2'..=b'4',
            ] => return true,
            [b'u', b'v', b'e', b'c', b'2'..=b'4'] => return modern,
            [b'm', b'a', b't', b'2'..=b'4', b'x', b'2'..=b'4'] => {
                return modern || self == Self::Desktop(120);
            }
            [b'd', b'm', b'a', b't', b'2'..=b'4']
            | [b'd', b'm', b'a', b't', b'2'..=b'4', b'x', b'2'..=b'4'] => return es310,
            _ => (),
        }
        // Only some sampler/image stems admit i- and u-prefixed variants.
        let (base, integer) = match name.strip_prefix(['i', 'u']) {
            Some(stem) if stem.starts_with("sampler") || stem.starts_with("image") => (stem, true),
            _ => (name, false),
        };
        match base {
            "sampler1D" | "sampler2D" | "sampler3D" | "samplerCube" => !integer || modern,
            "sampler1DShadow" | "sampler2DShadow" | "sampler2DRectShadow" | "sampler3DRect" => {
                !integer
            }
            "samplerCubeShadow" | "sampler1DArrayShadow" | "sampler2DArrayShadow" => {
                !integer && modern
            }
            "sampler1DArray" | "sampler2DArray" => modern,
            "sampler2DRect" => !integer || matches!(self, Self::Desktop(140..) | Self::Es(300..)),
            "samplerBuffer" => {
                matches!(self, Self::Desktop(140..) | Self::Es(300..))
                    || (!integer && self == Self::Desktop(130))
            }
            "sampler2DMS" | "sampler2DMSArray" => {
                matches!(self, Self::Desktop(150..) | Self::Es(300..))
            }
            "samplerCubeArray" => es310,
            "samplerCubeArrayShadow" => es310 && !integer,
            "image1D" | "image2D" | "image3D" | "imageCube" | "image1DArray" | "image2DArray"
            | "imageBuffer" => modern,
            "image1DShadow" | "image2DShadow" | "image1DArrayShadow" | "image2DArrayShadow" => {
                !integer && matches!(self, Self::Desktop(130..))
            }
            "image2DRect" | "imageCubeArray" | "image2DMS" | "image2DMSArray" => es310,
            _ => false,
        }
    }
}
