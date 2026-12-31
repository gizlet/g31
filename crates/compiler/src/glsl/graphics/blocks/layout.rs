//! std140 and std430 for 32-bit scalar types. Shared uniform blocks use the
//! deterministic layout of std140 but remain distinct from it during interface
//! matching.
use super::{Arc, DEPTH, Precision, Result, Scalar, Shape, error};

/// Build all variants once at each named struct definition. A containing
/// block's rule and matrix order then propagate through arrays without tree
/// copying. `Rule::variant` has the index of each.
pub(super) type Variants = [Arc<Node>; 4];

/// The rules that say where the parts of a type are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    Std140,
    /// For buffers that a shader can change.
    Std430,
}
impl Rule {
    /// With the order of matrices, in the order of `Variants`.
    const ALL: [(Self, bool); 4] = [
        (Self::Std140, false),
        (Self::Std140, true),
        (Self::Std430, false),
        (Self::Std430, true),
    ];
    pub(super) fn variant(self, row_major: bool) -> usize {
        2 * usize::from(self == Self::Std430) + usize::from(row_major)
    }
    /// What the address of an array or a structure is a multiple of, given the
    /// same for its parts.
    fn aggregate(self, parts: u32) -> u32 {
        match self {
            Self::Std140 => 16,
            Self::Std430 => parts,
        }
    }
}

/// A size that no block may have.
const OVERSIZED: u32 = 1 << 30;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Node {
    pub kind: Kind,
    pub bytes: u32,
    /// For a matrix, also the bytes from one of its vectors to the next.
    pub align: u32,
    depth: u8,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Value(Shape, bool, Option<Precision>),
    /// Without elements, the size of the buffer says how many there are.
    Array(Arc<Node>, u32, u32),
    Record(String, Vec<Member>),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Member {
    pub name: String,
    pub offset: u32,
    pub node: Arc<Node>,
}

impl Shape {
    pub(super) fn parse(s: &str) -> Option<Self> {
        let (scalar, columns, rows) = match s {
            "float" => (Scalar::Float, 1, 1),
            "bool" => (Scalar::Bool, 1, 1),
            "int" => (Scalar::Int, 1, 1),
            "uint" => (Scalar::Uint, 1, 1),
            _ => match s.as_bytes() {
                [b'v', b'e', b'c', r @ b'2'..=b'4'] => (Scalar::Float, 1, r - b'0'),
                [kind, b'v', b'e', b'c', r @ b'2'..=b'4'] => (
                    match kind {
                        b'i' => Scalar::Int,
                        b'u' => Scalar::Uint,
                        b'b' => Scalar::Bool,
                        _ => return None,
                    },
                    1,
                    r - b'0',
                ),
                [b'm', b'a', b't', n @ b'2'..=b'4'] => (Scalar::Float, n - b'0', n - b'0'),
                [b'm', b'a', b't', c @ b'2'..=b'4', b'x', r @ b'2'..=b'4'] => {
                    (Scalar::Float, c - b'0', r - b'0')
                }
                _ => return None,
            },
        };
        Some(Self {
            scalar,
            columns,
            rows,
        })
    }

    pub(super) fn values(self, precision: Option<Precision>) -> Variants {
        Rule::ALL.map(|(rule, row_major)| {
            let matrix = self.columns > 1;
            let (vectors, lanes) = if row_major && matrix {
                (self.rows, self.columns)
            } else {
                (self.columns, self.rows)
            };
            // A vec3's trailing word is available to the next scalar.
            let size = 4 * u32::from(lanes);
            let align = size.next_power_of_two();
            let (align, bytes) = if matrix {
                let stride = rule.aggregate(align);
                (stride, stride * u32::from(vectors))
            } else {
                (align, size)
            };
            Arc::new(Node {
                kind: Kind::Value(self, row_major && matrix, precision),
                align,
                bytes,
                depth: 1,
            })
        })
    }
}

impl Node {
    fn checked(kind: Kind, bytes: u32, align: u32, depth: u8, line: usize) -> Result<Arc<Self>> {
        if depth > DEPTH {
            return Err(error(line, "uniform block nesting limit"));
        }
        // A struct's unused variants can exceed the profile. Propagate an
        // oversized sentinel until the block selects one.
        let bytes = bytes.min(OVERSIZED);
        Ok(Arc::new(Self {
            kind,
            bytes,
            align,
            depth,
        }))
    }

    pub(super) fn array(
        mut element: Arc<Self>,
        dimensions: &[u32],
        rule: Rule,
        line: usize,
    ) -> Result<Arc<Self>> {
        for &count in dimensions.iter().rev() {
            let align = rule.aggregate(element.align);
            let stride = element.bytes.next_multiple_of(align);
            let bytes = stride.saturating_mul(count);
            let depth = element.depth + 1;
            let kind = Kind::Array(element, count, stride);
            element = Self::checked(kind, bytes, align, depth, line)?;
        }
        Ok(element)
    }

    /// All variants of a structure, or of a block, whose fields these are.
    pub(super) fn records(
        name: &str,
        fields: &[(String, Variants)],
        line: usize,
    ) -> Result<Variants> {
        let [a, b, c, d] =
            Rule::ALL.map(|(rule, order)| Self::record(name, fields, rule, order, line));
        Ok([a?, b?, c?, d?])
    }

    pub(super) fn record(
        name: &str,
        fields: &[(String, Variants)],
        rule: Rule,
        row_major: bool,
        line: usize,
    ) -> Result<Arc<Self>> {
        let mut bytes = 0u32;
        let mut depth = 1;
        let mut align = 4;
        let mut result = Vec::new();
        for (name, nodes) in fields {
            let node = &nodes[rule.variant(row_major)];
            let offset = bytes.next_multiple_of(node.align);
            bytes = (offset + node.bytes).min(OVERSIZED);
            depth = depth.max(node.depth + 1);
            align = align.max(node.align);
            result.push(Member {
                name: name.clone(),
                offset,
                node: node.clone(),
            });
        }
        let align = rule.aggregate(align);
        Self::checked(
            Kind::Record(name.to_owned(), result),
            bytes.next_multiple_of(align),
            align,
            depth,
            line,
        )
    }

    pub(super) fn members(&self) -> &[Member] {
        match &self.kind {
            Kind::Record(_, members) => members,
            _ => &[],
        }
    }
}
