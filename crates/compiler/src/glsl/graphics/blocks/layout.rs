//! std140 for 32-bit scalar types. Shared blocks use this same deterministic
//! layout but remain distinct from std140 during interface matching.
use super::{Arc, BLOCK_BYTES, DEPTH, Precision, Result, Scalar, Shape, error};

/// Build both variants once at each named struct definition. A containing
/// block's matrix order then propagates through arrays without tree copying.
pub(super) type Pair = [Arc<Node>; 2];

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Node {
    pub kind: Kind,
    pub bytes: u32,
    align: u32,
    depth: u8,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Value(Shape, bool, Option<Precision>),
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

    pub(super) fn values(self, precision: Option<Precision>) -> Pair {
        [false, true].map(|row_major| {
            let matrix = self.columns > 1;
            let (align, bytes) = if matrix {
                (
                    16,
                    16 * u32::from(if row_major { self.rows } else { self.columns }),
                )
            } else {
                // A vec3's trailing word is available to the next scalar.
                let size = 4 * u32::from(self.rows);
                (size.next_power_of_two(), size)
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
    fn checked(kind: Kind, bytes: u32, depth: u8, line: usize) -> Result<Arc<Self>> {
        if depth > DEPTH {
            return Err(error(line, "uniform block nesting limit"));
        }
        // A struct's unused row/column variant can exceed the profile.
        // Propagate an oversized sentinel until the block selects its order.
        let bytes = bytes.min(BLOCK_BYTES + 1);
        Ok(Arc::new(Self {
            kind,
            bytes,
            align: 16,
            depth,
        }))
    }

    pub(super) fn array(
        mut element: Arc<Self>,
        dimensions: &[u32],
        line: usize,
    ) -> Result<Arc<Self>> {
        for &count in dimensions.iter().rev() {
            let stride = element.bytes.next_multiple_of(16);
            let bytes = stride.saturating_mul(count);
            let depth = element.depth + 1;
            element = Self::checked(Kind::Array(element, count, stride), bytes, depth, line)?;
        }
        Ok(element)
    }

    pub(super) fn record(
        name: &str,
        fields: &[(String, Pair)],
        order: usize,
        line: usize,
    ) -> Result<Arc<Self>> {
        let mut bytes = 0u32;
        let mut depth = 1;
        let mut result = Vec::new();
        for (name, nodes) in fields {
            let node = &nodes[order];
            let offset = bytes.next_multiple_of(node.align);
            bytes = (offset + node.bytes).min(BLOCK_BYTES + 1);
            depth = depth.max(node.depth + 1);
            result.push(Member {
                name: name.clone(),
                offset,
                node: node.clone(),
            });
        }
        Self::checked(
            Kind::Record(name.to_owned(), result),
            bytes.next_multiple_of(16),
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
