//! Frozen single-instance static geometry for general shaders (`1..=4` vec4
//! attributes, optional `UINT16` indices). Staged inputs upload lazily to a
//! persistent read-only GPU buffer so steady-state frames avoid CPU vertex
//! expansion, repacking and staging copies.
use super::*;
use std::sync::{Arc, LazyLock, Mutex};
use triangle::list::GeneralMeshLayout;

static STAGED_POOL: LazyLock<Mutex<Vec<Vec<u8>>>> = LazyLock::new(|| Mutex::new(Vec::new()));
const STAGED_POOL_MAX: usize = 16;
const STAGED_POOL_MIN_BYTES: usize = 4096;
const STAGED_POOL_MAX_BYTES: usize = 2 << 20;

/// Immutable interleaved general vertex buffer + optional `u16` index list,
/// lazily backed by a persistent GPU buffer per render device.
#[derive(Debug)]
pub struct GeneralMesh {
    vertices: usize,
    instances: usize,
    attrs: u8,
    inst_mask: u8,
    indices_len: usize,
    inline_staged: bool,
    staged: Vec<u8>,
    first_points: [[f32; 2]; 3],
    first_z: [f32; 3],
    first_w: [f32; 3],
    first_extra: [[[f32; 4]; 3]; 3],
    gpu: Mutex<Option<(u64, Buffer, u64)>>,
}

impl Drop for GeneralMesh {
    fn drop(&mut self) {
        if self.inline_staged
            && (STAGED_POOL_MIN_BYTES..=STAGED_POOL_MAX_BYTES).contains(&self.staged.capacity())
            && let Ok(mut pool) = STAGED_POOL.try_lock()
            && pool.len() < STAGED_POOL_MAX
        {
            let mut buf = std::mem::take(&mut self.staged);
            buf.clear();
            pool.push(buf);
        }
    }
}

impl GeneralMesh {
    /// Acquire a pooled staging `Vec<u8>` with at least `needed` bytes of
    /// capacity to avoid glibc `mmap`/`munmap` + demand-zero page faults on
    /// per-frame dynamic meshes (>= 128 KiB).
    pub fn take_staged_buf(needed: usize) -> io::Result<Vec<u8>> {
        if (STAGED_POOL_MIN_BYTES..=STAGED_POOL_MAX_BYTES).contains(&needed)
            && let Ok(mut pool) = STAGED_POOL.try_lock()
        {
            let max_cap = needed.saturating_mul(2).max(65536);
            let mut best: Option<(usize, usize)> = None;
            for (idx, buf) in pool.iter().enumerate() {
                let cap = buf.capacity();
                if cap >= needed && cap <= max_cap && best.is_none_or(|(_, bc)| cap < bc) {
                    best = Some((idx, cap));
                }
            }
            if let Some((idx, _)) = best {
                let mut buf = pool.swap_remove(idx);
                buf.clear();
                return Ok(buf);
            }
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(needed)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        Ok(buf)
    }
    /// Validate dimensions and return `(stride, index_offset, input_bytes)`
    /// for packing staged vertex and optional `u16` index bytes.
    pub fn staged_layout(
        vertices: usize,
        indices_len: usize,
        attrs: u8,
    ) -> io::Result<(usize, usize, usize)> {
        let layout =
            GeneralMeshLayout::new(vertices, indices_len, attrs, 0).map_err(io::Error::other)?;
        Ok((layout.stride(), layout.index_offset(), layout.input_bytes()))
    }

    /// Validate instanced dimensions and return
    /// `(vert_stride, inst_stride, instance_offset, index_offset, input_bytes)`.
    pub fn staged_layout_instanced(
        vertices: usize,
        indices_len: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u8,
    ) -> io::Result<(usize, usize, usize, usize, usize)> {
        let layout =
            GeneralMeshLayout::new_instanced(vertices, indices_len, instances, attrs, inst_mask, 0)
                .map_err(io::Error::other)?;
        Ok((
            layout.stride(),
            layout.inst_stride(),
            layout.instance_offset(),
            layout.index_offset(),
            layout.input_bytes(),
        ))
    }

    pub fn new(
        vertices: usize,
        attrs: u8,
        indices_len: usize,
        staged: Vec<u8>,
        first: [[[f32; 4]; 3]; 8],
        inline_staged: bool,
    ) -> io::Result<Self> {
        Self::new_instanced(
            vertices,
            1,
            attrs,
            0,
            indices_len,
            staged,
            first,
            inline_staged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_instanced(
        vertices: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u8,
        indices_len: usize,
        staged: Vec<u8>,
        first: [[[f32; 4]; 3]; 8],
        inline_staged: bool,
    ) -> io::Result<Self> {
        let layout =
            GeneralMeshLayout::new_instanced(vertices, indices_len, instances, attrs, inst_mask, 0)
                .map_err(io::Error::other)?;
        if staged.len() != layout.input_bytes() {
            return Err(invalid("general mesh staged byte count mismatch"));
        }
        if first
            .iter()
            .take(usize::from(attrs))
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite general mesh template vertex"));
        }
        let first_points = std::array::from_fn(|v| [first[0][v][0], first[0][v][1]]);
        let first_z = std::array::from_fn(|v| first[0][v][2]);
        let first_w = std::array::from_fn(|v| first[0][v][3]);
        let first_extra = [first[1], first[2], first[3]];
        Ok(Self {
            vertices,
            instances,
            attrs,
            inst_mask,
            indices_len,
            inline_staged,
            staged,
            first_points,
            first_z,
            first_w,
            first_extra,
            gpu: Mutex::new(None),
        })
    }

    pub fn instances(&self) -> usize {
        self.instances
    }

    pub fn inst_mask(&self) -> u8 {
        self.inst_mask
    }

    pub fn is_inline(&self) -> bool {
        self.inline_staged
    }

    pub fn vertices(&self) -> usize {
        self.vertices
    }

    pub fn attrs(&self) -> u8 {
        self.attrs
    }

    pub fn indices_len(&self) -> usize {
        self.indices_len
    }

    pub fn triangles(&self) -> usize {
        let per = if self.indices_len > 0 {
            self.indices_len / 3
        } else {
            self.vertices / 3
        };
        per * self.instances
    }

    pub fn bytes(&self) -> usize {
        self.staged.len()
    }

    pub fn staged(&self) -> &[u8] {
        &self.staged
    }

    pub fn layout(&self, streams: u8) -> io::Result<GeneralMeshLayout> {
        GeneralMeshLayout::new_instanced(
            self.vertices,
            self.indices_len,
            self.instances,
            self.attrs,
            self.inst_mask,
            streams,
        )
        .map_err(io::Error::other)
    }

    pub(in crate::triangle::batch) fn gpu_slice(
        &self,
        device: &Device,
    ) -> io::Result<(Buffer, u64)> {
        let dev_id = device.id();
        {
            let guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((id, bo, off)) = guard.as_ref()
                && *id == dev_id
                && !device.is_lost()
            {
                return Ok((bo.clone(), *off));
            }
        }
        let (bo, off) = device.allocate_mesh_slice(&self.staged)?;
        let mut guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((dev_id, bo.clone(), off));
        Ok((bo, off))
    }
}

#[derive(Clone, Copy)]
pub(super) struct GeneralDraw<'s, 'a> {
    pub(super) mesh: &'a Arc<GeneralMesh>,
    pub(super) program: &'a Program,
    pub(super) uniforms: &'a [f32],
    pub(super) texture: Option<&'a crate::SampledImage>,
    pub(super) state: &'s RasterState,
}

impl<'a> GeneralDraw<'_, 'a> {
    pub(super) fn head(self, size: [u32; 2], stride: u32) -> RasterDraw<'a> {
        let pos_w = (self.program.position_components() == 4).then_some(self.mesh.first_w);
        let pos_z = (self.program.position_components() >= 3).then_some(self.mesh.first_z);
        let is_general = self.program.is_general();
        let uv = (!is_general && self.program.uv_attribute().is_some())
            .then(|| self.mesh.first_extra[0].map(|v| [v[0], v[1]]));
        let colors = (!is_general && self.program.color_attribute().is_some())
            .then_some(self.mesh.first_extra[1]);
        RasterDraw {
            texture: self.texture,
            occlusion: None,
            extra: (is_general && self.mesh.attrs > 1).then_some(&self.mesh.first_extra),
            draw: BatchDraw {
                program: self.program,
                uniforms: self.uniforms,
                triangle: Triangle {
                    size,
                    stride,
                    points: self.mesh.first_points,
                    color: [0; 4],
                    clear: [0; 4],
                },
            },
            state: RasterState {
                position_z: pos_z,
                position_w: pos_w,
                uv,
                colors,
                ..*self.state
            },
        }
    }
}
