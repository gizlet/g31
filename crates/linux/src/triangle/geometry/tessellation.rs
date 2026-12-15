//! TCS and TES consume private post-VS records. With a downstream GS,
//! a first scan ranks only live tessellated primitives per instance. A
//! second, independent scan compacts actual GS output in invocation order.
use super::*;
use g31_compiler::tessellation::Pipeline as Tessellation;
#[cfg(test)]
mod tests;

struct Patches {
    shape: Shape,
    control_vertices: u32,
    tessellated: u32,
    local: u32,
    sharing: u32,
    invocations: u32,
    geometry: bool,
    counter: bool,
}

impl Patches {
    fn new(
        p: &Tessellation,
        program: &Program,
        uniforms: usize,
        vertices: usize,
    ) -> io::Result<Self> {
        use Arena::*;
        let input = capture_input(program, uniforms, vertices)?;
        let patches = p.patches();
        let control_vertices = p.control_vertices();
        let local = p.slots().min(64);
        let tessellated = multiply(patches, p.slots())?;
        let invocations = p.invocations();
        if !(1..=65535).contains(&patches)
            || multiply(patches, p.input_vertices())? as usize != vertices
            || !(1..=64).contains(&control_vertices)
            || !(1..=3).contains(&p.tess_width())
            || !(1..=64).contains(&invocations)
            || multiply(tessellated, invocations)? != p.segments()
            || !p.slots().is_multiple_of(local)
            || !(p.slots() / local).is_power_of_two()
        {
            return Err(invalid(
                "invalid tessellation patch, topology or invocation count",
            ));
        }
        let mut shape = Shape::output(
            input,
            patches,
            p.segments(),
            p.output_vertices(),
            p.capacity(),
            p.segment_stride(),
        )?;
        shape.sizes[index(Control)] = multiply(multiply(patches, control_vertices)?, VERTEX)?;
        if p.has_geometry() {
            let stride = HEADER + p.tess_width() * VERTEX;
            shape.scan_storage(Evaluated, [RankA, RankB], tessellated, stride)?;
            shape.sizes[index(Ranked)] = multiply(tessellated, stride)?;
        } else if invocations != 1
            || p.output_vertices() != p.tess_width()
            || p.capacity() != p.tess_width()
        {
            return Err(invalid(
                "TES must produce one complete primitive per segment",
            ));
        }
        shape.check_arenas(p.arenas())?;
        Ok(Self {
            shape,
            control_vertices,
            tessellated,
            local,
            sharing: p.slots() / local,
            invocations,
            geometry: p.has_geometry(),
            counter: p.uses_counter(),
        })
    }

    fn schedule(&self, stages: &[Stage<'_>], first: u32, per_instance: u32) -> io::Result<()> {
        use Arena::*;
        let shape = &self.shape;
        let patches = shape.groups;
        // The optional rank scan resets IDs at every complete instance.
        // A split within a single instance would lose its prior live count.
        if !(1..=EXACT).contains(&per_instance)
            || first > EXACT - patches
            || self.geometry
                && (!first.is_multiple_of(per_instance) || !patches.is_multiple_of(per_instance))
        {
            return Err(invalid(
                "tessellation batch has an invalid patch or instance origin",
            ));
        }
        let mut steps = stages.iter();
        let control = next(&mut steps)?;
        let atomic = control.kernel.uses_counter();
        if atomic && !self.counter || !self.geometry && atomic != self.counter {
            return Err(invalid("inconsistent tessellation atomic storage"));
        }
        stage(
            control,
            shape.whole(Input),
            shape.whole(Control),
            [patches, self.control_vertices, 1],
            &[first as f32, per_instance as f32],
            atomic,
        )?;
        let tess_output = if self.geometry {
            shape.payload(Evaluated, RankA)
        } else {
            shape.payload(Segments, ScanA)
        };
        stage(
            next(&mut steps)?,
            shape.whole(Control),
            tess_output,
            [multiply(patches, self.sharing)?, self.local, self.sharing],
            &[],
            false,
        )?;
        if self.geometry {
            let n = self.tessellated;
            shape.scan(&mut steps, Evaluated, [RankA, RankB], n)?;
            let slots_per_instance = multiply(per_instance, n / patches)?;
            let rank = next(&mut steps)?;
            if !rank.kernel.gathers_words() {
                return Err(invalid("missing geometry rank lookup"));
            }
            stage(
                rank,
                shape.whole(Evaluated),
                shape.whole(Ranked),
                [n, 1, 1],
                &[slots_per_instance as f32],
                false,
            )?;
            stage(
                next(&mut steps)?,
                shape.whole(Ranked),
                shape.payload(Segments, ScanA),
                [n, self.invocations, 1],
                &[],
                self.counter && !atomic,
            )?;
        }
        shape.finish(&mut steps)
    }
}

impl Device {
    /// Dispatch a complete patch batch. A first patch index identifies
    /// continuation draws. With a downstream GS, batch boundaries must
    /// also be instance boundaries. The caller provides the initial SSBO
    /// counter value only for a pipeline that declares a counter.
    #[allow(
        clippy::too_many_arguments,
        reason = "The immutable capture, split origins, producer fences and counter belong to one dispatch"
    )]
    pub fn expand_tessellation(
        &self,
        program: &Program,
        values: &[f32],
        vertices: &[Vertex],
        pipeline: &Tessellation,
        first_patch: u32,
        patches_per_instance: u32,
        inputs: &[&Fence],
        initial: u32,
    ) -> io::Result<GeometryOutput> {
        let batch = Patches::new(pipeline, program, values.len(), vertices.len())?;
        let stages = pipeline
            .stages(first_patch, patches_per_instance)
            .map_err(io::Error::other)?;
        batch.schedule(&stages, first_patch, patches_per_instance)?;
        self.run_geometry(
            program,
            values,
            vertices,
            &batch.shape,
            &stages,
            inputs,
            initial,
        )
    }
}
