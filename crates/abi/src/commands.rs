//! Commands of extensions that do what a command of the core does. All libraries
//! look names up here first, so that none of them has to know a command twice.
use std::ffi::CStr;

/// The endings of the commands of extensions, with the commands of the core that
/// also exist with each of them.
const SECOND_NAMES: &[(&str, &[&CStr])] = &[
    (
        "APPLE",
        &[
            c"glClientWaitSync",
            c"glDeleteSync",
            c"glFenceSync",
            c"glGetInteger64v",
            c"glGetSynciv",
            c"glIsSync",
            c"glWaitSync",
        ],
    ),
    (
        "ARB",
        &[
            c"glActiveTexture",
            c"glBindBuffer",
            c"glBufferData",
            c"glBufferSubData",
            c"glClientActiveTexture",
            c"glCompressedTexImage2D",
            c"glCompressedTexSubImage2D",
            c"glDeleteBuffers",
            c"glDrawArraysInstanced",
            c"glDrawBuffers",
            c"glDrawElementsInstanced",
            c"glGenBuffers",
            c"glGetBufferParameteriv",
            c"glGetBufferPointerv",
            c"glGetBufferSubData",
            c"glGetCompressedTexImage",
            c"glIsBuffer",
            c"glMapBuffer",
            c"glMultiTexCoord1d",
            c"glMultiTexCoord1dv",
            c"glMultiTexCoord1f",
            c"glMultiTexCoord1fv",
            c"glMultiTexCoord1i",
            c"glMultiTexCoord1iv",
            c"glMultiTexCoord1s",
            c"glMultiTexCoord1sv",
            c"glMultiTexCoord2d",
            c"glMultiTexCoord2dv",
            c"glMultiTexCoord2f",
            c"glMultiTexCoord2fv",
            c"glMultiTexCoord2i",
            c"glMultiTexCoord2iv",
            c"glMultiTexCoord2s",
            c"glMultiTexCoord2sv",
            c"glMultiTexCoord3d",
            c"glMultiTexCoord3dv",
            c"glMultiTexCoord3f",
            c"glMultiTexCoord3fv",
            c"glMultiTexCoord3i",
            c"glMultiTexCoord3iv",
            c"glMultiTexCoord3s",
            c"glMultiTexCoord3sv",
            c"glMultiTexCoord4d",
            c"glMultiTexCoord4dv",
            c"glMultiTexCoord4f",
            c"glMultiTexCoord4fv",
            c"glMultiTexCoord4i",
            c"glMultiTexCoord4iv",
            c"glMultiTexCoord4s",
            c"glMultiTexCoord4sv",
            c"glSampleCoverage",
            c"glUnmapBuffer",
            c"glVertexAttribDivisor",
        ],
    ),
    (
        "EXT",
        &[
            c"glActiveShaderProgram",
            c"glBeginQuery",
            c"glBeginTransformFeedback",
            c"glBindBufferBase",
            c"glBindBufferRange",
            c"glBindFragDataLocationIndexed",
            c"glBindFramebuffer",
            c"glBindProgramPipeline",
            c"glBindRenderbuffer",
            c"glBlendColor",
            c"glBlendEquation",
            c"glBlendEquationSeparate",
            c"glBlendEquationSeparatei",
            c"glBlendEquationi",
            c"glBlendFuncSeparate",
            c"glBlendFuncSeparatei",
            c"glBlendFunci",
            c"glBlitFramebuffer",
            c"glCheckFramebufferStatus",
            c"glColorMaski",
            c"glCopyImageSubData",
            c"glCreateShaderProgramv",
            c"glDeleteFramebuffers",
            c"glDeleteProgramPipelines",
            c"glDeleteQueries",
            c"glDeleteRenderbuffers",
            c"glDisablei",
            c"glDrawArraysInstanced",
            c"glDrawBuffers",
            c"glDrawElementsBaseVertex",
            c"glDrawElementsInstanced",
            c"glDrawElementsInstancedBaseVertex",
            c"glDrawRangeElements",
            c"glDrawRangeElementsBaseVertex",
            c"glEnablei",
            c"glEndQuery",
            c"glEndTransformFeedback",
            c"glFlushMappedBufferRange",
            c"glFramebufferRenderbuffer",
            c"glFramebufferTexture2D",
            c"glFramebufferTextureLayer",
            c"glGenFramebuffers",
            c"glGenProgramPipelines",
            c"glGenQueries",
            c"glGenRenderbuffers",
            c"glGenerateMipmap",
            c"glGetFragDataIndex",
            c"glGetFragDataLocation",
            c"glGetFramebufferAttachmentParameteriv",
            c"glGetInteger64v",
            c"glGetProgramPipelineInfoLog",
            c"glGetProgramPipelineiv",
            c"glGetProgramResourceLocationIndex",
            c"glGetQueryObjecti64v",
            c"glGetQueryObjectiv",
            c"glGetQueryObjectui64v",
            c"glGetQueryObjectuiv",
            c"glGetQueryiv",
            c"glGetRenderbufferParameteriv",
            c"glGetSamplerParameterIiv",
            c"glGetSamplerParameterIuiv",
            c"glGetTexParameterIiv",
            c"glGetTexParameterIuiv",
            c"glGetTransformFeedbackVarying",
            c"glIsEnabledi",
            c"glIsFramebuffer",
            c"glIsProgramPipeline",
            c"glIsQuery",
            c"glIsRenderbuffer",
            c"glMapBufferRange",
            c"glMultiDrawArrays",
            c"glMultiDrawElements",
            c"glMultiDrawElementsBaseVertex",
            c"glPrimitiveBoundingBox",
            c"glProgramParameteri",
            c"glProgramUniform1f",
            c"glProgramUniform1fv",
            c"glProgramUniform1i",
            c"glProgramUniform1iv",
            c"glProgramUniform1ui",
            c"glProgramUniform1uiv",
            c"glProgramUniform2f",
            c"glProgramUniform2fv",
            c"glProgramUniform2i",
            c"glProgramUniform2iv",
            c"glProgramUniform2ui",
            c"glProgramUniform2uiv",
            c"glProgramUniform3f",
            c"glProgramUniform3fv",
            c"glProgramUniform3i",
            c"glProgramUniform3iv",
            c"glProgramUniform3ui",
            c"glProgramUniform3uiv",
            c"glProgramUniform4f",
            c"glProgramUniform4fv",
            c"glProgramUniform4i",
            c"glProgramUniform4iv",
            c"glProgramUniform4ui",
            c"glProgramUniform4uiv",
            c"glProgramUniformMatrix2fv",
            c"glProgramUniformMatrix2x3fv",
            c"glProgramUniformMatrix2x4fv",
            c"glProgramUniformMatrix3fv",
            c"glProgramUniformMatrix3x2fv",
            c"glProgramUniformMatrix3x4fv",
            c"glProgramUniformMatrix4fv",
            c"glProgramUniformMatrix4x2fv",
            c"glProgramUniformMatrix4x3fv",
            c"glProvokingVertex",
            c"glQueryCounter",
            c"glRenderbufferStorage",
            c"glRenderbufferStorageMultisample",
            c"glSamplerParameterIiv",
            c"glSamplerParameterIuiv",
            c"glTexParameterIiv",
            c"glTexParameterIuiv",
            c"glTexStorage2D",
            c"glTexStorage3D",
            c"glTransformFeedbackVaryings",
            c"glUseProgramStages",
            c"glValidateProgramPipeline",
            c"glVertexAttribDivisor",
        ],
    ),
    ("KHR", &[c"glBlendBarrier", c"glMaxShaderCompilerThreads"]),
    ("NV", &[c"glDrawBuffers", c"glReadBuffer"]),
    (
        "OES",
        &[
            c"glBindVertexArray",
            c"glBlendEquationSeparatei",
            c"glBlendEquationi",
            c"glBlendFuncSeparatei",
            c"glBlendFunci",
            c"glColorMaski",
            c"glCompressedTexImage3D",
            c"glCompressedTexSubImage3D",
            c"glCopyImageSubData",
            c"glCopyTexSubImage3D",
            c"glDeleteVertexArrays",
            c"glDisablei",
            c"glDrawElementsBaseVertex",
            c"glDrawElementsInstancedBaseVertex",
            c"glDrawRangeElementsBaseVertex",
            c"glEnablei",
            c"glFramebufferTexture3D",
            c"glGenVertexArrays",
            c"glGetBufferPointerv",
            c"glGetSamplerParameterIiv",
            c"glGetSamplerParameterIuiv",
            c"glGetTexParameterIiv",
            c"glGetTexParameterIuiv",
            c"glIsEnabledi",
            c"glIsVertexArray",
            c"glMapBuffer",
            c"glPrimitiveBoundingBox",
            c"glSamplerParameterIiv",
            c"glSamplerParameterIuiv",
            c"glTexImage3D",
            c"glTexParameterIiv",
            c"glTexParameterIuiv",
            c"glTexSubImage3D",
            c"glUnmapBuffer",
        ],
    ),
];

/// The command of the core that does what `name` does, or `name` itself.
pub fn plain(name: &CStr) -> &CStr {
    let bytes = name.to_bytes();
    SECOND_NAMES
        .iter()
        .filter_map(|(ending, commands)| Some((bytes.strip_suffix(ending.as_bytes())?, commands)))
        .find_map(|(start, commands)| commands.iter().find(|command| command.to_bytes() == start))
        .copied()
        .unwrap_or(name)
}

/// All commands that have a second name, as pairs of that and the name in the core.
pub fn second_names() -> impl Iterator<Item = (String, &'static CStr)> {
    SECOND_NAMES.iter().flat_map(|(ending, commands)| {
        commands
            .iter()
            .map(move |command| (format!("{}{ending}", command.to_string_lossy()), *command))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn second_names_lead_to_the_core_and_others_stay() {
        for (_, commands) in SECOND_NAMES {
            assert!(commands.is_sorted_by(|a, b| a < b), "{commands:?}");
        }
        for (second, core) in second_names() {
            let second = CString::new(second).unwrap();
            assert_eq!(plain(&second), core);
            assert_eq!(plain(core), core);
        }
        // Commands without a counterpart in the core, also because of other rules.
        for name in [
            c"glDiscardFramebufferEXT",
            c"glBindFragDataLocationEXT",
            c"glEGLImageTargetTexture2DOES",
            c"glGetHandleARB",
            c"glDrawArraysEXT",
            c"EXT",
            c"",
        ] {
            assert_eq!(plain(name), name);
        }
    }
}
