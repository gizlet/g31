//! Messages for the person who runs a program on this driver. OpenGL and
//! Vulkan have no way to say why a draw is missing or a device is gone.
use std::{
    collections::BTreeSet,
    fmt,
    io::{self, Write},
    sync::Mutex,
};

/// Different messages that one process may write.
const LIMIT: usize = 64;

/// Write a message to the error stream, once for each text.
pub fn report(message: fmt::Arguments<'_>) {
    static SEEN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let text = message.to_string();
    if first_time(&mut SEEN.lock().unwrap_or_else(|e| e.into_inner()), &text) {
        // Unlike `eprintln`, this accepts a closed stream.
        let _ = writeln!(io::stderr(), "g31: {text}");
    }
}

/// Whether memory or GPU addresses ran out. Storage that finished passes keep
/// for later ones can then be in the way.
pub fn out_of_memory(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::OutOfMemory
        || matches!(e.raw_os_error(), Some(libc::ENOMEM | libc::ENOSPC))
}

fn first_time(seen: &mut BTreeSet<String>, text: &str) -> bool {
    seen.len() < LIMIT && seen.insert(text.to_owned())
}

#[test]
fn a_message_is_written_once_and_their_number_is_limited() {
    let mut seen = BTreeSet::new();
    assert!(first_time(&mut seen, "a"));
    assert!(!first_time(&mut seen, "a"));
    let written = (0..2 * LIMIT)
        .filter(|i| first_time(&mut seen, &i.to_string()))
        .count();
    assert_eq!(written, LIMIT - 1);
}
