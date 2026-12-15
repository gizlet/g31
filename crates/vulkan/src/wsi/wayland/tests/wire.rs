//! A private protocol peer controls the order of Created / Failed,
//! wl_callback.done and wl_buffer.release over a real libwayland socket.
//! The peer exercises message ownership, never rendering or GPU import.
use super::*;
use std::{
    fs::File,
    io::{Read, Write},
    os::{fd::FromRawFd, unix::net::UnixStream},
    sync::mpsc::{self, Sender},
    thread,
};

fn send(mut peer: &UnixStream, id: u32, op: u16, payload: &[u32]) {
    let size = (payload.len() + 2) * 4;
    let mut data = Vec::with_capacity(size);
    for word in [id, (size as u32) << 16 | u32::from(op)]
        .iter()
        .chain(payload)
    {
        data.extend_from_slice(&word.to_ne_bytes());
    }
    peer.write_all(&data).unwrap();
}

fn global(peer: &UnixStream, registry: u32, name: u32, class: &str, version: u32) {
    let mut payload = vec![name, class.len() as u32 + 1];
    let mut bytes = class.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    payload.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes),
    );
    payload.push(version);
    send(peer, registry, 0, &payload);
}

fn done(peer: &UnixStream, callback: u32) {
    send(peer, callback, 0, &[42]);
    send(peer, 1, 1, &[callback]); // wl_display.delete_id
}

#[derive(Debug, PartialEq)]
enum Notice {
    Commit(u32, u32),
    Destroy(u32),
    Feedback(u32),
}

fn serve(mut peer: UnixStream, notices: Sender<Notice>, version: u32) {
    let mut registries = Vec::new();
    let (mut compositor, mut surface, mut dma, mut params) = (0, 0, 0, 0);
    let mut next_buffer = 0xff00_0000u32;
    let mut feedback = 0;
    let (mut callback, mut image, mut damage) = (None, None, false);
    loop {
        let mut header = [0; 8];
        if peer.read_exact(&mut header).is_err() {
            return;
        }
        let id = u32::from_ne_bytes(header[..4].try_into().unwrap());
        let opcode = u32::from_ne_bytes(header[4..].try_into().unwrap());
        let bytes = (opcode >> 16) as usize;
        assert!((8..=4096).contains(&bytes) && bytes.is_multiple_of(4));
        let mut payload = vec![0; bytes - 8];
        peer.read_exact(&mut payload).unwrap();
        let words: Vec<_> = payload
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect();
        match opcode as u16 {
            0 if id == 1 => done(&peer, words[0]),
            1 if id == 1 => {
                registries.push(words[0]);
                global(&peer, words[0], 1, "wl_compositor", 4);
                global(&peer, words[0], 2, "zwp_linux_dmabuf_v1", version);
            }
            0 if registries.contains(&id) => {
                let proxy = *words.last().unwrap();
                match words[0] {
                    1 => compositor = proxy,
                    2 => {
                        dma = proxy;
                        if version == 3 {
                            send(&peer, dma, 1, &[u32::from_le_bytes(*b"XR24"), 0, 0]);
                        }
                    }
                    other => panic!("unannounced global {other}"),
                }
            }
            0 if id == compositor => surface = words[0],
            1 if id == dma => params = words[0],
            3 if id == dma && version == 4 => {
                assert_eq!(words[1], surface);
                feedback = words[0];
                table(&peer, feedback);
                announce(&peer, feedback, 1);
                notices.send(Notice::Feedback(feedback)).unwrap();
            }
            1 if id == params => assert_eq!(words, [0, 0, 128, 0, 0]),
            2 if id == params => {
                assert_eq!(&words[1..], &[3, u32::from_le_bytes(*b"XR24"), 0]);
                match words[0] {
                    18 => send(&peer, params, 1, &[]),
                    17 => {
                        send(&peer, params, 0, &[next_buffer]);
                        next_buffer += 1;
                    }
                    _ => panic!("invalid image size"),
                }
            }
            3 if id == surface => callback = Some(words[0]),
            1 if id == surface => {
                assert_eq!(words[1..], [0, 0]);
                image = Some(words[0]);
            }
            9 if id == surface => {
                assert_eq!(words, [0, 0, 17, 3]);
                damage = true;
            }
            6 if id == surface => {
                assert!(std::mem::take(&mut damage));
                notices
                    .send(Notice::Commit(
                        image.take().unwrap(),
                        callback.take().unwrap_or(0),
                    ))
                    .unwrap();
            }
            0 if id >= 0xff00_0000 => notices.send(Notice::Destroy(id)).unwrap(),
            0 if id == surface || id == params || id == dma || id == feedback => (),
            op => panic!("unexpected request {id}@{op}"),
        }
    }
}

fn table(peer: &UnixStream, id: u32) {
    // linux-dmabuf v4 sends the format table as a read-only-to-the-client
    // file descriptor. The one XR24 entry has explicit linear modifier 0.
    let mut file = File::from(storage());
    file.write_all(b"XR24").unwrap();
    let mut words = [id, 12u32 << 16 | 1, 16];
    let mut data = libc::iovec {
        iov_base: words.as_mut_ptr().cast(),
        iov_len: size_of_val(&words),
    };
    let mut control = [0usize; 8];
    // SAFETY: the aligned ancillary block has space for one rights header
    // and fd. All referenced memory and both descriptors outlive sendmsg.
    unsafe {
        let mut msg: libc::msghdr = std::mem::zeroed();
        let bytes = size_of::<i32>() as u32;
        msg.msg_iov = &mut data;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = libc::CMSG_SPACE(bytes) as _;
        assert!(msg.msg_controllen <= size_of_val(&control));
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        assert!(!cmsg.is_null());
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(bytes) as _;
        libc::CMSG_DATA(cmsg)
            .cast::<i32>()
            .write_unaligned(file.as_raw_fd());
        assert_eq!(
            libc::sendmsg(peer.as_raw_fd(), &msg, libc::MSG_NOSIGNAL),
            12
        );
    }
}

fn announce(peer: &UnixStream, id: u32, device: u32) {
    let dev = [8, device, 0]; // a native LP64 dev_t, prefixed by its byte length
    send(peer, id, 2, &dev);
    send(peer, id, 4, &dev);
    send(peer, id, 6, &[0]);
    send(peer, id, 5, &[2, 0]); // u16 index 0 and protocol padding
    send(peer, id, 3, &[]);
    send(peer, id, 0, &[]);
}

fn storage() -> OwnedFd {
    // Only a sized fd is needed to check SCM_RIGHTS transfer and lifetime.
    let raw = unsafe { libc::memfd_create(c"wl-wire".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(raw >= 0);
    let file = unsafe { File::from_raw_fd(raw) };
    file.set_len(384).unwrap();
    file.into()
}

fn until(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < TIMEOUT);
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "requires dynamic libwayland-client 1.23+; private protocol socket only"]
fn real_queue_orders_callbacks_release_and_retired_storage() {
    assert!(available());
    let (socket, peer) = UnixStream::pair().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let (tx, rx) = mpsc::channel();
    let server = peer.try_clone().unwrap();
    let thread = thread::spawn(move || serve(server, tx, 3));
    {
        let app = Connection::from_socket(socket).unwrap();
        let (globals, mut queue) = registry_queue_init::<App>(&app).unwrap();
        let compositor = globals
            .bind::<WlCompositor, _, _>(&queue.handle(), 3..=4, ())
            .unwrap();
        let surface = compositor.create_surface(&queue.handle(), ());
        let mut state = App::default();
        let _cb = app.display().sync(&queue.handle(), ());
        let platform = unsafe { create(&foreign(&app, &surface)).unwrap() };
        assert!(platform.synchronous_present() && platform.mailbox());
        let frame = Frame {
            key: 11,
            size: [17, 3],
            format: Format::B8G8R8A8_UNORM,
            alpha: Alpha::OPAQUE,
            mode: vk::PresentModeKHR::FIFO,
        };
        let fd = storage();
        platform
            .register(frame, fd.try_clone().unwrap(), 128)
            .unwrap();
        assert_eq!(
            platform.register(Frame { key: 12, ..frame }, fd, 128),
            Err(CHANGED)
        );
        platform
            .register(Frame { key: 12, ..frame }, storage(), 128)
            .unwrap();
        assert_eq!(
            platform.register(
                Frame {
                    key: 13,
                    size: [18, 3],
                    ..frame
                },
                storage(),
                128
            ),
            Err(UNSUPPORTED)
        );
        queue.dispatch_pending(&mut state).unwrap();
        assert_eq!(state.0, 1);
        let present = |key| {
            until(|| match platform.present(key) {
                Ok(()) => true,
                Err(R::NOT_READY) => false,
                other => panic!("present {other:?}"),
            })
        };
        present(11);
        let Notice::Commit(first, credit) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        assert_ne!(credit, 0);
        assert!(!platform.released(11).unwrap());
        assert_eq!(platform.present(12), Err(R::NOT_READY));
        done(&peer, credit);
        present(12);
        let Notice::Commit(second, late) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        assert_ne!(late, 0);
        assert_ne!(first, second);
        assert!(!platform.released(11).unwrap());
        send(&peer, second, 0, &[]);
        until(|| platform.released(12).unwrap());
        // Release before callback permits acquisition, never another commit.
        assert_eq!(platform.present(12), Err(R::NOT_READY));
        platform.retire(11);
        assert!(rx.recv_timeout(Duration::from_millis(40)).is_err());
        send(&peer, first, 0, &[]);
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(first));
        platform.retire(12);
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(second));
        // Recreate the swapchain in MAILBOX while the final FIFO callback
        // is still outstanding. Neither commit is paced by that callback.
        for key in [21, 22] {
            let mailbox = Frame {
                key,
                mode: vk::PresentModeKHR::MAILBOX,
                ..frame
            };
            platform.register(mailbox, storage(), 128).unwrap();
            assert!(platform.status(mailbox).is_ok());
            present(key);
        }
        let Notice::Commit(older, 0) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        let Notice::Commit(newer, 0) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        assert!(!platform.released(21).unwrap());
        assert_eq!(platform.present(21), Err(R::NOT_READY));
        send(&peer, newer, 0, &[]);
        until(|| platform.released(22).unwrap());
        assert!(!platform.released(21).unwrap());
        platform.retire(21);
        send(&peer, older, 0, &[]);
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(older));
        drop(platform);
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(newer));
        // Events already in the compositor's output stream can arrive
        // after our private proxies disappear. They must not be redirected
        // to the application queue or invalidate the caller's connection.
        done(&peer, late);
        assert!(surface.is_alive());
        surface.destroy();
        queue.roundtrip(&mut state).unwrap();
        assert_eq!(state.0, 1);
    }
    thread.join().unwrap();
}

#[test]
#[ignore = "requires dynamic libwayland-client 1.23+; private protocol socket only"]
fn new_surface_feedback_obsoletes_old_imports_without_losing_their_releases() {
    let (socket, peer) = UnixStream::pair().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let (tx, rx) = mpsc::channel();
    let server = peer.try_clone().unwrap();
    let thread = thread::spawn(move || serve(server, tx, 4));
    {
        let app = Connection::from_socket(socket).unwrap();
        let (globals, queue) = registry_queue_init::<App>(&app).unwrap();
        let compositor = globals
            .bind::<WlCompositor, _, _>(&queue.handle(), 3..=4, ())
            .unwrap();
        let surface = compositor.create_surface(&queue.handle(), ());
        let platform = unsafe { create(&foreign(&app, &surface)).unwrap() };
        let Notice::Feedback(id) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        let frame = Frame {
            key: 41,
            mode: vk::PresentModeKHR::MAILBOX,
            size: [17, 3],
            format: Format::B8G8R8A8_UNORM,
            alpha: Alpha::OPAQUE,
        };
        platform.register(frame, storage(), 128).unwrap();
        until(|| platform.present(frame.key).is_ok());
        let Notice::Commit(old, 0) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        announce(&peer, id, 2);
        until(|| platform.status(frame) == Err(CHANGED));
        assert!(!platform.released(frame.key).unwrap());
        platform.retire(frame.key);
        platform
            .register(Frame { key: 42, ..frame }, storage(), 128)
            .unwrap();
        until(|| platform.present(42).is_ok());
        let Notice::Commit(new, 0) = rx.recv_timeout(TIMEOUT).unwrap() else {
            panic!()
        };
        send(&peer, old, 0, &[]);
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(old));
        assert!(!platform.released(42).unwrap());
        drop(platform); // no second release, and no re-use permitted
        assert_eq!(rx.recv_timeout(TIMEOUT).unwrap(), Notice::Destroy(new));
        surface.destroy();
    }
    thread.join().unwrap();
}
