use super::*;

#[test]
fn busy_or_missing_input_rejects_before_removing_the_packet_and_retry_can_reserve() {
    let d = fixture();
    let p = Arc::new(shader());
    let target = Buffer::retirement_fixture_at(&d, 1);
    let source = Buffer::retirement_fixture_at(&d, 2);
    let draw = request(&p, &source);
    let prepare = |program, inputs: &[&Fence]| {
        d.prepare_indirect_group_at(
            color(&target, true),
            2048,
            None,
            draw,
            program,
            false,
            inputs,
            RasterState::default(),
        )
    };
    let busy = target.image_read().unwrap();
    assert_eq!(
        prepare(p.clone(), &[]).err().unwrap().kind(),
        io::ErrorKind::WouldBlock
    );
    source.begin_image_write(None).unwrap().complete();
    drop(busy);
    let write = source.begin_image_write(None).unwrap();
    assert_eq!(
        prepare(p.clone(), &[]).err().unwrap().kind(),
        io::ErrorKind::WouldBlock
    );
    target.begin_image_write(None).unwrap().complete();
    write.complete();
    let foreign = test_fence(&fixture(), Status::Success);
    let failed = test_fence(&d, Status::Failed(libc::EINVAL));
    assert!(prepare(p.clone(), &[&foreign]).is_err());
    assert!(prepare(p.clone(), &[&failed]).is_err());
    assert!(prepare(Arc::new(shader()), &[]).is_err());
    let token = prepare(p.clone(), &[]).unwrap();
    assert!(target.image_read().is_err());
    assert!(source.begin_image_write(None).is_err());
    drop(token);
    assert!(!target.image_failed());
    target.begin_image_write(None).unwrap().complete();
    source.begin_image_write(None).unwrap().complete();
    assert_eq!(
        prepare(p.clone(), &[])
            .unwrap()
            .launch(Duration::ZERO)
            .unwrap_err()
            .kind(),
        io::ErrorKind::TimedOut
    );
    assert!(target.image_read().is_ok());
}

#[test]
fn the_token_keeps_the_linked_generation_and_all_buffer_windows_through_consumption() {
    let d = fixture();
    let p = Arc::new(shader());
    let program = Arc::downgrade(&p);
    let target = Buffer::retirement_fixture_at(&d, 1);
    let command = Buffer::retirement_fixture_at(&d, 2);
    let vertices = Buffer::retirement_fixture_at(&d, 3);
    let indices = Buffer::retirement_fixture_at(&d, 4);
    let pins = [&target, &command, &vertices, &indices].map(|b| Arc::downgrade(&b.0));
    let draw = IndirectBatch {
        vertices: &vertices,
        indices: Some((&indices, 137, 3, 1)),
        ..request(&p, &command)
    };
    let prior = test_fence(&d, Status::Success);
    let expected = prior.id();
    let clear = Some([9, 19, 27, 255]);
    let token = d
        .prepare_indirect_group_at(
            color(&target, true),
            2048,
            clear,
            draw,
            p.clone(),
            true,
            &[&prior, &prior],
            RasterState::default(),
        )
        .unwrap();
    drop((target, command, vertices, indices, p, prior, d));
    assert!(program.upgrade().is_some());
    assert!(pins.iter().all(|p| p.upgrade().is_some()));
    std::thread::spawn(move || {
        let slice = token.draw();
        assert_eq!(slice.command.handle(), 2);
        assert_eq!(
            (
                slice.vertices.handle(),
                slice.vertex_offset,
                slice.vertex_bytes
            ),
            (3, 64, 128)
        );
        assert_eq!(
            slice.indices.map(|(b, o, n, w)| (b.handle(), o, n, w)),
            Some((4, 137, 3, 1))
        );
        let a = &token.admission;
        assert_eq!(
            (a.target.handle(), a.offset, a.bgra, a.mode),
            (1, 2048, true, SampleMode::Layered4)
        );
        let mut count = 0;
        a.run(slice, Duration::from_secs(5), |_, load, waits, owner| {
            assert_eq!(waits.len(), 1);
            if count == 0 {
                assert_eq!(waits[0].id(), expected);
                assert_eq!(load, clear);
            } else {
                assert_eq!(load, None);
            }
            let (fence, retire) = group_fragment(&a.device, owner);
            retire(Status::Success);
            count += 1;
            Ok(fence)
        })
        .unwrap();
        assert_eq!(count, 8);
    })
    .join()
    .unwrap();
    assert!(pins.iter().all(|p| p.upgrade().is_none()));
    assert!(program.upgrade().is_none());
}

#[test]
fn occlusion_preparation_is_device_bound_and_an_unissued_token_remains_empty() {
    let d = fixture();
    let p = Arc::new(shader());
    let target = Buffer::retirement_fixture_at(&d, 1);
    let source = Buffer::retirement_fixture_at(&d, 2);
    let draw = request(&p, &source);
    let prepare = |query: &crate::Occlusion| {
        d.prepare_indirect_group_at_with_occlusion(
            color(&target, true),
            0,
            None,
            draw,
            p.clone(),
            false,
            &[],
            RasterState::default(),
            Some(query),
        )
    };
    let q = crate::Occlusion::inert(&d, 3);
    let wrong = crate::Occlusion::inert(&fixture(), 3);
    assert!(prepare(&wrong).is_err());
    let busy = target.image_read().unwrap();
    assert_eq!(prepare(&q).err().unwrap().kind(), io::ErrorKind::WouldBlock);
    drop(busy);
    let unissued = prepare(&q).unwrap();
    assert!(target.image_read().is_err());
    assert!(source.begin_image_write(None).is_err());
    drop(unissued);
    drop(target.image_read().unwrap());
    source.begin_image_write(None).unwrap().complete();
    assert_eq!(q.read().unwrap_err().kind(), io::ErrorKind::NotFound);
}
