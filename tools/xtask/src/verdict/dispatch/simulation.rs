//! Workstation rehearsal of task selection and invalidation. This type has
//! no device identity, Capture, or mechanism for publishing an evidence tree.
use super::*;

pub(super) fn rehearse(
    scope: Scope,
    matrix: &Matrix,
    c: &Candidate,
    dir: &Path,
) -> Result<Summary> {
    let mut draft = plan::plan(scope, matrix, c, &dir.join("absent"), &[])?;
    let total = draft.tasks.len();
    ensure!(total >= 3, "insufficient tasks for interruption test");
    let mut state = BTreeSet::new();
    let mut events = Vec::new();
    let mut stages = vec![];
    // Fail the first case, interrupt halfway through the next independent
    // cases, resume in identical conditions, then change a single board.
    let changed = draft.tasks[0].board.clone();
    for pass in 0..3 {
        let mut attempted = 0;
        let mut reused = 0;
        for (at, t) in draft.tasks.iter_mut().enumerate() {
            let device = build::digest(format!("simulation:{}", t.board).as_bytes());
            t.task_sha256 = Some(plan::identity(
                &c.digest,
                &matrix.digest,
                &t.board,
                &t.case,
                &t.mode,
                &device,
            ));
            let altered = pass == 2 && t.board == changed;
            let conditions = build::digest(if altered {
                b"simulation:changed"
            } else {
                b"simulation:initial"
            });
            bind(t, &conditions, !altered)?;
            let id = t.task_sha256.as_ref().unwrap();
            let action = if state.contains(id) {
                reused += 1;
                "reuse"
            } else if pass == 0 && at == total / 2 {
                "interrupted"
            } else {
                attempted += 1;
                if pass == 0 && at == 0 {
                    "failure"
                } else {
                    state.insert(id.clone());
                    "complete"
                }
            };
            serde_json::to_writer(
                &mut events,
                &json!({"simulation":true,"pass":pass,"board":t.board,
                "case":t.case,"mode":t.mode,"key":id,"action":action}),
            )?;
            events.push(b'\n');
            if action == "interrupted" {
                break;
            }
        }
        let changed_count = draft.tasks.iter().filter(|t| t.board == changed).count();
        let expected = [
            (total / 2, 0),
            (total - total / 2 + 1, total / 2 - 1),
            (changed_count, total - changed_count),
        ][pass];
        ensure!((attempted, reused) == expected, "resume identity mismatch");
        stages.push(json!({"attempted":attempted,"reused":reused}));
    }
    journal::write(&dir.join("rehearsal.jsonl"), &events)?;
    Ok(Summary {
        simulation: true,
        session: dir.to_owned(),
        selected: total,
        rehearsal: Some(
            json!({"stages":stages,"changed_board":changed,"manifest_sha256":c.digest,"plan_sha256":matrix.digest}),
        ),
        ..Summary::default()
    })
}
