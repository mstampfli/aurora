//! Client-side prediction & server reconciliation (netcode spec §6).
//!
//! The drift-proofing argument is structural: the *same* movement function
//! advances state on the predicting client, on the authoritative server, and
//! during reconciliation replay. There is no separate "client formula" to
//! diverge from the server's - which is exactly the bug class this is meant to
//! prevent.
//!
//! # The argument used to be false
//!
//! This file ran the game's `step` function through the TREE-WALKING
//! INTERPRETER while the game itself ran compiled machine code. Those are two
//! execution engines with two different sets of implemented constructs, so
//! "the same function on both sides" was not true - and the failure was silent,
//! because an interpreter error was mapped to "leave the state unchanged":
//!
//! ```ignore
//! Ok(Value::Int(n)) => n,
//! _ => state, // non-int / error: leave unchanged (lenient)
//! ```
//!
//! Measured: for `fn step(pos: i64, input: i64) -> i64 { pos + ((input as f64) *
//! 0.5) as i64 }` the interpreter answered `unsupported expression: cast`, so
//! the predictor advanced by 0 every tick, `reconcile` reported **no**
//! misprediction, and the client predicted standing still forever. The compiled
//! program answered 15.
//!
//! # What replaces it
//!
//! [`Step`] is the movement function as an abstraction, and the CALLER supplies
//! it - so the client hands in the very function pointer the game is running.
//! `aurora-net` sits below `aurora-codegen` in the dependency graph (codegen
//! depends on the runtime, the runtime depends on this crate), so it cannot name
//! the JIT type; a trait is how the compiled function reaches it without a cycle.
//!
//! And every failure is REPORTED. [`Predictor::predict`] and
//! [`Predictor::reconcile`] return `Result`, so a step that cannot run is a
//! netcode error the caller has to answer for, not a client that quietly stops
//! moving.

/// The one movement function, whatever compiled it.
///
/// Implemented for any `Fn(i128, i128) -> Result<i128, String>`, so a caller
/// holding a compiled function writes
/// `|s, i| jit.call_i64("step", &[s as i64, i as i64]).map(i128::from)` and the
/// predictor runs exactly the machine code the game runs.
pub trait Step {
    /// `step(state, input) -> state`, or why it could not run.
    fn step(&self, state: i128, input: i128) -> Result<i128, String>;
}

impl<F> Step for F
where
    F: Fn(i128, i128) -> Result<i128, String>,
{
    fn step(&self, state: i128, input: i128) -> Result<i128, String> {
        self(state, input)
    }
}

/// One recorded predicted tick.
#[derive(Clone, Copy, Debug)]
struct Frame {
    tick: u64,
    input: i128,
    predicted: i128,
}

pub struct Predictor<'a, S: Step> {
    step: &'a S,
    /// The current predicted state (1-D position, for the demo).
    state: i128,
    tick: u64,
    history: Vec<Frame>,
    /// Highest tick the server has already confirmed (for ignoring stale acks).
    last_acked: u64,
}

impl<'a, S: Step> Predictor<'a, S> {
    /// Create a predictor over the game's `step` function, starting at `initial`.
    pub fn new(step: &'a S, initial: i128) -> Predictor<'a, S> {
        Predictor {
            step,
            state: initial,
            tick: 0,
            history: Vec::new(),
            last_acked: 0,
        }
    }

    pub fn state(&self) -> i128 {
        self.state
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Advance one tick locally with `input`, recording it for later reconcile.
    ///
    /// A step that cannot run is an ERROR. It used to be "leave the state
    /// unchanged", which is indistinguishable from a player standing still and
    /// is therefore the one answer nobody notices.
    pub fn predict(&mut self, input: i128) -> Result<i128, String> {
        let next = self
            .step
            .step(self.state, input)
            .map_err(|e| format!("prediction step at tick {} failed: {e}", self.tick + 1))?;
        self.tick += 1;
        self.history.push(Frame {
            tick: self.tick,
            input,
            predicted: next,
        });
        self.state = next;
        Ok(next)
    }

    /// Apply an authoritative server snapshot: the server says that *after*
    /// `confirmed_tick` the state was `authoritative`. Returns `true` if this was
    /// a misprediction (a correction was applied), `false` if the prediction
    /// already matched (no visible correction - the common case when nothing
    /// diverged, proving same-function = no drift).
    pub fn reconcile(&mut self, confirmed_tick: u64, authoritative: i128) -> Result<bool, String> {
        // Ignore stale or duplicate snapshots for an already-acked tick.
        if confirmed_tick <= self.last_acked {
            return Ok(false);
        }
        let predicted_at = self
            .history
            .iter()
            .find(|f| f.tick == confirmed_tick)
            .map(|f| f.predicted);

        let mispredicted = predicted_at != Some(authoritative);

        // EVERYTHING FALLIBLE HAPPENS BEFORE ANYTHING IS COMMITTED, and the two
        // halves are kept apart deliberately. `last_acked` used to be assigned
        // at the top, above the replay below, which propagates with `?` - so a
        // step that could not run left the tick acked, some frames rewritten,
        // the state NOT snapped and the history untrimmed. The caller's natural
        // answer to that error, re-sending the snapshot, then fell through the
        // `confirmed_tick <= last_acked` guard above and got `Ok(false)`: no
        // misprediction, while the client sat on a state the server had already
        // contradicted. That is the "correction loop with no error" this module
        // exists to prevent, reached through the partial-failure path.
        //
        // Rolling the mutations back in the error path would be a second
        // description of what the function did, to be kept in step with the
        // first forever. Not mutating until the work has succeeded needs no
        // undo to be correct.
        let mut replayed: Vec<(usize, i128)> = Vec::new();
        let mut next_state = self.state;
        if mispredicted {
            // Snap to the authoritative state, then replay every unacked input
            // (tick > confirmed_tick) through the SAME step function.
            let mut s = authoritative;
            for (idx, f) in self.history.iter().enumerate() {
                if f.tick <= confirmed_tick {
                    continue;
                }
                s = self
                    .step
                    .step(s, f.input)
                    .map_err(|e| format!("reconcile replay of tick {} failed: {e}", f.tick))?;
                replayed.push((idx, s));
            }
            next_state = s;
        }

        // Commit. No step below this line can fail, so the predictor moves from
        // one consistent state to the next with no half-applied middle.
        for (idx, s) in replayed {
            self.history[idx].predicted = s;
        }
        self.state = next_state;
        self.last_acked = confirmed_tick;
        // Drop acked history.
        self.history.retain(|f| f.tick > confirmed_tick);
        Ok(mispredicted)
    }
}

/// The authoritative server: it advances state with the same `step` function.
/// Used in tests to produce snapshots the client reconciles against.
pub fn server_advance<S: Step>(step: &S, initial: i128, inputs: &[i128]) -> Result<i128, String> {
    let mut s = initial;
    for (i, &input) in inputs.iter().enumerate() {
        s = step
            .step(s, input)
            .map_err(|e| format!("server step {i} failed: {e}"))?;
    }
    Ok(s)
}

#[cfg(test)]
mod predict_tests {
    use super::*;

    /// The test double is a plain Rust closure, deliberately: what is under test
    /// here is the PREDICTOR's algorithm (snap, replay, ack, trim), and running
    /// an Aurora program to exercise it would drag a second execution engine
    /// back into the file this change exists to get it out of.
    fn mover() -> impl Step {
        |pos: i128, input: i128| Ok(pos + input)
    }

    #[test]
    fn matching_prediction_needs_no_correction() {
        // Client and server run the identical `step`; with the same inputs the
        // server confirms exactly what the client predicted - zero drift.
        let step = mover();
        let mut client = Predictor::new(&step, 0);
        let inputs = [1, 2, 3];
        for &i in &inputs {
            client.predict(i).expect("step runs");
        }
        assert_eq!(client.state(), 6);

        // Server authoritative state after tick 2 = step over inputs[..2] = 3.
        let server_at_2 = server_advance(&step, 0, &inputs[..2]).expect("step runs");
        let corrected = client.reconcile(2, server_at_2).expect("replay runs");
        assert!(!corrected, "identical functions must not mispredict");
        assert_eq!(client.state(), 6);
    }

    #[test]
    fn misprediction_snaps_and_replays() {
        // Simulate divergence (e.g. an unacked server-side force): the server's
        // authoritative state at tick 2 is 10, not the predicted 3.
        let step = mover();
        let mut client = Predictor::new(&step, 0);
        for &i in &[1, 2, 3] {
            client.predict(i).expect("step runs"); // predicts 1, 3, 6
        }

        let corrected = client.reconcile(2, 10).expect("replay runs");
        assert!(
            corrected,
            "divergent server state must trigger a correction"
        );
        // Snap to 10, then replay the unacked tick-3 input (+3) -> 13.
        assert_eq!(client.state(), 13);
    }

    #[test]
    fn reconcile_acks_and_trims_history() {
        let step = mover();
        let mut client = Predictor::new(&step, 0);
        for &i in &[5, 5, 5] {
            client.predict(i).expect("step runs");
        }
        // Confirm through tick 3: nothing left to replay; state unchanged.
        let corrected = client.reconcile(3, 15).expect("replay runs");
        assert!(!corrected);
        assert_eq!(client.state(), 15);
        // A subsequent reconcile at an old tick is a no-op (history trimmed).
        assert!(!client.reconcile(3, 15).expect("replay runs"));
    }

    /// THE defect this file was rewritten for, stated as a test.
    ///
    /// A step function that cannot run must be an ERROR at the call that ran it -
    /// not a client that quietly predicts standing still while `reconcile`
    /// reports everything is fine. Both halves are asserted, because the old
    /// behaviour passed a test that only looked at the first.
    #[test]
    fn a_step_that_cannot_run_is_reported_not_swallowed() {
        let broken = |_: i128, _: i128| Err("unsupported expression: cast".to_string());
        let mut client = Predictor::new(&broken, 0);
        let e = client
            .predict(10)
            .expect_err("a step that cannot run must not look like standing still");
        assert!(
            e.contains("unsupported expression: cast"),
            "the reason must survive to the caller, got: {e}"
        );
        // And nothing was recorded: the tick did not happen.
        assert_eq!(client.tick(), 0);
        assert_eq!(client.state(), 0);

        // The server side too - `server_advance` had the identical `_ => s`.
        let e = server_advance(&broken, 0, &[1, 2, 3])
            .expect_err("the server must not silently stand still either");
        assert!(e.contains("unsupported expression: cast"), "got: {e}");
    }

    /// A replay failure during reconciliation is reported as well. It used to
    /// `unwrap_or(s)`, which leaves the client on a state the server will
    /// contradict on the very next snapshot - a correction loop with no error.
    #[test]
    fn a_failed_replay_is_reported() {
        use std::cell::Cell;
        let fail_after: Cell<i32> = Cell::new(3);
        let flaky = |pos: i128, input: i128| {
            let n = fail_after.get();
            fail_after.set(n - 1);
            if n <= 0 {
                Err("step broke".to_string())
            } else {
                Ok(pos + input)
            }
        };
        let mut client = Predictor::new(&flaky, 0);
        for &i in &[1, 2, 3] {
            client.predict(i).expect("the first three steps run");
        }
        let e = client
            .reconcile(1, 100)
            .expect_err("a replay that cannot run must be reported");
        assert!(e.contains("step broke"), "got: {e}");
    }

    /// And a reconcile that cannot finish leaves the predictor exactly as it was.
    ///
    /// Returning the error is only half the property. This file already says as
    /// much about the function above: "the old behaviour passed a test that only
    /// looked at the first". `reconcile` used to ack `confirmed_tick` before
    /// running the replay that can fail, so the caller's natural response to the
    /// error - re-send the same snapshot - fell through the
    /// `confirmed_tick <= last_acked` guard and was told `Ok(false)`, no
    /// misprediction, while the client sat on a state the server had already
    /// contradicted. That is the "correction loop with no error" this module was
    /// rewritten to remove, reached by a different route.
    #[test]
    fn a_failed_reconcile_changes_nothing_and_stays_failed_on_retry() {
        use std::cell::Cell;
        let fail_after: Cell<i32> = Cell::new(3);
        let flaky = |pos: i128, input: i128| {
            let n = fail_after.get();
            fail_after.set(n - 1);
            if n <= 0 {
                Err("step broke".to_string())
            } else {
                Ok(pos + input)
            }
        };
        let mut client = Predictor::new(&flaky, 0);
        for &i in &[1, 2, 3] {
            client.predict(i).expect("the first three steps run");
        }
        let (state_before, tick_before) = (client.state(), client.tick());

        let e = client
            .reconcile(1, 100)
            .expect_err("the replay cannot run, so this must be an error");
        assert!(e.contains("step broke"), "got: {e}");

        assert_eq!(
            client.state(),
            state_before,
            "a reconcile that could not finish moved the state anyway"
        );
        assert_eq!(client.tick(), tick_before);

        // The half that was missing. The snapshot was never applied, so asking
        // again must reach the same failure - never a silent all-clear.
        let again = client.reconcile(1, 100);
        assert!(
            again.is_err(),
            "re-sending an unapplied snapshot answered {again:?} instead of the error: \
             the tick was acked by a reconcile that never completed"
        );
    }
}
