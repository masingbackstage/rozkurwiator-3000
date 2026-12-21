//! Learn in the plugin (PLAN.md §6): capture on the audio thread, search on a worker thread.
//!
//! 1. The editor asks ([`LearnRunner::request`]): the shared state goes to `REQUESTED`.
//! 2. The audio thread ([`LearnCapture::process`]) copies the input before Push into an `rtrb`
//!    ring sized in `activate` for [`CAPTURE_SECONDS`] plus slack, skipping silent blocks, and
//!    marks the capture done. No locks, no allocation.
//! 3. The editor polls ([`LearnRunner::status`]), takes the samples out of the ring and starts a
//!    worker thread that runs [`learn_push`] on its own offline [`Engine`] with the settings of
//!    that moment and the persisted target.
//! 4. The editor sets Push from the result through the host (one undoable edit).
//!
//! Clicking LEARN again cancels at any point. A re-activation (sample-rate change) while
//! capturing ends the capture with an error.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nice_plug::prelude::AtomicF32;
use rozkurwiator_dsp::Engine;
use rozkurwiator_dsp::learn::{CAPTURE_SECONDS, LearnError, learn_push};
use rozkurwiator_ui::LearnStatus;

use crate::params::RkParams;

const IDLE: u8 = 0;
const REQUESTED: u8 = 1;
const CAPTURING: u8 = 2;
const CAPTURED: u8 = 3;

/// Blocks whose samples all stay below this are not captured (−100 dBFS).
const SILENCE: f32 = 1e-5;

/// Block size of the worker's engine.
const WORKER_BLOCK: usize = 2048;

/// State shared by the audio thread, the editor and the worker.
pub struct LearnShared {
    state: AtomicU8,
    /// Fraction of the capture filled.
    progress: AtomicF32,
    sample_rate: AtomicF32,
    /// Frames in a full capture; 0 before activation.
    capture_frames: AtomicU32,
    /// Consumer end of the capture ring. Locked only by `activate` and the editor.
    consumer: Mutex<Option<rtrb::Consumer<f32>>>,
}

/// Creates both ends.
pub fn channel(params: Arc<RkParams>) -> (LearnCapture, LearnRunner) {
    let shared = Arc::new(LearnShared {
        state: AtomicU8::new(IDLE),
        progress: AtomicF32::new(0.0),
        sample_rate: AtomicF32::new(0.0),
        capture_frames: AtomicU32::new(0),
        consumer: Mutex::new(None),
    });
    (
        LearnCapture {
            shared: shared.clone(),
            producer: None,
            captured: 0,
            target: 0,
        },
        LearnRunner {
            shared,
            params,
            phase: Phase::Idle,
        },
    )
}

/// Audio-thread end: copies input into the ring while a capture runs.
pub struct LearnCapture {
    shared: Arc<LearnShared>,
    producer: Option<rtrb::Producer<f32>>,
    captured: usize,
    target: usize,
}

impl LearnCapture {
    /// Sizes the ring for `sample_rate`. Called from `activate` (allocates, locks once).
    pub fn prepare(&mut self, sample_rate: f32) {
        let target = (CAPTURE_SECONDS * sample_rate).round() as usize;
        // One second of slack: samples left over from a cancelled capture sit in front.
        let (producer, consumer) = rtrb::RingBuffer::new(2 * (target + sample_rate as usize));
        *self
            .shared
            .consumer
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(consumer);
        self.producer = Some(producer);
        self.target = target;
        self.captured = 0;
        let s = &self.shared;
        s.sample_rate.store(sample_rate, Ordering::Relaxed);
        s.capture_frames.store(target as u32, Ordering::Relaxed);
        s.progress.store(0.0, Ordering::Relaxed);
        s.state.store(IDLE, Ordering::Release);
    }

    /// Feeds one block of input (before Push). Real-time safe.
    pub fn process(&mut self, left: &[f32], right: &[f32]) {
        let s = &self.shared;
        match s.state.load(Ordering::Acquire) {
            REQUESTED => {
                if s.state
                    .compare_exchange(REQUESTED, CAPTURING, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    return;
                }
                self.captured = 0;
            }
            CAPTURING => {}
            _ => return,
        }
        let Some(producer) = &mut self.producer else {
            return;
        };
        let silent = left.iter().chain(right).all(|x| x.abs() < SILENCE);
        if !silent {
            let n = (self.target - self.captured)
                .min(left.len())
                .min(right.len())
                .min(producer.slots() / 2);
            for (&l, &r) in left[..n].iter().zip(&right[..n]) {
                // Cannot fail: `slots` was checked above.
                let _ = producer.push(l);
                let _ = producer.push(r);
            }
            self.captured += n;
            s.progress.store(
                self.captured as f32 / self.target.max(1) as f32,
                Ordering::Relaxed,
            );
        }
        if self.captured >= self.target || producer.slots() < 2 {
            let _ =
                s.state
                    .compare_exchange(CAPTURING, CAPTURED, Ordering::AcqRel, Ordering::Acquire);
        }
    }
}

/// One search running on the worker thread.
struct Job {
    steps: AtomicU32,
    cancel: AtomicBool,
    result: Mutex<Option<LearnStatus>>,
}

enum Phase {
    Idle,
    Capturing { target_lufs: f32 },
    Searching(Arc<Job>),
}

/// Editor end: starts, polls and cancels Learn.
pub struct LearnRunner {
    shared: Arc<LearnShared>,
    params: Arc<RkParams>,
    phase: Phase,
}

impl LearnRunner {
    /// Whether the plugin is activated (a capture can run).
    pub fn available(&self) -> bool {
        self.shared.capture_frames.load(Ordering::Relaxed) > 0
    }

    /// Starts Learn towards `target_lufs`, or cancels the one running.
    pub fn request(&mut self, target_lufs: f32) {
        match std::mem::replace(&mut self.phase, Phase::Idle) {
            Phase::Idle => {
                if !self.available() {
                    return;
                }
                // Drop leftovers of an earlier, cancelled capture.
                if let Some(c) = self
                    .shared
                    .consumer
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                {
                    let n = c.slots();
                    if let Ok(chunk) = c.read_chunk(n) {
                        chunk.commit_all();
                    }
                }
                self.shared.progress.store(0.0, Ordering::Relaxed);
                self.shared.state.store(REQUESTED, Ordering::Release);
                self.phase = Phase::Capturing { target_lufs };
            }
            Phase::Capturing { .. } => self.shared.state.store(IDLE, Ordering::Release),
            Phase::Searching(job) => job.cancel.store(true, Ordering::Relaxed),
        }
    }

    /// Polls the progress. `Finished` and `Failed` are returned once.
    pub fn status(&mut self) -> LearnStatus {
        match &self.phase {
            Phase::Idle => LearnStatus::Idle,
            Phase::Capturing { target_lufs } => {
                let target_lufs = *target_lufs;
                match self.shared.state.load(Ordering::Acquire) {
                    REQUESTED => LearnStatus::Listening(0.0),
                    CAPTURING => {
                        LearnStatus::Listening(self.shared.progress.load(Ordering::Relaxed))
                    }
                    CAPTURED => {
                        self.shared.state.store(IDLE, Ordering::Release);
                        self.start_search(target_lufs)
                    }
                    _ => {
                        self.phase = Phase::Idle;
                        LearnStatus::Failed("Learn was interrupted: the host restarted the plugin.")
                    }
                }
            }
            Phase::Searching(job) => {
                let result = job
                    .result
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                match result {
                    Some(status) => {
                        self.phase = Phase::Idle;
                        status
                    }
                    None => LearnStatus::Searching(job.steps.load(Ordering::Relaxed)),
                }
            }
        }
    }

    /// Takes the captured samples and starts the worker.
    fn start_search(&mut self, target_lufs: f32) -> LearnStatus {
        self.phase = Phase::Idle;
        let frames = self.shared.capture_frames.load(Ordering::Relaxed) as usize;
        let sample_rate = self.shared.sample_rate.load(Ordering::Relaxed);
        let mut interleaved = Vec::new();
        if let Some(c) = self
            .shared
            .consumer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            interleaved.reserve(c.slots());
            while let Ok(x) = c.pop() {
                interleaved.push(x);
            }
        }
        // Keep the newest capture; older samples come from a cancelled one.
        let keep = (2 * frames).min(interleaved.len() & !1);
        let fresh = &interleaved[interleaved.len() - keep..];
        let left: Vec<f32> = fresh.iter().step_by(2).copied().collect();
        let right: Vec<f32> = fresh.iter().skip(1).step_by(2).copied().collect();

        let params = self.params.engine_params();
        let job = Arc::new(Job {
            steps: AtomicU32::new(0),
            cancel: AtomicBool::new(false),
            result: Mutex::new(None),
        });
        let worker = job.clone();
        let spawned = std::thread::Builder::new()
            .name("rk3k-learn".into())
            .spawn(move || {
                let mut engine = Engine::new();
                engine.prepare(sample_rate, WORKER_BLOCK, false);
                let mut progress = |step: usize| {
                    worker.steps.store(step as u32, Ordering::Relaxed);
                    !worker.cancel.load(Ordering::Relaxed)
                };
                let status = match learn_push(
                    &mut engine,
                    &left,
                    &right,
                    &params,
                    target_lufs,
                    &mut progress,
                ) {
                    Ok(r) => LearnStatus::Finished {
                        push_db: r.push_db,
                        output_lufs: r.output_lufs as f32,
                        reached: r.reached,
                    },
                    Err(LearnError::NoSignal) => {
                        LearnStatus::Failed("Learn heard no signal. Start playback first.")
                    }
                    Err(LearnError::Cancelled) => LearnStatus::Idle,
                };
                *worker.result.lock().unwrap_or_else(PoisonError::into_inner) = Some(status);
            });
        match spawned {
            Ok(_) => {
                self.phase = Phase::Searching(job);
                LearnStatus::Searching(0)
            }
            Err(_) => LearnStatus::Failed("Learn could not start its worker thread."),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(runner: &mut LearnRunner) -> LearnStatus {
        for _ in 0..2000 {
            match runner.status() {
                LearnStatus::Searching(_) | LearnStatus::Listening(_) => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                other => return other,
            }
        }
        panic!("Learn did not finish");
    }

    #[test]
    fn capture_then_search_sets_a_push() {
        let sr = 8000.0;
        let (mut capture, mut runner) = channel(Arc::new(RkParams::default()));
        assert!(!runner.available());
        capture.prepare(sr);
        assert!(runner.available());

        // Silence before the request and silent blocks during it are not captured.
        let silence = [0.0f32; 256];
        capture.process(&silence, &silence);
        runner.request(-14.0);
        assert_eq!(runner.status(), LearnStatus::Listening(0.0));
        capture.process(&silence, &silence);
        let mut phase = 0.0f32;
        let mut block = [0.0f32; 256];
        let mut listened = false;
        for _ in 0..400 {
            for x in &mut block {
                phase += 0.1;
                *x = 0.1 * phase.sin();
            }
            capture.process(&block, &block);
            if let LearnStatus::Listening(f) = runner.status() {
                listened |= f > 0.0;
            }
        }
        assert!(listened);
        match wait(&mut runner) {
            LearnStatus::Finished {
                push_db,
                output_lufs,
                reached,
            } => {
                assert!(reached, "push {push_db}, out {output_lufs}");
                assert!((output_lufs + 14.0).abs() <= 0.1);
                assert!(push_db > 0.0);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(runner.status(), LearnStatus::Idle);
    }

    #[test]
    fn second_click_cancels_and_reactivation_fails() {
        let (mut capture, mut runner) = channel(Arc::new(RkParams::default()));
        capture.prepare(8000.0);
        runner.request(-14.0);
        runner.request(-14.0);
        assert_eq!(runner.status(), LearnStatus::Idle);
        let block = [0.1f32; 64];
        capture.process(&block, &block);
        assert_eq!(capture.captured, 0, "no capture after cancel");

        runner.request(-14.0);
        capture.process(&block, &block);
        capture.prepare(8000.0);
        assert!(matches!(runner.status(), LearnStatus::Failed(_)));
    }
}
