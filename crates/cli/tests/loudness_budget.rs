//! Loudness budget of the Default preset (#14, #16 follow-up): Learn must reach −4 LUFS on
//! dense material without running out of Push, and the limiter's auto release must not cost
//! loudness that Learn then buys back with clipping.
//!
//! ```text
//! cargo test --release -p rozkurwiator-cli --test loudness_budget -- --ignored --nocapture
//! ```

use rozkurwiator_cli::analyze::Analysis;
use rozkurwiator_cli::corpus;
use rozkurwiator_cli::render;
use rozkurwiator_dsp::EngineParams;
use rozkurwiator_dsp::presets;

/// Largest clipper gain reduction (dB, real-time render, Default + Learn, BALANCE 93% before #29) with
/// the #16 saturation and M7's auto release, i.e. before the density-driven release of #14.
/// The clipper's share that #16 added (its tape Drive no longer soft-limits peaks by several
/// dB) is in here, so the test isolates what the limiter's release costs. For reference,
/// before #16 as well: kick + bass 4.81, pink noise 4.34, drum loop 7.18, vocal 4.37.
const CLIP_GR_BEFORE_14: [(&str, f32); 4] = [
    ("kick_bass", 11.60),
    ("pink", 7.92),
    ("dnb", 15.96),
    ("vocal", 7.82),
];

/// How much more clipping than [`CLIP_GR_BEFORE_14`] the auto release may cause, dB.
const CLIP_GR_ALLOWANCE_DB: f32 = 1.5;

/// Default preset + Learn on the dense corpus signals: −4 ± 0.1 LUFS with Push below its
/// 24 dB maximum, and the clipper's peak reduction within [`CLIP_GR_ALLOWANCE_DB`] of the
/// pre-#14 numbers. Measured: kick + bass 13.50 dB Push / −4.09 LUFS / 11.59 dB clip GR, pink
/// noise 13.63 / −3.91 / 7.92, drum loop 20.34 / −4.09 / 15.89, vocal 11.40 / −4.02 / 7.80
/// (pre-#14: 13.52 / 13.63 / 20.41 / 11.42 dB Push). (The first density-driven release, slow
/// end 8τ and full weight at 1 dB, failed this before BALANCE: the drum loop needed the full
/// 24 dB of Push and still reached only −4.29 LUFS.)
#[test]
#[ignore = "heavy: run in release"]
fn default_learn_keeps_the_loudness_budget() {
    let sr = 48_000u32;
    let target = -4.0f32;
    let base = presets::find("Default").expect("Default preset").params();
    let mut failures = Vec::new();
    let mut found = 0;
    println!(
        "{:<24} {:>8} {:>9} {:>8} {:>13}",
        "file", "push dB", "out LUFS", "clip GR", "pre-#14 clip"
    );
    for sig in corpus::corpus(sr, 10.0) {
        let Some(&(_, clip_ref)) = CLIP_GR_BEFORE_14
            .iter()
            .find(|(key, _)| sig.file_name.contains(key))
        else {
            continue;
        };
        found += 1;
        let learned = render::learn(&sig.left, &sig.right, sr as f32, &base, target, 1024, false)
            .expect("Learn");
        let p = EngineParams {
            push_db: learned.push_db,
            ..base
        };
        let out = render::render(&sig.left, &sig.right, sr as f32, &p, 1024, false);
        let lufs = Analysis::measure(sr, &[&out.left, &out.right])
            .unwrap()
            .integrated;
        println!(
            "{:<24} {:>8.2} {:>9.2} {:>8.2} {:>13.2}",
            sig.file_name, learned.push_db, lufs, out.clip_gr_max_db, clip_ref
        );
        if (lufs - f64::from(target)).abs() > 0.1 {
            failures.push(format!("{}: {lufs:.2} LUFS", sig.file_name));
        }
        if learned.push_db >= 24.0 {
            failures.push(format!("{}: Push at its maximum", sig.file_name));
        }
        if out.clip_gr_max_db > clip_ref + CLIP_GR_ALLOWANCE_DB {
            failures.push(format!(
                "{}: clipper {:.2} dB, pre-#14 {clip_ref:.2} dB",
                sig.file_name, out.clip_gr_max_db
            ));
        }
    }
    assert_eq!(
        found,
        CLIP_GR_BEFORE_14.len(),
        "corpus signals missing: the budget must cover all of them"
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
