//! Headless NSH E2E test verifying the example application under `examples/audio-studio/`.

#![cfg(all(
    feature = "nsh",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

use nsh_testing::{TestRun, TestStatus, compiler, run_file};

fn example_src_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join(name)
}

fn copy_example_sources(example_name: &str, dest_dir: &Path) {
    let src_dir = example_src_dir(example_name);
    std::fs::create_dir_all(dest_dir).expect("create staged example dir");
    for entry in std::fs::read_dir(&src_dir)
        .unwrap_or_else(|err| panic!("read example dir '{}': {err}", src_dir.display()))
    {
        let entry = entry.expect("read dir entry");
        let path = entry.path();
        if path.is_file() {
            let dst = dest_dir.join(entry.file_name());
            std::fs::copy(&path, &dst)
                .unwrap_or_else(|err| panic!("copy '{}' -> '{}': {err}", path.display(), dst.display()));
        }
    }
}

fn build_tone_440_wav() -> Vec<u8> {
    let sample_rate = 8_000_u32;
    let total_frames = 1_200_usize;
    let samples: Vec<f32> = (0..total_frames)
        .map(|idx| {
            let t = idx as f32 / sample_rate as f32;
            (TAU * 440.0 * t).sin() * 0.5
        })
        .collect();
    nsh_audio::encode_wav_pcm16(&samples, sample_rate, 1).expect("encode 440Hz PCM16 WAV")
}

fn run_staged_example(staged_dir: &Path, work_dir: PathBuf) {
    let ui_sets = vec![nsh_audio::registry()];
    let run = TestRun {
        ui_sets: ui_sets.clone(),
        compile: compiler(ui_sets),
        work_dir,
        filters: Vec::new(),
        only_tests: None,
        bail: None,
        retry: 0,
        trace: None,
        host: None,
        target: None,
        page_host: None,
    };
    let results = run_file(&run, &staged_dir.join("App.test.tsx"), &mut |_| {})
        .unwrap_or_else(|err| panic!("run example test in '{}': {err:?}", staged_dir.display()));
    assert!(!results.is_empty(), "expected at least one test in '{}'", staged_dir.display());
    let failures: Vec<_> = results
        .iter()
        .filter(|r| r.status != TestStatus::Passed || r.failure.is_some())
        .collect();
    assert!(
        failures.is_empty(),
        "example '{}' test(s) failed:\n{failures:#?}",
        staged_dir.display()
    );
}

#[test]
fn example_audio_studio_runs_headless_end_to_end() {
    let tmp = tempfile::tempdir().expect("create tempdir");
    let app_dir = tmp.path().join("audio-studio");
    let work_dir = tmp.path().join("work");
    copy_example_sources("audio-studio", &app_dir);

    let samples_dir = app_dir.join("samples");
    std::fs::create_dir_all(&samples_dir).expect("create samples dir");
    std::fs::write(samples_dir.join("tone.wav"), build_tone_440_wav()).expect("write tone.wav");

    run_staged_example(&app_dir, work_dir);
}
