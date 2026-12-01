// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A recording's language is decided once and held for the whole recording.
//!
//! Every piece of a recording is read on its own prompt, and a short or quiet piece can name a
//! different language than the rest — and then comes back wholly in that language, inside
//! otherwise Russian audio. The product decides the recording's language from the pieces'
//! own verdicts and reads the pieces that disagree again with it declared
//! ([`mahbot_inference::transcribe`]); this is the bar it is held to: a Russian recording
//! carries no text in another script.
//!
//! The three recordings are pinned by byte size and SHA-256 and read in one process, which is
//! what the product does with a recording. Without the installed material the check says what
//! is absent and why it skipped; with it, a region the product returned with text in another
//! script fails here, in the ordinary test round, with no one remembering to run it.
//!
//! Nothing is compared against an expected text: the bar is the script of what came back, so
//! it holds for any recording in any language the model supports and cannot be tuned per
//! recording. The one comparison the check adds is the same recording on the rule's own arm
//! (`MAHBOT_LANGUAGE=0`), so a reading the rule lost is caught against the product itself
//! rather than against a count this machine produced.
mod support;

use std::collections::BTreeMap;
use std::path::Path;

use mahbot_inference::ced::CED_MODEL;
use mahbot_inference::loader::Role;
use mahbot_inference::paths;
use mahbot_inference::transcribe::Transcriber;

/// The recordings, in the order they are read: name, byte size and SHA-256. Each is mono
/// 16 kHz PCM s16le — `ru-a1` and `ru-a2` read literary prose in two voices, `ru-a3` is
/// spontaneous conversation.
const RECORDINGS: [(&str, u64, &str); 3] = [
    (
        "ru-a1.wav",
        6_400_296,
        "57675594c05d17e10ef9cf76b378f2faa6b4cfd269bab7ef14231a133c6ea15b",
    ),
    (
        "ru-a2.wav",
        6_400_268,
        "7a13cc450b8ee1daf5f5b3e8dae68b65ed5481013d0d66786982f2dbe72c6c8d",
    ),
    (
        "ru-a3.wav",
        4_637_780,
        "245a18f2320d086d85287e1eb2031c47867b394a9cdf3bdaa3bc065d3b7e5c6c",
    ),
];

/// The scripts the bar distinguishes. The bar is "the largest share of a region's letters is
/// Cyrillic and no two scripts tie", so two buckets beside Cyrillic are enough to see a tie
/// Cyrillic is not part of, and every letter of any other script lands in the third.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Script {
    Cyrillic,
    Latin,
    Other,
}

/// The script one letter is written in.
fn script(c: char) -> Script {
    match c as u32 {
        0x0400..=0x052F | 0x1C80..=0x1C8F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => Script::Cyrillic,
        0x0041..=0x005A
        | 0x0061..=0x007A
        | 0x00C0..=0x024F
        | 0x1E00..=0x1EFF
        | 0x2C60..=0x2C7F
        | 0xA720..=0xA7FF => Script::Latin,
        _ => Script::Other,
    }
}

/// The bar, for one region's text: the largest share of its letters is Cyrillic, and no two
/// scripts tie. Text with no letters is not judged — digits and punctuation are written in no
/// script, and a region of them says nothing about the language.
fn cyrillic_dominates(text: &str) -> Result<(), String> {
    let mut letters: BTreeMap<Script, usize> = BTreeMap::new();
    for c in text.chars().filter(|c| c.is_alphabetic()) {
        *letters.entry(script(c)).or_default() += 1;
    }
    let Some((&most, &count)) = letters.iter().max_by_key(|(_, count)| **count) else {
        return Ok(());
    };
    let counts = || {
        letters
            .iter()
            .map(|(script, count)| format!("{script:?} {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if letters.values().filter(|held| **held == count).count() > 1 {
        return Err(format!("the scripts tie: {}", counts()));
    }
    if most != Script::Cyrillic {
        return Err(format!("the most letters are not Cyrillic: {}", counts()));
    }
    Ok(())
}

/// The bar itself, where no model is needed — so it is pinned on a host with no recordings
/// too: Cyrillic dominates a Russian reading, another script does not, a tie is not a
/// dominant script, and a region with no letters is not judged.
#[test]
fn the_bar_is_the_script_of_the_text() {
    let _alone = alone();
    for russian in [
        "Уехали, брат, встречай.",
        "и никуда эвакуироваться.",
        "Привет, мир! 1941 — 1945.",
    ] {
        assert_eq!(cyrillic_dominates(russian), Ok(()), "{russian:?}");
    }
    for other in [
        "We left, brother.",
        "And nowhere to evacuate.",
        // The largest share is Cyrillic's neighbour, not Cyrillic.
        "Привет Windows",
        // A tie, between Cyrillic and a script it is not tied to by name.
        "абαβ",
    ] {
        assert!(
            cyrillic_dominates(other).is_err(),
            "{other:?} must not pass the bar"
        );
    }
    for no_letters in ["", "   ", "1941 — 1945…", "♪ ♪"] {
        assert_eq!(
            cyrillic_dominates(no_letters),
            Ok(()),
            "{no_letters:?} is written in no script"
        );
    }
}

/// A recording read whole must come back in its own script.
#[test]
fn a_russian_recording_comes_back_in_cyrillic() {
    let _alone = alone();
    // A tree without the recognition pair or the tagger is not a machine this check can run
    // on: the shared reader names what is absent and the check skips. The recordings are named
    // the same way, one path per file that is not there.
    if support::pair_paths(Role::Recognition, &[CED_MODEL]).is_none() {
        return;
    }
    let dir = paths::asr_samples();
    let absent: Vec<String> = RECORDINGS
        .iter()
        .map(|(name, ..)| dir.join(name))
        .filter(|path| !path.is_file())
        .map(|path| path.display().to_string())
        .collect();
    if !absent.is_empty() {
        eprintln!(
            "skip: {} — a recording's language was not checked",
            absent.join(", ")
        );
        return;
    }
    let mut transcriber = Transcriber::open_product(support::ceiling_mib())
        .unwrap_or_else(|error| panic!("the product's open: {error:#}"));
    let mut failures: Vec<String> = Vec::new();
    for (name, bytes, sha256) in RECORDINGS {
        let path = dir.join(name);
        verify(&path, bytes, sha256);
        // The same recording both ways, in one process: with its language held over the pieces,
        // and on the arm that reads every piece on its own verdict. The product against itself,
        // never against a count this machine produced.
        let held = support::with_switch("MAHBOT_LANGUAGE", "1", || {
            transcriber.transcribe_file(&path)
        })
        .unwrap_or_else(|error| panic!("{name}: {error:#}"));
        let loose = support::with_switch("MAHBOT_LANGUAGE", "0", || {
            transcriber.transcribe_file(&path)
        })
        .unwrap_or_else(|error| panic!("{name}, without the rule: {error:#}"));
        let read = held.regions.iter().filter(|region| region.read).count();
        let loose_read = loose.regions.iter().filter(|region| region.read).count();
        // What the arm without the rule answered in another script: the material the rule is
        // there for, reported on every run so a bar that has stopped seeing it is visible.
        let strayed = loose
            .regions
            .iter()
            .filter(|region| region.read)
            .filter(|region| {
                cyrillic_dominates(region.text.as_deref().unwrap_or_default()).is_err()
            })
            .count();
        println!(
            "{name}: {:.1} s, {} regions, {read} read, {loose_read} without the rule, \
             {strayed} in another script without it",
            held.duration_s(),
            held.regions.len()
        );
        // The rule is only ever checked against material the product actually read: an arm that
        // came back with nothing would pass everything below by saying nothing.
        assert!(
            loose_read > 0,
            "{name}: the product without the rule read nothing"
        );
        // Never lose a reading: no span the arm without the rule read may come back unread with
        // it — a disagreeing region turned unread would pass the bar by saying nothing. Spans,
        // not region indexes: a re-read that gains a reading can split or join neighbouring
        // regions, and that is the rule working, not a loss.
        let covered = |start: usize, end: usize| {
            held.regions
                .iter()
                .any(|region| region.read && region.start <= start && end <= region.end)
        };
        let lost: Vec<String> = loose
            .regions
            .iter()
            .filter(|region| region.read)
            .filter(|region| !covered(region.start, region.end))
            .map(|region| {
                format!(
                    "{:.3}–{:.3} s",
                    held.seconds(region.start),
                    held.seconds(region.end)
                )
            })
            .collect();
        assert!(
            lost.is_empty(),
            "{name}: {} span(s) the arm without the rule read came back unread: {}",
            lost.len(),
            lost.join(", ")
        );
        for region in held.regions.iter().filter(|region| region.read) {
            let text = region.text.as_deref().unwrap_or_default();
            if let Err(why) = cyrillic_dominates(text) {
                failures.push(format!(
                    "{name} {:.3}–{:.3} s: {why} — {text:?}",
                    held.seconds(region.start),
                    held.seconds(region.end)
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "a recording came back with text in another script:\n{}",
        failures.join("\n")
    );
}

/// The switch the check flips is process-global, and `std::env::set_var` is unsafe while
/// another thread may read the environment: this binary's two subjects take this lock, so only
/// one of them is ever inside a test while the key is set.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A recording is pinned by its size and its bytes before it is read: a file that is not the
/// pinned one is a broken installation, not material that is absent, and it fails naming both
/// figures rather than reading whatever is there.
fn verify(path: &Path, bytes: u64, sha256: &str) {
    use sha2::{Digest as _, Sha256};
    let data = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(
        data.len() as u64,
        bytes,
        "{} is {} bytes, not the pinned {bytes}",
        path.display(),
        data.len()
    );
    let actual = format!("{:x}", Sha256::digest(&data));
    assert_eq!(
        actual,
        sha256,
        "{} hashes {actual}, the pin says {sha256}",
        path.display()
    );
}
