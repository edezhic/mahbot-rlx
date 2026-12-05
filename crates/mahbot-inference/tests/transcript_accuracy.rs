// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The one measurement of transcription accuracy: word-level edit distance between a
//! recording's reading and a reference span of its text, per source and per piece aim.
//!
//! Every other pin in this crate holds the model's output to itself, or to a reading the tree
//! pins as the recogniser said it (`product_checks::LONG_READINGS`). This one compares a
//! reading with what was said, at word level, across a set of sources. Its number is what
//! chooses [`transcribe::CUT_SECONDS`], the cut's window shape and the rule that places a cut;
//! it is a measurement, not a gate.
//!
//! # The count
//!
//! Word-level edit distance — substitutions plus deletions plus insertions — between the
//! reference span and the transcript, after normalising case, punctuation and `ё`/`е`.
//! Digits and abbreviations are not expanded: the reading speaks numbers as words while a
//! published text writes them as digits, so the absolute counts carry that much; the
//! comparison across aims does not. Hyphens split a word, in the reference and the reading
//! alike.
//!
//! # The material
//!
//! Audio and reference texts live beside this crate's models, never in the repository, and
//! are pinned by byte size and SHA-256 in `<models>/asr-samples/accuracy/manifest.json`.
//! The manifest is pinned here by its own size and hash, and it pins the recognition model
//! as well: a wrong-word count taken on an unpinned model is not reproducible. Each source
//! states its terms in the manifest. The sources:
//!
//! * `control` — the LibriVox reading of Turgenev's «Дворянское гнездо», chapter I, against
//!   the published chapter (public domain). The recording opens with the LibriVox
//!   disclaimer, so the manifest cuts it off by time and names the chapter span the rest
//!   reads, with its first and last words.
//! * `common-voice` — Mozilla Common Voice Russian validated clips (CC0), recorded by many
//!   speakers on their own devices. The "voice message" reality: short, noisy, varied.
//! * `farfield` — SberDevices Golos, farfield domain (CC BY 4.0): spontaneous speech
//!   recorded 3–5 m from a smart speaker in a real room, human-annotated.
//! * `podcast` — the monologue in `asr-samples/ru-a3.wav`, one voice reading a modern
//!   Russian essay aloud. It has no published text, and a reference made from the
//!   product's own readings would measure the product against itself, so it is pinned and
//!   printed as not measured.
//! * `tedx` — multilingual TEDx Russian talks with human sentence-level transcripts. Its
//!   licence forbids redistribution and derivatives, so audio and text would be pinned by
//!   hash and measured, never shipped; the corpus is not installed on this machine, so the
//!   manifest lists it as unavailable.
//!
//! A source that cannot be measured prints why and is left out; the others still run. The
//! count is reported per source and never pooled: a change that helps clean prose and hurts a
//! noisy conversation is the answer, and it is visible only this way. The realistic half of the
//! set is carried by the many-speaker clips and the far-field set, and the long-form half by
//! the control alone.
//!
//! # The sweep
//!
//! Every arm runs with the filler guard already scaled to its own aim
//! ([`transcribe::FILLER_WORDS`] over a piece as long as that arm's aim), so a refused short
//! reading cannot penalise a short arm.
//! `MAHBOT_ACCURACY_AIMS` (`7,6,5,4,3,2,1`) and `MAHBOT_ACCURACY_SHAPES` (`back,both`) select
//! the arms and `MAHBOT_ACCURACY_SOURCES` the sources; the shipped cut is always the first
//! arm, and [`arms`] says which aims it leaves out and why. Run with
//! `just mahbot-transcript-accuracy`.
//!
//! # The cut
//!
//! Every arm also reports the cut-quality count beside its words: how many pieces its division
//! makes and how many of those cuts land on speech, under the definition
//! [`transcribe::cut_quality`] states. The `previous` arm — the rule the tree
//! shipped before a cut looked for a pause, the quietest hop in the half second
//! ([`Cut::quietest_at`]) — runs beside the shipped one, so both are counted on one tree and
//! the same audio. The seam column below counts a different defect: a word duplicated across a
//! boundary, which the material barely shows, not a word torn in half by one.
//!
//! # The seam
//!
//! A region can open with the word the region before it ended on, which a de-duplication at
//! the seam would remove. The `seams` column counts them, and at the shipped aim it is zero on
//! every source. A helper that would remove those, and could also delete a repetition the
//! speaker made, does not earn its place; the one the crate carried was removed. What the cut
//! does about seams is place them where the speech pauses — `transcribe::nearest_pause`'s
//! business, reached either side of a share by [`transcribe::CUT_TWO_SIDED`] and priced in
//! [`transcribe::CUT_SECONDS`].

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use mahbot_inference::graphs;
use mahbot_inference::host;
use mahbot_inference::paths;
use mahbot_inference::transcribe::{self, Cut, Transcriber};

mod support;

/// The manifest, pinned by size and SHA-256. Every audio file and reference text it names
/// is pinned the same way inside it.
const MANIFEST_BYTES: u64 = 55_848;
const MANIFEST_SHA256: &str = "eab6dc290fd7d51f48468fa58adbbf2bc684ff3279b08db8c5bc7a285a8e72c1";

/// The aims the sweep reads, in seconds, and the window shapes it reads them with: one
/// second at a time down from the aim the tree shipped, so no length is skipped.
const AIMS: [usize; 7] = [7, 6, 5, 4, 3, 2, 1];
const SHAPES: [(&str, bool); 2] = [("back", false), ("both", true)];

fn manifest_path() -> PathBuf {
    paths::asr_samples().join("accuracy").join("manifest.json")
}

/// One pinned file: what it is, where it is, and what it must be.
struct Pinned {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

impl Pinned {
    /// The file, or `None` when it is absent — a source that is not installed is not a
    /// failure. A file that is there and does not match its pin is: the material moved.
    fn verify(&self) -> Option<()> {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return None;
        };
        assert_eq!(
            meta.len(),
            self.bytes,
            "{} is {} bytes, the pin says {}",
            self.path.display(),
            meta.len(),
            self.bytes
        );
        let digest = sha256(&self.path);
        assert_eq!(
            digest,
            self.sha256,
            "{} hashes to {digest}, the pin says {}",
            self.path.display(),
            self.sha256
        );
        Some(())
    }
}

/// One recording of a source and the reference span of its text.
struct Entry {
    audio: Pinned,
    /// Seconds of the recording before the reference span begins — the LibriVox
    /// disclaimer, cut off by time rather than matched word by word.
    skip_seconds: f64,
    /// The reference words: the whole text, or the span `[start, end)` of it.
    reference: Vec<String>,
}

/// One kind of material: what it is, under what terms, and its recordings.
struct Source {
    name: String,
    terms: String,
    entries: Vec<Entry>,
}

/// A word of normalised text: lowercased, `ё` folded to `е`, punctuation and hyphens split
/// away. Digits stay — the reading speaks them as words and the reference writes them as
/// digits, which the manifest's terms own.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

/// Word-level edit distance: substitutions, deletions and insertions, one each.
fn wrong_words(reference: &[String], heard: &[String]) -> usize {
    let mut previous: Vec<usize> = (0..=heard.len()).collect();
    for (i, want) in reference.iter().enumerate() {
        let mut current = vec![i + 1; heard.len() + 1];
        for (j, got) in heard.iter().enumerate() {
            current[j + 1] = (previous[j + 1] + 1)
                .min(current[j] + 1)
                .min(previous[j] + usize::from(want != got));
        }
        previous = current;
    }
    previous[heard.len()]
}

fn sha256(path: &Path) -> String {
    let mut file = std::fs::File::open(path).expect("the pinned file opens");
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).expect("the pinned file reads");
    format!("{:x}", hasher.finalize())
}

/// The manifest's JSON, read from the models root and held to its own pin.
fn manifest() -> Option<serde_json::Value> {
    let path = manifest_path();
    if !path.is_file() {
        eprintln!(
            "skip: {} is not installed, so the accuracy material was not measured",
            path.display()
        );
        return None;
    }
    let bytes = std::fs::metadata(&path)
        .expect("the manifest's metadata")
        .len();
    assert_eq!(bytes, MANIFEST_BYTES, "{} moved", path.display());
    assert_eq!(sha256(&path), MANIFEST_SHA256, "{} moved", path.display());
    let text = std::fs::read_to_string(&path).expect("the manifest reads");
    Some(serde_json::from_str(&text).expect("the manifest parses"))
}

fn pinned(root: &Path, value: &serde_json::Value) -> Pinned {
    Pinned {
        path: root.join(value["file"].as_str().expect("a file")),
        bytes: value["bytes"].as_u64().expect("a byte count"),
        sha256: value["sha256"].as_str().expect("a hash").to_string(),
    }
}

/// The recognition model the counts are taken on, or `None` with the reason printed: a count
/// taken on an unpinned model is not reproducible, and a machine without the file skips rather
/// than failing.
fn model_installed(root: &Path, value: &serde_json::Value) -> Option<()> {
    let model = pinned(root, &value["model"]);
    if model.verify().is_some() {
        return Some(());
    }
    eprintln!(
        "skip: the recognition model {} is not installed",
        model.path.display()
    );
    None
}

/// The sources whose material is installed, in manifest order. A source with any recording or
/// reference text absent is printed and left out — one missing clip leaves the whole source
/// unmeasured rather than silently shrinking it. The sources the set names but cannot measure
/// at all are printed with their reasons first, so an unmeasured source is never mistaken for
/// one that was measured.
fn sources(root: &Path, value: &serde_json::Value) -> Vec<Source> {
    for missing in value["unavailable"].as_array().into_iter().flatten() {
        eprintln!(
            "skip source `{}`: {}",
            missing["name"].as_str().expect("a name"),
            missing["reason"].as_str().expect("a reason")
        );
    }
    let mut out = Vec::new();
    for source in value["sources"].as_array().expect("sources") {
        let name = source["name"].as_str().expect("a name").to_string();
        let mut entries = Vec::new();
        let mut absent: Option<String> = None;
        for entry in source["entries"].as_array().expect("entries") {
            let audio = pinned(root, &entry["audio"]);
            if audio.verify().is_none() {
                absent = Some(format!("{} is not installed", audio.path.display()));
                break;
            }
            let text = match entry.get("text") {
                Some(text) if text.is_object() => {
                    let pinned = pinned(root, text);
                    if pinned.verify().is_none() {
                        absent = Some(format!("{} is not installed", pinned.path.display()));
                        break;
                    }
                    std::fs::read_to_string(&pinned.path).expect("the reference text reads")
                }
                // A source whose reference text is not installed — or does not exist — is
                // skipped with its own reason, not measured empty.
                Some(_) => {
                    absent = Some(match entry.get("note").and_then(|note| note.as_str()) {
                        Some(note) => format!("`{name}` is not measured — {note}"),
                        None => format!("the reference text for `{name}` is not installed"),
                    });
                    break;
                }
                None => entry["text_inline"]
                    .as_str()
                    .expect("a reference text")
                    .to_string(),
            };
            let mut reference = words(&text);
            if let Some(span) = entry.get("span") {
                let start = span[0].as_u64().expect("a start word") as usize;
                let end = span[1].as_u64().expect("an end word") as usize;
                reference = reference[start..end].to_vec();
                // The span's own first and last words, so the indices are named and a
                // re-cut of the text cannot move them silently.
                if let Some(named) = entry.get("span_words") {
                    assert_eq!(
                        named["first"].as_str(),
                        reference.first().map(String::as_str),
                        "the span's first word is not the one the manifest names"
                    );
                    assert_eq!(
                        named["last"].as_str(),
                        reference.last().map(String::as_str),
                        "the span's last word is not the one the manifest names"
                    );
                }
            }
            entries.push(Entry {
                audio,
                skip_seconds: entry["skip_seconds"].as_f64().unwrap_or(0.0),
                reference,
            });
        }
        if let Some(missing) = absent {
            eprintln!("skip source `{name}`: {missing}");
            continue;
        }
        out.push(Source {
            name,
            terms: source["terms"].as_str().unwrap_or("").to_string(),
            entries,
        });
    }
    out
}

/// One entry read at one arm: its reading, the regions it returned, how many were read,
/// the wrong-word count against its reference span, the seams where a region opens with the
/// word the one before it ended on — what a seam de-duplication would have to remove — the
/// seconds each piece it read actually held, and the plan's own cut-quality count.
struct Count {
    wrong: usize,
    words: usize,
    regions: usize,
    read: usize,
    heard: usize,
    seams: usize,
    pieces: Vec<f64>,
    cuts: usize,
    on_speech: usize,
    plan_longest: usize,
}

fn read_entry(transcriber: &mut Transcriber, entry: &Entry, cut: Cut) -> Count {
    let offset = (entry.skip_seconds * f64::from(transcribe::RATE)).round() as usize;
    let audio = host::wav_mono_16k(&entry.audio.path.display().to_string(), offset, usize::MAX)
        .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()));
    let quality = transcribe::cut_quality(&audio, cut);
    let out = transcriber
        .transcribe_with_cut(&audio, transcribe::RATE, cut)
        .unwrap_or_else(|error| panic!("{}: {error:#}", entry.audio.path.display()));
    let readings: Vec<&str> = out
        .regions
        .iter()
        .filter_map(|region| region.text.as_deref())
        .collect();
    let heard = words(&readings.join(" "));
    let mut seams = 0;
    let mut pieces = Vec::new();
    let mut previous: Option<String> = None;
    for region in out.regions.iter().filter(|region| region.read) {
        pieces.push(out.seconds(region.end - region.start));
        let region_words = words(region.text.as_deref().unwrap_or_default());
        if previous.is_some() && previous.as_ref() == region_words.first() {
            seams += 1;
        }
        previous = region_words.last().cloned();
    }
    Count {
        wrong: wrong_words(&entry.reference, &heard),
        words: entry.reference.len(),
        regions: out.regions.len(),
        read: out.regions.iter().filter(|region| region.read).count(),
        heard: heard.len(),
        seams,
        pieces,
        cuts: quality.cuts,
        on_speech: quality.on_speech,
        plan_longest: quality.longest_samples,
    }
}

/// The arms the run measures: the shipped cut first, the rule it replaced beside it, then the
/// requested sweep.
///
/// The `previous` arm is [`Cut::quietest_at`] at the shipped aim and shape — the quietest hop in
/// the half second, whether it is a pause or a dip inside a word — so the cut-quality count and
/// the wrong words are compared on one tree and the same audio rather than against a figure from
/// an older take.
///
/// An aim longer than the ladder's top rung is named and left out rather than run: the cut
/// caps every piece at the ladder, so the arm would measure a shorter aim than it names, and
/// a length the ladder cannot serve is evidence about the trend, not a candidate.
/// `MAHBOT_ACCURACY_AIMS` (`7,6,5,4,3,2,1`) and `MAHBOT_ACCURACY_SHAPES` (`back,both`) select
/// the sweep; an arm that is the shipped cut is not measured twice.
fn arms() -> Vec<(String, Cut)> {
    let mut cuts = vec![
        ("shipped".to_string(), Cut::SHIPPED),
        (
            "previous".to_string(),
            Cut::quietest_at(transcribe::CUT_SECONDS, transcribe::CUT_TWO_SIDED),
        ),
    ];
    let aims: Vec<usize> = match std::env::var("MAHBOT_ACCURACY_AIMS") {
        Ok(value) => value
            .split(',')
            .map(|aim| {
                let aim = aim.trim();
                aim.parse()
                    .unwrap_or_else(|_| panic!("`{aim}` is not an aim in whole seconds"))
            })
            .collect(),
        Err(_) => AIMS.to_vec(),
    };
    let shapes: Vec<(&str, bool)> = match std::env::var("MAHBOT_ACCURACY_SHAPES") {
        Ok(value) => value
            .split(',')
            .map(|shape| match shape.trim() {
                "back" => SHAPES[0],
                "both" => SHAPES[1],
                other => panic!("`{other}` is not `back` or `both`"),
            })
            .collect(),
        Err(_) => SHAPES.to_vec(),
    };
    let top = transcribe::FRAME_RUNGS[transcribe::FRAME_RUNGS.len() - 1];
    let top_seconds = top * graphs::MEL_HOP / transcribe::RATE as usize;
    for aim in aims {
        for (name, two_sided) in &shapes {
            let cut = Cut::at(aim, *two_sided);
            if aim > top_seconds {
                eprintln!(
                    "arm {aim}s/{name} is not measured: its aim is past the ladder's top rung \
                     ({top} frames), so the cut would cap its pieces below the aim"
                );
            } else if cut != Cut::SHIPPED {
                cuts.push((format!("{aim}s/{name}"), cut));
            }
        }
    }
    cuts
}

/// **The wrong-word count per source and per aim.** The number that decides the piece
/// length. Each source is reported on its own; the arms run in one process over one model.
#[test]
#[ignore = "measures the installed accuracy material; run by hand"]
fn the_wrong_word_count_per_source_and_aim() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let installed = sources(&root, &value);
    let installed: Vec<Source> = match std::env::var("MAHBOT_ACCURACY_SOURCES") {
        Ok(only) => installed
            .into_iter()
            .filter(|source| only.split(',').any(|name| name.trim() == source.name))
            .collect(),
        Err(_) => installed,
    };
    if installed.is_empty() {
        eprintln!("skip: no accuracy source is installed");
        return;
    }
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let cuts = arms();
    for source in &installed {
        println!("source {} — {}", source.name, source.terms);
        for (name, cut) in &cuts {
            let mut total = Count {
                wrong: 0,
                words: 0,
                regions: 0,
                read: 0,
                heard: 0,
                seams: 0,
                pieces: Vec::new(),
                cuts: 0,
                on_speech: 0,
                plan_longest: 0,
            };
            for entry in &source.entries {
                let count = read_entry(&mut transcriber, entry, *cut);
                total.wrong += count.wrong;
                total.words += count.words;
                total.regions += count.regions;
                total.read += count.read;
                total.heard += count.heard;
                total.seams += count.seams;
                total.pieces.extend_from_slice(&count.pieces);
                total.cuts += count.cuts;
                total.on_speech += count.on_speech;
                total.plan_longest = total.plan_longest.max(count.plan_longest);
            }
            // The piece length the arm actually produced, beside the aim it is labelled with: a
            // piece's even share is at most the aim and a cut may move it by the search reach, so
            // a piece can run past the aim and the two must be read together or the label hides
            // what was measured. The median is over the pieces the call read: a refused piece
            // leaves no boundary in the output — it merges with the background beside it when the
            // two labels agree — so its length cannot be recovered from the regions.
            total.pieces.sort_by(f64::total_cmp);
            let median = match total.pieces.len() {
                0 => 0.0,
                n if n % 2 == 1 => total.pieces[n / 2],
                n => (total.pieces[n / 2 - 1] + total.pieces[n / 2]) / 2.0,
            };
            println!(
                "  arm {name:<9} wrong={:<5} words={:<6} heard={:<6} regions={:<4} read={:<4} \
                 seams={:<3} pieces={:<4} median={median:.1}s longest={:.1}s",
                total.wrong,
                total.words,
                total.heard,
                total.regions,
                total.read,
                total.seams,
                total.pieces.len(),
                total.pieces.last().copied().unwrap_or(0.0),
            );
            // The cut-quality count beside the words. The rule does not change how many cuts a
            // division makes — only the aim does — so between two rules at one aim this line moves
            // because the cuts landed elsewhere, not because there are more or fewer of them.
            println!(
                "  cut-quality   cuts={:<4} on-speech={:<4} plan-longest={:.3}s",
                total.cuts,
                total.on_speech,
                total.plan_longest as f64 / f64::from(transcribe::RATE),
            );
        }
    }
}

/// Whether the read regions `intervals` — ordered and non-overlapping, as the tiling returns
/// them — cover `start..end` between them. A re-read that splits a stretch in two still covers
/// it; one that drops part of it does not.
fn covered(intervals: &[(usize, usize)], start: usize, end: usize) -> bool {
    let mut at = start;
    for &(s, e) in intervals {
        if s <= at && at < e {
            at = e;
        }
        if at >= end {
            return true;
        }
    }
    at >= end
}

/// **Every pinned recording keeps being transcribed.** The three `asr-samples` recordings
/// through the product at the aim the tree shipped (7 s, one-sided) and at [`Cut::SHIPPED`]: the
/// recording still comes back with words, the read-region count does not fall, and no stretch of
/// it that the 7 s arm read comes back unread — a piece that used to be answered with text is not
/// answered with nothing.
///
/// The 7 s arm reproduces the previous record's division — shares at most the aim, each cut on
/// the quietest hop of the half second before it ([`Cut::quietest_at`]) — so the comparison is
/// the aim's, and the two arms differ in the guard as well: each runs its own cut's threshold.
///
/// The region count is the acceptance surface; the second reading is the property behind it,
/// because the aim moves the tiling and a merge is a region count that falls without a word
/// lost. Both arms run their own cut's guard, so the guard's change is part of what is
/// compared — and a region the guard refused was not read, so it cannot make either count.
#[test]
#[ignore = "needs the installed accuracy material; run by hand"]
fn pinned_recordings_keep_their_readings() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let readings: Vec<Pinned> = value["readings"]
        .as_array()
        .expect("readings")
        .iter()
        .map(|value| pinned(&root, value))
        .collect();
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let before = Cut::quietest_at(7, false);
    let mut measured = 0;
    for recording in &readings {
        if recording.verify().is_none() {
            eprintln!("skip: {} is not installed", recording.path.display());
            continue;
        }
        let audio = host::wav_mono_16k(&recording.path.display().to_string(), 0, usize::MAX)
            .unwrap_or_else(|error| panic!("{}: {error:#}", recording.path.display()));
        let old = transcriber
            .transcribe_with_cut(&audio, transcribe::RATE, before)
            .expect("the 7 s reading");
        let new = transcriber
            .transcribe(&audio, transcribe::RATE)
            .expect("the shipped reading");
        let read = |out: &transcribe::Transcription| -> Vec<(usize, usize)> {
            out.regions
                .iter()
                .filter(|region| region.read)
                .map(|region| (region.start, region.end))
                .collect()
        };
        let seconds = |out: &transcribe::Transcription| -> f64 {
            out.seconds(read(out).iter().map(|(start, end)| end - start).sum())
        };
        let heard = |out: &transcribe::Transcription| {
            words(
                &out.regions
                    .iter()
                    .filter_map(|region| region.text.as_deref())
                    .collect::<Vec<_>>()
                    .join(" "),
            )
            .len()
        };
        println!(
            "{}: 7 s {} regions ({} read) · {:.1} s read · {} words — shipped {} regions ({} \
             read) · {:.1} s read · {} words",
            recording.path.file_name().unwrap().to_string_lossy(),
            old.regions.len(),
            read(&old).len(),
            seconds(&old),
            heard(&old),
            new.regions.len(),
            read(&new).len(),
            seconds(&new),
            heard(&new),
        );
        assert!(
            heard(&new) > 0,
            "{} came back with no words at the shipped aim",
            recording.path.display()
        );
        let (was, is) = (read(&old), read(&new));
        assert!(
            is.len() >= was.len(),
            "{} reads {} regions where the 7 s aim read {}",
            recording.path.display(),
            is.len(),
            was.len()
        );
        for (start, end) in was {
            assert!(
                covered(&is, start, end),
                "{}: {:.1}–{:.1} s was read at the 7 s aim and is not covered at the shipped one",
                recording.path.display(),
                start as f64 / f64::from(transcribe::RATE),
                end as f64 / f64::from(transcribe::RATE)
            );
        }
        measured += 1;
    }
    assert!(measured > 0, "no pinned recording is installed");
}

/// **An input shorter than the aim still returns its text.** The acceptance surface for a
/// short input: a two-second slice of the control's speech is one piece, shorter than the aim,
/// so the placeholder rule does not judge it ([`transcribe::FILLER_WORDS`]) and it must come
/// back with words. The rule's threshold is covered where it is cheap — `transcribe`'s
/// `a_generic_word_over_seconds_of_audio_is_refused` reads a full piece and the longest one a
/// cut can leave.
#[test]
#[ignore = "needs the installed accuracy material; run by hand"]
fn a_short_input_is_still_read() {
    let _solo = support::solo("transcript accuracy");
    let Some(value) = manifest() else {
        return;
    };
    let root = paths::root();
    if model_installed(&root, &value).is_none() {
        return;
    }
    let Some(entry) = sources(&root, &value)
        .into_iter()
        .find(|source| source.name == "control")
        .and_then(|source| source.entries.into_iter().next())
    else {
        eprintln!("skip: the control source has no installed recording");
        return;
    };
    let mut transcriber =
        Transcriber::open_product(support::ceiling_mib()).expect("the product's transcriber opens");
    let offset = ((entry.skip_seconds + 5.0) * f64::from(transcribe::RATE)).round() as usize;
    let audio = host::wav_mono_16k(
        &entry.audio.path.display().to_string(),
        offset,
        2 * transcribe::RATE as usize,
    )
    .expect("two seconds of the control read");
    let out = transcriber
        .transcribe(&audio, transcribe::RATE)
        .expect("a two-second input is transcribed");
    let heard = out
        .regions
        .iter()
        .filter_map(|region| region.text.as_deref())
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "two seconds: {} regions, {} read, text={heard:?}",
        out.regions.len(),
        out.regions.iter().filter(|region| region.read).count()
    );
    assert!(
        !words(&heard).is_empty(),
        "a two-second input shorter than the {}-second aim came back with no text",
        transcribe::CUT_SECONDS
    );
}
