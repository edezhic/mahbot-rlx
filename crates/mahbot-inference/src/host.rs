// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Host-side pieces the live paths still need: RoPE tables at global positions,
//! the sampler, and a RIFF/WAVE reader for a 16 kHz recording.

use std::sync::Mutex;

use anyhow::Result;

/// The same, for rows that keep **global** positions `from..from + rows` —
/// what a window of a cached sequence needs: RoPE is applied at the position a
/// row has in the whole sequence, not at its offset inside the window. This is
/// f64 on purpose: the body's cached walk can reach thousands of positions, and
/// the graph's f32 synthetic tables (for a whole wave window) would drift.
///
/// A request that starts at position zero is a **prefix** table — a prompt's, or a
/// wave window's first run — and is served from the memo, which is why a recognition call
/// builds each of its prompt lengths once instead of once per piece: a 98-row table takes
/// ~0.1 ms to build and 1.6 µs from the memo, so the 318 s row's 69 pieces — a few lengths
/// between 31 and 95 rows, or 98 when a declared language adds its three ids — pay about a
/// tenth of a millisecond a length, about half a millisecond for the row, where a per-piece
/// build would pay ~7 ms. A request from a non-zero position is one or two rows of a decode
/// step and is built here: caching those would be a table per position, not one per shape.
pub fn rope_tables_at(from: usize, rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    if hd / 2 == 0 || rows == 0 {
        return (Vec::new(), Vec::new());
    }
    if from == 0 && rows <= ROPE_MEMO_ROWS {
        return memo_prefix(rows, hd, base);
    }
    angles(from, rows, hd, base)
}

/// The most rows the memo keeps for one `(base, head width)` pair. Every caller's
/// prefix is a prompt or a wave window — 98 rows is the longest prompt a recognition piece
/// builds, its 95 plus the three ids a declared language adds — so this is a bound on a
/// shape nothing in the tree reaches, not a working limit: past it a table is simply built
/// and dropped.
const ROPE_MEMO_ROWS: usize = 512;

/// One key's prefix tables, `cos`/`sin` over positions `0..cos.len() / half`.
struct Prefix {
    base: f64,
    hd: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

/// The prefix tables this process has built, one entry per `(base, head width)`.
///
/// The key is the base and the head width as well as the row count, and it has to be:
/// the builder serves the recognition body and the talker (both `1e6` at a 128-wide
/// head, which is why they share an entry), the code predictor (`1e6`) and the wave
/// head (`1e4`), so a memo keyed on the rung or the row count alone would hand one of
/// them another's table and nothing would refuse it. The tables are f64 and are
/// retained for the process's lifetime — 98 KiB for the longest recognition prompt at
/// a 128-wide head — so [`crate::release_process_memory`] drops them
/// ([`clear_rope_memo`]) and the recognition call's ceiling counts them
/// ([`rope_memo_bytes`]).
static ROPE_MEMO: Mutex<Vec<Prefix>> = Mutex::new(Vec::new());

/// Positions `from..from + rows` of `base`'s table, `hd` values per row — the one
/// loop body, which the memo's own growth runs over the rows it is missing.
fn angles(from: usize, rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    let half = hd / 2;
    let mut cos = vec![0f64; rows * half];
    let mut sin = vec![0f64; rows * half];
    for r in 0..rows {
        let p = from + r;
        for i in 0..half {
            let theta = p as f64 / base.powf(2.0 * i as f64 / hd as f64);
            cos[r * half + i] = theta.cos();
            sin[r * half + i] = theta.sin();
        }
    }
    (cos, sin)
}

/// The first `rows` rows of `(hd, base)`'s prefix, grown in place when a longer one
/// is asked for and copied out at the caller's length.
fn memo_prefix(rows: usize, hd: usize, base: f64) -> (Vec<f64>, Vec<f64>) {
    let half = hd / 2;
    let mut memo = ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    let at = memo
        .iter()
        .position(|p| p.hd == hd && p.base.to_bits() == base.to_bits());
    let at = at.unwrap_or_else(|| {
        memo.push(Prefix {
            base,
            hd,
            cos: Vec::new(),
            sin: Vec::new(),
        });
        memo.len() - 1
    });
    let cached = &mut memo[at];
    let have = cached.cos.len() / half;
    if have < rows {
        let (cos, sin) = angles(have, rows - have, hd, base);
        cached.cos.extend_from_slice(&cos);
        cached.sin.extend_from_slice(&sin);
    }
    (
        cached.cos[..rows * half].to_vec(),
        cached.sin[..rows * half].to_vec(),
    )
}

/// The bytes the rotary memo retains: an input the recognition call's memory ceiling
/// has to count, because they are resident for the process's lifetime and are not one
/// of the buffers a call holds.
pub fn rope_memo_bytes() -> u64 {
    let memo = ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner());
    memo.iter()
        .map(|p| (p.cos.capacity() + p.sin.capacity()) as u64 * 8)
        .sum()
}

/// Drop every memoised prefix — [`crate::release_process_memory`]'s host arm. The
/// next call rebuilds what it needs, so this is a cost, not a state change.
pub fn clear_rope_memo() {
    ROPE_MEMO.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn threefry2x32_20(c: (u32, u32), k: (u32, u32)) -> (u32, u32) {
    const KS_PARITY: u32 = 0x1BD1_1BDA;
    let ks = [k.0, k.1, k.0 ^ k.1 ^ KS_PARITY];
    let (mut x0, mut x1) = (c.0.wrapping_add(ks[0]), c.1.wrapping_add(ks[1]));
    let mix = |x0: &mut u32, x1: &mut u32, r: u32| {
        *x0 = x0.wrapping_add(*x1);
        *x1 = x1.rotate_left(r) ^ *x0;
    };
    for (i, group) in [
        [13u32, 15, 26, 6],
        [17, 29, 16, 24],
        [13, 15, 26, 6],
        [17, 29, 16, 24],
        [13, 15, 26, 6],
    ]
    .iter()
    .enumerate()
    {
        for r in group {
            mix(&mut x0, &mut x1, *r);
        }
        // Injection `i + 1`: the key words walk the schedule, and the round's own
        // number is added to the second word — exactly the shader's injections.
        x0 = x0.wrapping_add(ks[(i + 1) % 3]);
        x1 = x1.wrapping_add(ks[(i + 2) % 3]).wrapping_add(i as u32 + 1);
    }
    (x0, x1)
}

/// The engine's draw, on the host: temperature → softmax → top-k/top-p selection
/// → Gumbel-max over Threefry-2×32-20 — the arithmetic `Op::Sample` runs in its
/// shader, so the same logits and seed give the same id without a device trip.
pub fn draw(logits: &[f32], top_k: usize, top_p: f32, temperature: f32, seed: u64) -> usize {
    let inv_temp = 1.0 / temperature.max(1e-6);
    let mut p: Vec<f32> = logits.iter().map(|v| *v * inv_temp).collect();
    let m = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in p.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in p.iter_mut() {
        *v *= inv;
    }
    if top_k > 0 || (top_p < 1.0 && top_p > 0.0) {
        let k_limit = if top_k > 0 {
            top_k.min(p.len())
        } else {
            p.len()
        };
        // The repeated maximum the sampler used to scan for is a stable
        // descending order (`p` desc, then index asc): selecting the first
        // `k_limit` with a partial sort and sorting only those gives the same
        // prefix, and the top-p stop below cuts that prefix at the same place.
        let order = |a: &usize, b: &usize| {
            p[*b]
                .partial_cmp(&p[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        };
        let mut ranked: Vec<usize> = (0..p.len()).collect();
        if k_limit < ranked.len() {
            ranked.select_nth_unstable_by(k_limit, order);
            ranked.truncate(k_limit);
        }
        ranked.sort_unstable_by(order);
        let mut cum = 0f32;
        for &i in &ranked {
            let v = p[i];
            p[i] = -v - 1e-30;
            cum += v;
            if top_p < 1.0 && cum >= top_p {
                break;
            }
        }
        let mut new_sum = 0f32;
        for v in p.iter_mut() {
            if *v < 0.0 {
                *v = -*v - 1e-30;
                new_sum += *v;
            } else {
                *v = 0.0;
            }
        }
        let inv = 1.0 / new_sum.max(1e-12);
        for v in p.iter_mut() {
            *v *= inv;
        }
    }
    let raw = (seed as u32, (seed >> 32) as u32);
    let key = threefry2x32_20((0, 0), raw);
    let (mut best, mut picked) = (f32::NEG_INFINITY, 0usize);
    for (i, pr) in p.iter().enumerate() {
        if *pr <= 0.0 {
            continue;
        }
        let (r0, _) = threefry2x32_20((0, i as u32), key);
        let u = (r0 >> 8) as f32 / 16_777_216.0;
        let g = -(-u.max(1e-30).ln()).ln();
        let score = pr.ln() + g;
        if score > best {
            best = score;
            picked = i;
        }
    }
    picked
}

/// Write mono PCM16 WAV: `samples` at `rate` Hz.
pub fn write_wav16(path: &str, samples: &[f32], rate: u32) -> Result<()> {
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    let data_len = (samples.len() * 2) as u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for &v in samples {
        let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// A WAV's layout, read by one walk of its chunk list: what the reader decodes and what
/// the header counts, so the two cannot disagree about a file.
struct WavLayout {
    format: u16,
    channels: u16,
    rate: u32,
    /// Where the `data` chunk's samples start, and how many bytes of them the file
    /// actually holds — the last `data` chunk, with its declared length clamped to the
    /// bytes present, so a streamed or over-declared length is read for what it has
    /// rather than refused for what it claims.
    from: u64,
    bytes: u64,
}

impl WavLayout {
    fn bytes_per_sample(&self) -> u64 {
        if self.format == 3 { 4 } else { 2 }
    }

    fn frames(&self) -> u64 {
        self.bytes / (self.bytes_per_sample() * u64::from(self.channels))
    }
}

/// The chunks a layout walk reads through: [`wav_mono`] hands it the whole file, and
/// [`wav_header`] a handle that seeks past the audio instead. Both see one parse.
trait Chunks {
    /// The bytes the source holds, in total.
    fn len(&self) -> u64;
    /// Read up to `into.len()` bytes from `at`, returning how many were read.
    fn read(&mut self, at: u64, into: &mut [u8]) -> usize;
}

impl Chunks for &[u8] {
    fn len(&self) -> u64 {
        (*self).len() as u64
    }

    fn read(&mut self, at: u64, into: &mut [u8]) -> usize {
        let from = at as usize;
        let n = into.len().min(self.len().saturating_sub(from));
        into[..n].copy_from_slice(&self[from..from + n]);
        n
    }
}

impl Chunks for std::fs::File {
    fn len(&self) -> u64 {
        self.metadata().map_or(0, |meta| meta.len())
    }

    fn read(&mut self, at: u64, into: &mut [u8]) -> usize {
        use std::io::{Seek as _, SeekFrom};
        if self.seek(SeekFrom::Start(at)).is_err() {
            return 0;
        }
        std::io::Read::read(self, into).unwrap_or(0)
    }
}

/// The layout of `source`, walked once: the crate's defaults for a `fmt ` chunk the file
/// does not carry, the requirement that format and bit width agree, and the last `data`
/// chunk.
fn wav_layout(source: &mut impl Chunks, path: &str) -> Result<WavLayout> {
    let total = source.len();
    let mut head = [0u8; 12];
    if total < 12
        || source.read(0, &mut head) != 12
        || &head[0..4] != b"RIFF"
        || &head[8..12] != b"WAVE"
    {
        return Err(anyhow::anyhow!("`{path}` is not a RIFF/WAVE file"));
    }
    let (mut format, mut channels, mut rate, mut bits) = (1u16, 1u16, 16_000u32, 16u16);
    let mut data: Option<(u64, u64)> = None;
    let mut at = 12u64;
    while at + 8 <= total {
        let mut chunk = [0u8; 8];
        if source.read(at, &mut chunk) != 8 {
            break;
        }
        let len = u64::from(u32::from_le_bytes(chunk[4..8].try_into().unwrap()));
        let from = at + 8;
        match &chunk[0..4] {
            b"fmt " if len >= 16 => {
                let mut fmt = [0u8; 16];
                if source.read(from, &mut fmt) == 16 {
                    format = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
                    channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
                    rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                    bits = u16::from_le_bytes(fmt[14..16].try_into().unwrap());
                }
            }
            b"data" => data = Some((from, len.min(total.saturating_sub(from)))),
            _ => {}
        }
        at = from.saturating_add(len + (len & 1));
    }
    let (from, bytes) = data.ok_or_else(|| anyhow::anyhow!("`{path}` has no data chunk"))?;
    if channels == 0 || !((format == 1 && bits == 16) || (format == 3 && bits == 32)) {
        return Err(anyhow::anyhow!(
            "`{path}` is not PCM16 or float32 (format={format}, bits={bits}, channels={channels})"
        ));
    }
    if rate == 0 {
        return Err(anyhow::anyhow!("`{path}` declares a zero sample rate"));
    }
    Ok(WavLayout {
        format,
        channels,
        rate,
        from,
        bytes,
    })
}

/// `offset` is in output samples; `max_samples` limits the output.
pub fn wav_mono(path: &str, rate: u32, offset: usize, max_samples: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    let layout = wav_layout(&mut &bytes[..], path)?;
    if rate == 0 {
        return Err(anyhow::anyhow!("`{path}` declares a zero sample rate"));
    }
    let (format, channels, src_rate) = (layout.format, layout.channels, layout.rate);
    let data = bytes
        .get(layout.from as usize..(layout.from + layout.bytes) as usize)
        .unwrap_or(&[]);
    let frames = layout.frames() as usize;
    let sample = |i: usize| -> f32 {
        let j = i * channels as usize;
        if format == 3 {
            f32::from_le_bytes([
                data[4 * j],
                data[4 * j + 1],
                data[4 * j + 2],
                data[4 * j + 3],
            ])
        } else {
            i16::from_le_bytes([data[2 * j], data[2 * j + 1]]) as f32 / 32768.0
        }
    };
    let step = src_rate as f64 / rate as f64;
    let first = offset as f64 * step;
    let mut out = Vec::with_capacity(max_samples.min(frames));
    let mut o = 0usize;
    while out.len() < max_samples {
        let src = first + o as f64 * step;
        let i = src.floor() as usize;
        if i >= frames {
            break;
        }
        let frac = (src - i as f64) as f32;
        let s = if i + 1 < frames {
            sample(i) * (1.0 - frac) + sample(i + 1) * frac
        } else {
            sample(i)
        };
        out.push(s);
        o += 1;
    }
    Ok(out)
}

pub fn wav_mono_16k(path: &str, offset: usize, max_samples: usize) -> Result<Vec<f32>> {
    wav_mono(path, 16_000, offset, max_samples)
}

/// A WAV's declared sample rate and its sample frames, read from its `fmt ` and
/// `data` chunk headers — seeking past the chunks in between rather than reading the
/// audio — so a caller can refuse an input too large to hold before it holds it. The
/// walk is `wav_layout`, the same one the reader decodes with, so the count is the one
/// the read will produce: the last `data` chunk, its declared length clamped to the bytes
/// the file holds.
pub fn wav_header(path: &str) -> Result<(u32, u64)> {
    let mut file = std::fs::File::open(path)?;
    let layout = wav_layout(&mut file, path)?;
    Ok((layout.rate, layout.frames()))
}

/// The peak a recording must exceed before it is taken as it is, and the level a
/// quieter one is lifted to. A recogniser's own front end normalises nothing, so
/// the crate lifts a quiet recording and leaves a loud one alone.
pub const SPEECH_FLOOR: f32 = 0.1;
pub const SPEECH_TARGET: f32 = 0.7;

/// The crate's speech gain for `samples`: [`SPEECH_TARGET`] over the peak of a
/// recording whose peak is below [`SPEECH_FLOOR`], and 1.0 for anything louder
/// (or silent). One scalar over the samples it is given, so it is time-preserving
/// — a caller that applies it once over a whole input moves no mark in it, and
/// both conditioning paths share the rule rather than restating it.
pub fn speech_gain(samples: &[f32]) -> f32 {
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 0.0 && peak < SPEECH_FLOOR {
        SPEECH_TARGET / peak
    } else {
        1.0
    }
}

/// Linear-interpolation resample of mono PCM (the same arithmetic as
/// [`wav_mono`]'s reader with no offset and no sample limit). Returns `samples`
/// unchanged when the rates are equal.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let step = from as f64 / to as f64;
    let out_len = (samples.len() as f64 / step).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let src = o as f64 * step;
        let i = src.floor() as usize;
        if i >= samples.len() {
            break;
        }
        let frac = (src - i as f64) as f32;
        let s = if i + 1 < samples.len() {
            samples[i] * (1.0 - frac) + samples[i + 1] * frac
        } else {
            samples[i]
        };
        out.push(s);
    }
    out
}

fn mel_filters_slaney(bins: usize, n_freq: usize, sample_rate: f64, f_max: f64) -> Vec<f32> {
    // librosa.filters.mel(htk=False, norm="slaney"), the reference's filter bank.
    let mel = |f: f64| {
        if f < 1000.0 {
            3.0 * f / 200.0
        } else {
            15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln()
        }
    };
    let hz = |m: f64| {
        if m < 15.0 {
            200.0 * m / 3.0
        } else {
            1000.0 * (6.4f64.ln() * (m - 15.0) / 27.0).exp()
        }
    };
    let (m_lo, m_hi) = (mel(0.0), mel(f_max));
    let points: Vec<f64> = (0..bins + 2)
        .map(|i| hz(m_lo + (m_hi - m_lo) * i as f64 / (bins + 1) as f64))
        .collect();
    let mut fb = vec![0f32; n_freq * bins];
    for m in 0..bins {
        let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
        let area = if hi > lo { 2.0 / (hi - lo) } else { 0.0 };
        for f in 0..n_freq {
            let freq = f as f64 * sample_rate / ((n_freq - 1) * 2) as f64;
            let v = if freq >= lo && freq <= mid {
                (freq - lo) / (mid - lo)
            } else if freq > mid && freq <= hi {
                (hi - freq) / (hi - mid)
            } else {
                0.0
            };
            fb[f * bins + m] = (v * area) as f32;
        }
    }
    fb
}

/// 24 kHz log-mel for the speaker encoder: the reference's `mel_spectrogram`
/// (n_fft 1024, hop 256, 128 bins, 0–12 kHz, reflect padding, Slaney filters,
/// amplitude `sqrt(re²+im²+1e-9)` before the filter bank, natural log). This is a
/// separate front from [`crate::graphs::MelStage`]: that one is HTK/power for the
/// recognition encoder.
pub fn mel_24k(samples: &[f32]) -> (Vec<f32>, usize) {
    const N: usize = 1024;
    const HOP: usize = 256;
    const BINS: usize = 128;
    let pad = 384usize;
    let mut padded = vec![0f32; samples.len() + 2 * pad];
    for i in 0..padded.len() {
        let src = i as isize - pad as isize;
        let j = if src < 0 {
            (-src) as usize
        } else if src as usize >= samples.len() {
            2 * samples.len() - 2 - src as usize
        } else {
            src as usize
        };
        padded[i] = samples[j.min(samples.len() - 1)];
    }
    let frames = (padded.len().saturating_sub(N)) / HOP + 1;
    let window: Vec<f32> = (0..N)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos()) as f32)
        .collect();
    let n_freq = N / 2 + 1;
    let fb = mel_filters_slaney(BINS, n_freq, 24_000.0, 12_000.0);
    let mut out = vec![0f32; BINS * frames];
    for t in 0..frames {
        let mut re = vec![0f32; n_freq];
        let mut im = vec![0f32; n_freq];
        for k in 0..n_freq {
            let mut sr = 0f32;
            let mut si = 0f32;
            for i in 0..N {
                let a = 2.0 * std::f64::consts::PI * k as f64 * i as f64 / N as f64;
                let x = padded[t * HOP + i] * window[i];
                sr += x * a.cos() as f32;
                si -= x * a.sin() as f32;
            }
            re[k] = sr;
            im[k] = si;
        }
        for m in 0..BINS {
            let mut sum = 0f32;
            for k in 0..n_freq {
                sum += (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt() * fb[k * BINS + m];
            }
            out[m * frames + t] = sum.max(1e-5).ln();
        }
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::{resample, wav_header, write_wav16};

    /// The header a caller refuses from reads the same length the reader will
    /// produce, without the audio — and refuses only what the reader would refuse.
    #[test]
    fn a_wav_header_reports_what_the_reader_will_see() {
        let path = std::env::temp_dir().join(format!("mahbot-header-{}.wav", std::process::id()));
        let name = path.display().to_string();
        let samples: Vec<f32> = (0..8_000).map(|i| (i % 17) as f32 / 17.0).collect();
        write_wav16(&name, &samples, 16_000).expect("a temporary wav");
        let header = wav_header(&name);
        // The reader's own answer for the same file, so the two cannot drift.
        let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
        assert_eq!(header.unwrap(), (16_000, read.len() as u64));

        // `write_wav16`'s layout: `fmt ` at 12 (8 header + 16 body), `data` at 36.
        let pristine = std::fs::read(&path).expect("the wav just written");
        let fmt_at = 12usize;
        let data_at = fmt_at + 8 + 16;
        let rate_at = fmt_at + 8 + 4;

        // `fmt ` after `data`: the reader walks the whole chunk list and takes the last
        // `data` chunk, so the header must too rather than refusing at the first one.
        let mut reordered = pristine.clone();
        let fmt: Vec<u8> = reordered.drain(fmt_at..data_at).collect();
        reordered.extend_from_slice(&fmt);
        std::fs::write(&path, &reordered).expect("the reordered wav");
        assert_eq!(
            wav_header(&name).unwrap(),
            (16_000, 8_000),
            "a data chunk before the format is measured, not refused"
        );

        // The three refusals the reader makes, made here too.
        std::fs::write(&path, b"not a wav at all").expect("a stub");
        assert!(wav_header(&name).is_err(), "not RIFF/WAVE");
        let mut no_data = pristine.clone();
        no_data[data_at..data_at + 4].copy_from_slice(b"junk");
        std::fs::write(&path, &no_data).expect("a wav with no data chunk");
        assert!(wav_header(&name).is_err(), "no data chunk");
        let mut zero_rate = pristine.clone();
        zero_rate[rate_at..rate_at + 4].copy_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &zero_rate).expect("a wav with no rate");
        assert!(wav_header(&name).is_err(), "a zero sample rate");

        // A `data` chunk that declares more than the file holds — a streamed or corrupt
        // length — is read for what it has in both: the audio is not silently dropped
        // because the header claimed frames the reader will not produce.
        let data_len_at = data_at + 4;
        for declared in [0xFFFF_FFFFu32, 8_000 * 2 * 4] {
            let mut over = pristine.clone();
            over[data_len_at..data_len_at + 4].copy_from_slice(&declared.to_le_bytes());
            std::fs::write(&path, &over).expect("an over-declared wav");
            let read = super::wav_mono_16k(&name, 0, usize::MAX).expect("a readable wav");
            assert_eq!(
                wav_header(&name).unwrap(),
                (16_000, read.len() as u64),
                "a declared length of {declared} bytes is clamped to the file, in the header and \
                 in the read alike"
            );
            assert_eq!(read.len(), 8_000, "and every sample the file holds is read");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_same_rate_returns_the_input_unchanged() {
        let samples = [0.25f32, -0.5, 1.0, 0.0];
        assert_eq!(resample(&samples, 16_000, 16_000), samples);
    }

    #[test]
    fn twenty_four_k_to_sixteen_k_keeps_three_samples_in_two() {
        let samples: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let out = resample(&samples, 24_000, 16_000);
        assert_eq!(out.len(), 16);
        // 24·2/3 = 16 output samples, at source positions `o · 1.5`.
        assert_eq!(out[1], 1.5);
        assert_eq!(out[2], 3.0);
    }

    /// The rotary memo's key is the base and the head width as well as the rows: the
    /// builder is shared by the recognition body, the talker and the wave head, so a
    /// prefix served from another key's entry is a wrong table that nothing refuses.
    /// The rows are not the key, which is why a shorter request is the entry's own first
    /// rows and a longer one grows it.
    #[test]
    fn the_rotary_memo_is_keyed_by_base_and_head_width() {
        let fresh = |from: usize, rows: usize, hd: usize, base: f64| {
            super::clear_rope_memo();
            super::rope_tables_at(from, rows, hd, base)
        };
        let (long, other_base, other_hd, tail) = (
            fresh(0, 7, 8, 1e6),
            fresh(0, 7, 8, 1e4),
            fresh(0, 7, 4, 1e6),
            fresh(5, 2, 8, 1e6),
        );
        // A short prefix first, so every request below finds an entry to grow or read.
        super::clear_rope_memo();
        assert_eq!(super::rope_tables_at(0, 3, 8, 1e6).0.len(), 3 * 4);
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e6),
            long,
            "the grown prefix"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 8, 1e4),
            other_base,
            "the base is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(0, 7, 4, 1e6),
            other_hd,
            "the head width is part of the key"
        );
        assert_eq!(
            super::rope_tables_at(5, 2, 8, 1e6),
            tail,
            "a non-zero start is not a prefix and is not memoised"
        );
        let (cos, sin) = super::rope_tables_at(0, 2, 8, 1e6);
        assert_eq!(
            (cos, sin),
            (long.0[..2 * 4].to_vec(), long.1[..2 * 4].to_vec()),
            "a shorter request is the entry's own first rows"
        );
        super::clear_rope_memo();
    }
}
