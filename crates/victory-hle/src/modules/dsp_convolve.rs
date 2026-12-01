//! Partitioned frequency-domain convolution for the console's audio DSP,
//! kept host-independent so its arithmetic is covered on every platform.
//!
//! The console hands the impulse response to `XDspActivate` already in its
//! frequency-domain layout: a run of complex (real, imaginary) float pairs,
//! split into filter blocks of `blockFrameCount` pairs each. A stereo IR
//! holds one such run per channel. Each block is the spectrum of one
//! time-domain slice of the filter; a real slice of `block` samples has
//! `block + 1` unique bins of a `2 * block` point FFT, of which the console
//! stores the first `block` (the Nyquist bin is dropped). The missing half
//! is reconstructed by conjugate symmetry before an inverse transform.

/// An in-place iterative radix-2 FFT over split real and imaginary parts,
/// with precomputed stage-contiguous twiddle tables and runtime AVX2+FMA.
struct Fft {
    n: usize,
    /// Stage-contiguous twiddles for `half = 1, 2, 4, ..., n/2` at offset `half - 1`.
    cos: Vec<f32>,
    sin: Vec<f32>,
    neg_sin: Vec<f32>,
    /// Bit-reversal swap pairs `(i, rev[i])` with `i < rev[i]`.
    swaps: Vec<(u32, u32)>,
    #[cfg(target_arch = "x86_64")]
    use_avx2: bool,
}

impl Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2);
        let bits = n.trailing_zeros();
        let swaps: Vec<(u32, u32)> = (0..n as u32)
            .filter_map(|i| {
                let j = i.reverse_bits() >> (32 - bits);
                (i < j).then_some((i, j))
            })
            .collect();
        let mut cos = Vec::with_capacity(n - 1);
        let mut sin = Vec::with_capacity(n - 1);
        let mut neg_sin = Vec::with_capacity(n - 1);
        let mut half = 1usize;
        while half < n {
            for k in 0..half {
                let a = -std::f64::consts::PI * k as f64 / half as f64;
                let s = a.sin() as f32;
                cos.push(a.cos() as f32);
                sin.push(s);
                neg_sin.push(-s);
            }
            half *= 2;
        }
        Self {
            n,
            cos,
            sin,
            neg_sin,
            swaps,
            #[cfg(target_arch = "x86_64")]
            use_avx2: std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"),
        }
    }

    /// Forward transform (no scaling); `inverse` conjugates the twiddles
    /// and scales by `1 / n`.
    fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        assert!(re.len() == n && im.len() == n);
        for &(i, j) in &self.swaps {
            re.swap(i as usize, j as usize);
            im.swap(i as usize, j as usize);
        }
        let sin_tbl = if inverse { &self.neg_sin } else { &self.sin };
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: runtime check confirmed AVX2 + FMA; `re` and `im` have length `n`,
            // `n` is a power of two >= 2, and `cos`/`sin_tbl` hold `n - 1` stage twiddles.
            unsafe {
                fft_stages_avx2(n, re, im, &self.cos, sin_tbl, inverse);
            }
            return;
        }
        fft_stages_scalar(n, re, im, &self.cos, sin_tbl, inverse);
    }
}

#[inline]
fn fft_stages_small(n: usize, re: &mut [f32], im: &mut [f32], inverse: bool) {
    // Stage 1: len = 2, half = 1, twiddle = (1, 0).
    for start in (0..n).step_by(2) {
        let (ra, rb) = (re[start], re[start + 1]);
        let (ia, ib) = (im[start], im[start + 1]);
        re[start] = ra + rb;
        re[start + 1] = ra - rb;
        im[start] = ia + ib;
        im[start + 1] = ia - ib;
    }
    // Stage 2: len = 4, half = 2, twiddles = (1, 0) and (0, +/-1).
    if n >= 4 {
        if inverse {
            for start in (0..n).step_by(4) {
                let (ra0, rb0) = (re[start], re[start + 2]);
                let (ia0, ib0) = (im[start], im[start + 2]);
                re[start] = ra0 + rb0;
                re[start + 2] = ra0 - rb0;
                im[start] = ia0 + ib0;
                im[start + 2] = ia0 - ib0;

                let (ra1, rb1) = (re[start + 1], re[start + 3]);
                let (ia1, ib1) = (im[start + 1], im[start + 3]);
                re[start + 1] = ra1 - ib1;
                re[start + 3] = ra1 + ib1;
                im[start + 1] = ia1 + rb1;
                im[start + 3] = ia1 - rb1;
            }
        } else {
            for start in (0..n).step_by(4) {
                let (ra0, rb0) = (re[start], re[start + 2]);
                let (ia0, ib0) = (im[start], im[start + 2]);
                re[start] = ra0 + rb0;
                re[start + 2] = ra0 - rb0;
                im[start] = ia0 + ib0;
                im[start + 2] = ia0 - ib0;

                let (ra1, rb1) = (re[start + 1], re[start + 3]);
                let (ia1, ib1) = (im[start + 1], im[start + 3]);
                re[start + 1] = ra1 + ib1;
                re[start + 3] = ra1 - ib1;
                im[start + 1] = ia1 - rb1;
                im[start + 3] = ia1 + rb1;
            }
        }
    }
}

fn fft_stages_scalar(
    n: usize,
    re: &mut [f32],
    im: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    fft_stages_small(n, re, im, inverse);
    let mut half = 4;
    while half < n {
        let len = half * 2;
        let wrs = &cos[half - 1..half - 1 + half];
        let wis = &sin[half - 1..half - 1 + half];
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (wr, wi) = (wrs[k], wis[k]);
                let (a, b) = (start + k, start + k + half);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        half = len;
    }
    if inverse {
        let scale = 1.0 / n as f32;
        re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fft_stages_avx2(
    n: usize,
    re: &mut [f32],
    im: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    use std::arch::x86_64::*;

    fft_stages_small(n, re, im, inverse);

    // Stage 3: len = 8, half = 4 (4-wide SSE/AVX butterfly).
    if n >= 8 {
        // SAFETY: `n >= 8` guarantees `cos`/`sin` have at least 7 elements (indices 3..7).
        let wr = unsafe { _mm_loadu_ps(cos.as_ptr().add(3)) };
        let wi = unsafe { _mm_loadu_ps(sin.as_ptr().add(3)) };
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        for start in (0..n).step_by(8) {
            // SAFETY: `start + 8 <= n == re.len() == im.len()`.
            unsafe {
                let ra = _mm_loadu_ps(rp.add(start));
                let ia = _mm_loadu_ps(ip.add(start));
                let rb = _mm_loadu_ps(rp.add(start + 4));
                let ib = _mm_loadu_ps(ip.add(start + 4));
                let tr = _mm_fmsub_ps(rb, wr, _mm_mul_ps(ib, wi));
                let ti = _mm_fmadd_ps(rb, wi, _mm_mul_ps(ib, wr));
                _mm_storeu_ps(rp.add(start), _mm_add_ps(ra, tr));
                _mm_storeu_ps(ip.add(start), _mm_add_ps(ia, ti));
                _mm_storeu_ps(rp.add(start + 4), _mm_sub_ps(ra, tr));
                _mm_storeu_ps(ip.add(start + 4), _mm_sub_ps(ia, ti));
            }
        }
    }

    // Stages with half >= 8: 8-wide AVX2+FMA butterflies.
    let mut half = 8usize;
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    while half < n {
        let len = half * 2;
        // SAFETY: `half < n` implies `half - 1 + half <= n - 1 == cos.len() == sin.len()`.
        let wrp = unsafe { cos.as_ptr().add(half - 1) };
        let wip = unsafe { sin.as_ptr().add(half - 1) };
        for start in (0..n).step_by(len) {
            let mut k = 0usize;
            while k < half {
                // SAFETY: `half` is a multiple of 8, `k + 8 <= half`, and `start + k + half + 8 <= n`.
                unsafe {
                    let wr = _mm256_loadu_ps(wrp.add(k));
                    let wi = _mm256_loadu_ps(wip.add(k));
                    let ra = _mm256_loadu_ps(rp.add(start + k));
                    let ia = _mm256_loadu_ps(ip.add(start + k));
                    let rb = _mm256_loadu_ps(rp.add(start + k + half));
                    let ib = _mm256_loadu_ps(ip.add(start + k + half));
                    let tr = _mm256_fmsub_ps(rb, wr, _mm256_mul_ps(ib, wi));
                    let ti = _mm256_fmadd_ps(rb, wi, _mm256_mul_ps(ib, wr));
                    _mm256_storeu_ps(rp.add(start + k), _mm256_add_ps(ra, tr));
                    _mm256_storeu_ps(ip.add(start + k), _mm256_add_ps(ia, ti));
                    _mm256_storeu_ps(rp.add(start + k + half), _mm256_sub_ps(ra, tr));
                    _mm256_storeu_ps(ip.add(start + k + half), _mm256_sub_ps(ia, ti));
                }
                k += 8;
            }
        }
        half = len;
    }

    if inverse {
        let scale = 1.0 / n as f32;
        if n >= 8 {
            let vs = _mm256_set1_ps(scale);
            let mut i = 0usize;
            while i < n {
                // SAFETY: `n` is a power of two >= 8, so `i + 8 <= n`.
                unsafe {
                    _mm256_storeu_ps(rp.add(i), _mm256_mul_ps(_mm256_loadu_ps(rp.add(i)), vs));
                    _mm256_storeu_ps(ip.add(i), _mm256_mul_ps(_mm256_loadu_ps(ip.add(i)), vs));
                }
                i += 8;
            }
        } else {
            re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_bins_avx2(
    re: &mut [f32],
    im: &mut [f32],
    xr: &[f32],
    xi: &[f32],
    hr: &[f32],
    hi: &[f32],
) {
    use std::arch::x86_64::*;

    let bins = re.len();
    assert!(
        im.len() == bins && xr.len() == bins && xi.len() == bins && hr.len() == bins && hi.len() == bins
    );
    let chunks = bins & !7;
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    let xrp = xr.as_ptr();
    let xip = xi.as_ptr();
    let hrp = hr.as_ptr();
    let hip = hi.as_ptr();
    let mut b = 0usize;
    while b < chunks {
        // SAFETY: `b + 8 <= chunks <= bins` and all six slices have length `bins`.
        unsafe {
            let ar = _mm256_loadu_ps(xrp.add(b));
            let ai = _mm256_loadu_ps(xip.add(b));
            let br = _mm256_loadu_ps(hrp.add(b));
            let bi = _mm256_loadu_ps(hip.add(b));
            let yr = _mm256_loadu_ps(rp.add(b));
            let yi = _mm256_loadu_ps(ip.add(b));
            let yr = _mm256_fnmadd_ps(ai, bi, _mm256_fmadd_ps(ar, br, yr));
            let yi = _mm256_fmadd_ps(ai, br, _mm256_fmadd_ps(ar, bi, yi));
            _mm256_storeu_ps(rp.add(b), yr);
            _mm256_storeu_ps(ip.add(b), yi);
        }
        b += 8;
    }
    while b < bins {
        let (ar, ai) = (xr[b], xi[b]);
        let (br, bi) = (hr[b], hi[b]);
        re[b] += ar * br - ai * bi;
        im[b] += ar * bi + ai * br;
        b += 1;
    }
}

/// One stream's convolution state, kept in flat split real/imaginary buffers
/// with a ring-buffer history cursor and reusable FFT scratch so `process`
/// performs zero heap allocations.
pub(crate) struct Convolver {
    block: usize,
    fft_len: usize,
    /// Number of unique Hermitian bins (`block + 1`) for real-valued signals.
    half: usize,
    /// 8-float-aligned bin stride (`>= half`) so AVX2 MAC runs with zero scalar tail.
    stride: usize,
    blocks: usize,
    channels: usize,
    fft: Fft,
    /// Flat per-channel half-spectrum filters: `[channel_or_0][part * stride + bin]`.
    filters_re: Vec<Vec<f32>>,
    filters_im: Vec<Vec<f32>>,
    /// Circular ring of past input half-spectra: `[channel][slot * stride + bin]`.
    history_re: Vec<Vec<f32>>,
    history_im: Vec<Vec<f32>>,
    /// Index of the most recently written history slot in `0..blocks`.
    head: usize,
    /// Reusable forward-FFT scratch of length `fft_len`.
    fft_re: Vec<f32>,
    fft_im: Vec<f32>,
    /// Reusable frequency-domain accumulation / IFFT scratch of length `fft_len.max(stride)`.
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    /// Samples carried from one output block to the next.
    tail: Vec<Vec<f32>>,
}

impl Convolver {
    /// `ir` holds `ir_floats` floats per channel. With `stereo_ir` each
    /// channel has its own filter; otherwise one filter feeds both.
    pub(crate) fn new(
        ir: &[f32],
        ir_floats: usize,
        block: usize,
        channels: usize,
        stereo_ir: bool,
    ) -> Option<Self> {
        if !block.is_power_of_two() || block == 0 || !(1..=2).contains(&channels) {
            return None;
        }
        let fft_len = block * 2;
        let half = block + 1;
        let stride = (half + 7) & !7;
        let pairs = ir_floats / 2;
        let mut blocks = pairs / block;
        if blocks == 0 || ir.len() < ir_floats * if stereo_ir { channels } else { 1 } {
            return None;
        }
        // The title's IRs end in one partition that is not a filter: it
        // starts with the word 0xfffface1 (not a number as a float), seen in
        // every IR of build 1.0.2.1, 2,048 floats before `ir_floats` ends.
        // The filter is the partitions before the first such one.
        let ends = |at: usize| ir.get(at).is_some_and(|v| v.to_bits() == 0xffff_ace1 || !v.is_finite());
        if let Some(first) = (0..blocks).find(|&filter| ends(filter * block * 2)) {
            blocks = first;
            if blocks == 0 {
                return None;
            }
        }
        let fft = Fft::new(fft_len);
        let filter_channels = if stereo_ir { channels } else { 1 };
        let mut filters_re = Vec::with_capacity(filter_channels);
        let mut filters_im = Vec::with_capacity(filter_channels);
        let mut scratch_re = vec![0.0f32; fft_len];
        let mut scratch_im = vec![0.0f32; fft_len];
        for channel in 0..filter_channels {
            let base = channel * ir_floats;
            let mut f_re = vec![0.0f32; blocks * stride];
            let mut f_im = vec![0.0f32; blocks * stride];
            for filter in 0..blocks {
                let at = base + filter * block * 2;
                let stored = &ir[at..at + block * 2];
                scratch_re.fill(0.0);
                scratch_im.fill(0.0);
                for (bin, pair) in stored.as_chunks::<2>().0.iter().enumerate() {
                    // A stray word that is not a number would make every
                    // output sample infinite: it counts as zero.
                    let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
                    scratch_re[bin] = clean(pair[0]);
                    scratch_im[bin] = clean(pair[1]);
                }
                // Bin `block` (Nyquist) was not stored; the upper half is
                // the conjugate mirror of the lower half.
                for bin in 1..block {
                    scratch_re[fft_len - bin] = scratch_re[bin];
                    scratch_im[fft_len - bin] = -scratch_im[bin];
                }
                // The title's partitions are windows of 2 * `block` samples
                // a `block` apart (each one's second half is the next one's
                // first: measured on build 1.0.2.1's IRs). The overlap-add
                // below wants `block` samples zero-padded: keep the first
                // half of each window, the next partition holds the rest.
                fft.run(&mut scratch_re, &mut scratch_im, true);
                scratch_re[block..].fill(0.0);
                scratch_im.fill(0.0);
                fft.run(&mut scratch_re, &mut scratch_im, false);
                let dst = filter * stride;
                f_re[dst..dst + half].copy_from_slice(&scratch_re[..half]);
                f_im[dst..dst + half].copy_from_slice(&scratch_im[..half]);
            }
            filters_re.push(f_re);
            filters_im.push(f_im);
        }
        let history_re = (0..channels).map(|_| vec![0.0f32; blocks * stride]).collect();
        let history_im = (0..channels).map(|_| vec![0.0f32; blocks * stride]).collect();
        let tail = vec![vec![0.0; block]; channels];
        Some(Self {
            block,
            fft_len,
            half,
            stride,
            blocks,
            channels,
            fft,
            filters_re,
            filters_im,
            history_re,
            history_im,
            head: 0,
            fft_re: scratch_re,
            fft_im: scratch_im,
            sum_re: vec![0.0f32; fft_len.max(stride)],
            sum_im: vec![0.0f32; fft_len.max(stride)],
            tail,
        })
    }

    /// Clears the block history, for the tests.
    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        for channel in &mut self.history_re {
            channel.fill(0.0);
        }
        for channel in &mut self.history_im {
            channel.fill(0.0);
        }
        self.head = 0;
        for tail in &mut self.tail {
            tail.fill(0.0);
        }
    }

    /// Convolves one block. `input` and `output` are interleaved unless the
    /// matching deinterleaved flag is set; `gains` is `[begin, end]`, ramped
    /// linearly over the block as the console command specifies.
    pub(crate) fn process(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        gains: [f32; 2],
        deinterleaved_input: bool,
        deinterleaved_output: bool,
    ) -> bool {
        let needed = self.block * self.channels;
        if input.len() < needed || output.len() < needed {
            return false;
        }
        self.head = if self.head == 0 { self.blocks - 1 } else { self.head - 1 };
        let n = self.fft_len;
        let block = self.block;
        let half = self.half;
        let stride = self.stride;
        let head = self.head;
        let slot = head * stride;
        let step = (gains[1] - gains[0]) / block as f32;

        for channel in 0..self.channels {
            {
                if deinterleaved_input {
                    let src = &input[channel * block..(channel + 1) * block];
                    self.fft_re[..block].copy_from_slice(src);
                } else {
                    for frame in 0..block {
                        self.fft_re[frame] = input[frame * self.channels + channel];
                    }
                }
                self.fft_re[block..n].fill(0.0);
                self.fft_im[..n].fill(0.0);
                self.fft.run(&mut self.fft_re, &mut self.fft_im, false);
                self.history_re[channel][slot..slot + half].copy_from_slice(&self.fft_re[..half]);
                self.history_im[channel][slot..slot + half].copy_from_slice(&self.fft_im[..half]);
            }

            self.sum_re[..stride].fill(0.0);
            self.sum_im[..stride].fill(0.0);
            let h = channel.min(self.filters_re.len() - 1);
            let (hr, hi) = (&self.filters_re[h], &self.filters_im[h]);
            let (xr, xi) = (&self.history_re[channel], &self.history_im[channel]);
            for k in 0..self.blocks {
                let x = ((head + k) % self.blocks) * stride;
                let hk = k * stride;
                #[cfg(target_arch = "x86_64")]
                if self.fft.use_avx2 {
                    // SAFETY: runtime check confirmed AVX2 + FMA; all slices have length `stride`.
                    unsafe {
                        mac_bins_avx2(
                            &mut self.sum_re[..stride],
                            &mut self.sum_im[..stride],
                            &xr[x..x + stride],
                            &xi[x..x + stride],
                            &hr[hk..hk + stride],
                            &hi[hk..hk + stride],
                        );
                    }
                    continue;
                }
                for b in 0..half {
                    let (ar, ai) = (xr[x + b], xi[x + b]);
                    let (br, bi) = (hr[hk + b], hi[hk + b]);
                    self.sum_re[b] += ar * br - ai * bi;
                    self.sum_im[b] += ar * bi + ai * br;
                }
            }
            // Reconstruct the upper half once via Hermitian conjugate symmetry
            // (both input and IR partitions are purely real signals).
            for b in 1..block {
                self.sum_re[n - b] = self.sum_re[b];
                self.sum_im[n - b] = -self.sum_im[b];
            }
            self.fft.run(&mut self.sum_re[..n], &mut self.sum_im[..n], true);

            let tail = &mut self.tail[channel];
            if deinterleaved_output {
                let dst = &mut output[channel * block..(channel + 1) * block];
                for frame in 0..block {
                    let wet = self.sum_re[frame] + tail[frame];
                    let gain = gains[0] + step * frame as f32;
                    dst[frame] = wet * gain;
                }
            } else {
                for frame in 0..block {
                    let wet = self.sum_re[frame] + tail[frame];
                    let gain = gains[0] + step * frame as f32;
                    output[frame * self.channels + channel] = wet * gain;
                }
            }
            tail.copy_from_slice(&self.sum_re[block..n]);
        }
        true
    }
}

/// Builds the console's frequency-domain IR from a time-domain filter, for
/// the tests. `block` complex pairs are stored per filter block.
#[cfg(test)]
pub(crate) fn encode_ir(time: &[f32], block: usize) -> Vec<f32> {
    let blocks = time.len() / block;
    let fft = Fft::new(block * 2);
    let mut out = Vec::with_capacity(blocks * block * 2);
    for block_index in 0..blocks {
        let slice = &time[block_index * block..(block_index + 1) * block];
        let mut re = vec![0.0f32; block * 2];
        let mut im = vec![0.0f32; block * 2];
        re[..block].copy_from_slice(slice);
        fft.run(&mut re, &mut im, false);
        for i in 0..block {
            out.push(re[i]);
            out.push(im[i]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct time-domain convolution, the reference for the FFT path.
    fn direct(input: &[f32], ir: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; input.len()];
        for (i, &x) in input.iter().enumerate() {
            for (j, &h) in ir.iter().enumerate() {
                if i + j < out.len() {
                    out[i + j] += x * h;
                }
            }
        }
        out
    }

    fn stream(ir: &[f32], input: &[f32], block: usize, channels: usize) -> Vec<f32> {
        let encoded = encode_ir(ir, block);
        let mut convolver =
            Convolver::new(&encoded, encoded.len(), block, channels, false).unwrap();
        let mut output = vec![0.0f32; input.len()];
        for (block_index, chunk) in input.as_chunks::<512>().0.iter().enumerate() {
            assert!(convolver.process(
                &chunk[..block],
                &mut output[block_index * block..(block_index + 1) * block],
                [1.0, 1.0],
                false,
                false,
            ));
        }
        output
    }

    #[test]
    fn fft_round_trips_a_real_signal() {
        let fft = Fft::new(16);
        let mut re: Vec<f32> = (0..16).map(|i| (i as f32 * 0.3).sin()).collect();
        let mut im = vec![0.0f32; 16];
        let original = re.clone();
        fft.run(&mut re, &mut im, false);
        fft.run(&mut re, &mut im, true);
        for i in 0..16 {
            assert!((re[i] - original[i]).abs() < 1e-4 && im[i].abs() < 1e-4);
        }
    }

    #[test]
    fn impulse_response_copies_the_input() {
        let mut input = vec![0.0f32; 1024];
        input[3] = 1.0;
        let mut ir = vec![0.0f32; 512];
        ir[0] = 1.0;
        let got = stream(&ir, &input, 512, 1);
        let expected = direct(&input, &ir);
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
    }

    #[test]
    fn matches_direct_convolution_over_several_blocks() {
        const BLOCK: usize = 512;
        let input: Vec<f32> = (0..BLOCK * 4)
            .map(|i| (i as f32 * 0.07).sin() * 0.6)
            .collect();
        let ir: Vec<f32> = (0..BLOCK * 2)
            .map(|i| (-(i as f32) / 300.0).exp() * (i as f32 * 0.11).sin() * 0.2)
            .collect();
        let got = stream(&ir, &input, BLOCK, 1);
        let expected = direct(&input, &ir);
        let error: f32 = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(error < 0.02, "largest error {error}");
    }

    #[test]
    fn stereo_streams_keep_their_channels() {
        const BLOCK: usize = 512;
        let mut ir_left = vec![0.0f32; BLOCK];
        ir_left[0] = 1.0;
        let mut ir_right = vec![0.0f32; BLOCK];
        ir_right[4] = 0.5;
        let mut encoded = encode_ir(&ir_left, BLOCK);
        encoded.extend(encode_ir(&ir_right, BLOCK));
        // `impulseResponseLengthInFloats` is per channel for a stereo IR.
        let per_channel = encoded.len() / 2;
        let mut convolver = Convolver::new(&encoded, per_channel, BLOCK, 2, true).unwrap();
        let mut input = vec![0.0f32; BLOCK * 2];
        input[0] = 1.0; // left frame 0
        input[1] = 1.0; // right frame 0
        let mut output = vec![0.0f32; BLOCK * 2];
        assert!(convolver.process(&input, &mut output, [1.0, 1.0], false, false));
        assert!((output[0] - 1.0).abs() < 1e-3, "left passed through");
        assert!(output[1].abs() < 1e-3, "right delayed by four frames");
        assert!((output[4 * 2 + 1] - 0.5).abs() < 1e-3, "right echo");
    }

    #[test]
    fn ramped_gains_and_reset_change_the_output() {
        const BLOCK: usize = 512;
        let mut ir = vec![0.0f32; BLOCK];
        ir[0] = 1.0;
        let encoded = encode_ir(&ir, BLOCK);
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let input = vec![1.0f32; BLOCK];
        let mut output = vec![0.0f32; BLOCK];
        assert!(convolver.process(&input, &mut output, [0.0, 1.0], false, false));
        assert!(output[0].abs() < 1e-3);
        // The console does not store the Nyquist bin, so a reconstructed
        // impulse is off by a fraction of a percent.
        assert!(
            (output[BLOCK - 1] - 1.0).abs() < 5e-3,
            "gain ramps to one, got {}",
            output[BLOCK - 1]
        );
        convolver.reset();
        output.fill(0.0);
        assert!(convolver.process(&input, &mut output, [1.0, 1.0], false, false));
        assert!((output[0] - 1.0).abs() < 1e-3, "reset clears the history");
    }

    #[test]
    fn rejects_bad_layouts_and_buffers() {
        const BLOCK: usize = 512;
        let encoded = encode_ir(&vec![0.0f32; BLOCK], BLOCK);
        assert!(Convolver::new(&encoded, encoded.len(), 0, 1, false).is_none());
        assert!(Convolver::new(&encoded, encoded.len(), BLOCK, 3, false).is_none());
        assert!(Convolver::new(&encoded, 4, BLOCK, 1, false).is_none());
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let short = Vec::new();
        let mut output = Vec::new();
        assert!(!convolver.process(&short, &mut output, [1.0, 1.0], false, false));
    }

    /// The IR as build 1.0.2.1 of the title hands it over: partition `k`
    /// is the spectrum of `time[k * block..k * block + 2 * block]` (2-block
    /// windows a block apart), and one last partition starts with the word
    /// 0xfffface1.
    fn title_ir(time: &[f32], block: usize) -> Vec<f32> {
        let blocks = time.len() / block;
        let fft = Fft::new(block * 2);
        let mut out = Vec::with_capacity((blocks + 1) * block * 2);
        for block_index in 0..blocks {
            let mut re = vec![0.0f32; block * 2];
            let mut im = vec![0.0f32; block * 2];
            for (i, slot) in re.iter_mut().enumerate() {
                *slot = time.get(block_index * block + i).copied().unwrap_or(0.0);
            }
            fft.run(&mut re, &mut im, false);
            for i in 0..block {
                out.push(re[i]);
                out.push(im[i]);
            }
        }
        let mut trailer = vec![0.0f32; block * 2];
        trailer[0] = f32::from_bits(0xffff_ace1);
        out.extend(trailer);
        out
    }

    #[test]
    fn the_title_s_ir_layout_convolves_exactly() {
        const BLOCK: usize = 512;
        let ir: Vec<f32> = (0..BLOCK * 3).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let input: Vec<f32> = (0..BLOCK * 6).map(|i| ((i * 104_729) % 89) as f32 / 89.0 - 0.5).collect();
        let encoded = title_ir(&ir, BLOCK);
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let mut output = vec![0.0f32; input.len()];
        for (block_index, chunk) in input.chunks(BLOCK).enumerate() {
            assert!(convolver.process(
                chunk,
                &mut output[block_index * BLOCK..(block_index + 1) * BLOCK],
                [1.0, 1.0],
                false,
                false,
            ));
        }
        let reference = direct(&input, &ir);
        assert!(output.iter().all(|s| s.is_finite()), "the trailer partition reached the output");
        // As matches_direct_convolution_over_several_blocks: f32 FFTs. Windows
        // used whole would double their overlaps, an error the size of the
        // signal itself.
        let error = output.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(error < 0.02, "largest error {error}");
    }
}
