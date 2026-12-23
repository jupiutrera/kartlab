//! The random generator of numpy (`np.random.default_rng`), bit for bit.
//!
//! Tracks are defined by a seed, and the evaluation set is a fixed list of seeds: the same
//! seed must keep giving the same track. So this is numpy's `SeedSequence` feeding a PCG64
//! (XSL-RR 128/64), with the same way of turning bits into floats and bounded integers.

const POOL: usize = 4;
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_L: u32 = 0xca01_f9dd;
const MIX_R: u32 = 0x4973_f715;
const PCG_MULT: u128 = (2_549_297_995_355_413_924 << 64) | 4_865_540_595_714_422_341;

fn hash_mix(value: u32, hash: &mut u32) -> u32 {
    let mut v = value ^ *hash;
    *hash = hash.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
    r ^ (r >> 16)
}

/// Seed words of one or several non-negative integers, as `SeedSequence` splits them.
fn seed_words(seeds: &[u64]) -> Vec<u32> {
    let mut words = Vec::new();
    for &seed in seeds {
        words.push(seed as u32);
        if seed >> 32 != 0 {
            words.push((seed >> 32) as u32);
        }
    }
    words
}

fn seed_state(seeds: &[u64]) -> [u64; 4] {
    let entropy = seed_words(seeds);
    let mut hash = INIT_A;
    let mut pool = [0u32; POOL];
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hash_mix(entropy.get(i).copied().unwrap_or(0), &mut hash);
    }
    for src in 0..POOL {
        for dst in 0..POOL {
            if src != dst {
                pool[dst] = mix(pool[dst], hash_mix(pool[src], &mut hash));
            }
        }
    }
    for &word in entropy.iter().skip(POOL) {
        for slot in &mut pool {
            *slot = mix(*slot, hash_mix(word, &mut hash));
        }
    }
    let mut hash = INIT_B;
    let mut words = [0u32; 8];
    for (i, word) in words.iter_mut().enumerate() {
        let mut v = pool[i % POOL] ^ hash;
        hash = hash.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash);
        *word = v ^ (v >> 16);
    }
    std::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
}

#[derive(Clone, Debug)]
pub struct Rng {
    state: u128,
    inc: u128,
    /// The unused half of a 64-bit draw: 32-bit draws use both halves, the low one first.
    spare: Option<u32>,
}

impl Rng {
    /// `np.random.default_rng(seed)`.
    pub fn new(seed: u64) -> Self {
        Self::from_seeds(&[seed])
    }

    /// `np.random.default_rng([a, b, ...])`.
    pub fn from_seeds(seeds: &[u64]) -> Self {
        let [a, b, c, d] = seed_state(seeds);
        let mut rng = Self {
            state: 0,
            inc: (((u128::from(c) << 64) | u128::from(d)) << 1) | 1,
            spare: None,
        };
        rng.advance();
        rng.state = rng
            .state
            .wrapping_add((u128::from(a) << 64) | u128::from(b));
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.advance();
        let folded = ((self.state >> 64) as u64) ^ (self.state as u64);
        folded.rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(high) = self.spare.take() {
            return high;
        }
        let both = self.next_u64();
        self.spare = Some((both >> 32) as u32);
        both as u32
    }

    /// `rng.random()`: uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `rng.uniform(low, high)`. It draws even when both ends are equal, as numpy does.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    /// A standard normal number (Box-Muller). The only draw here that is not numpy's.
    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.random()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.random()).cos()
    }

    /// `rng.integers(0, bound)` for `1 <= bound <= 2^32 - 1` (Lemire's method, unbiased).
    pub fn integers(&mut self, bound: u32) -> u32 {
        assert!(bound > 0, "the bound must be positive");
        if bound == 1 {
            return 0; // numpy draws nothing here
        }
        let mut m = u64::from(self.next_u32()) * u64::from(bound);
        if (m as u32) < bound {
            let threshold = bound.wrapping_neg() % bound;
            while (m as u32) < threshold {
                m = u64::from(self.next_u32()) * u64::from(bound);
            }
        }
        (m >> 32) as u32
    }
}
