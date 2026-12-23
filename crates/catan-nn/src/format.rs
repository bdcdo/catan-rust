//! The `.ctnn` v1 header and checksum. See `FORMAT.md`.

use catan_core::action::ACTION_SPACE;
use catan_core::topology::{N_EDGES, N_HEXES, N_INTERSECTIONS};

pub const MAGIC: [u8; 4] = *b"CTNN";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 64;

/// Bounds that keep a corrupt header from asking for a huge allocation.
const MAX_FEATURES: u32 = 4096;
const MAX_WIDTH: u32 = 1024;
const MAX_LAYERS: u32 = 64;
const MAX_AUX: u32 = 1024;
const MAX_PARAMS: u64 = 1 << 26;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arch {
    Mlp = 1,
    Gnn = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Header {
    pub arch: Arch,
    /// Which encoder the weights were trained on; the runner compares it with
    /// the encoder it has.
    pub obs_schema: u32,
    pub f_hex: u32,
    pub f_vertex: u32,
    pub f_edge: u32,
    pub f_global: u32,
    pub width: u32,
    pub layers: u32,
    pub aux_dim: u32,
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// Not a `.ctnn` file this build can read, and why.
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Invalid(why) => write!(f, "invalid .ctnn: {why}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub(crate) fn invalid(why: impl Into<String>) -> Error {
    Error::Invalid(why.into())
}

impl Header {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let bounded = |name: &str, v: u32, max: u32| {
            if v == 0 || v > max {
                Err(invalid(format!("{name} = {v}, expected 1..={max}")))
            } else {
                Ok(())
            }
        };
        bounded("f_hex", self.f_hex, MAX_FEATURES)?;
        bounded("f_vertex", self.f_vertex, MAX_FEATURES)?;
        bounded("f_edge", self.f_edge, MAX_FEATURES)?;
        bounded("f_global", self.f_global, MAX_FEATURES)?;
        bounded("width", self.width, MAX_WIDTH)?;
        bounded("layers", self.layers, MAX_LAYERS)?;
        bounded("aux_dim", self.aux_dim, MAX_AUX)?;
        let n = self.n_params();
        if n > MAX_PARAMS {
            return Err(invalid(format!("{n} parameters, limit {MAX_PARAMS}")));
        }
        Ok(())
    }

    /// Width of the flattened observation.
    pub fn flat_input(&self) -> usize {
        N_HEXES * self.f_hex as usize
            + N_INTERSECTIONS * self.f_vertex as usize
            + N_EDGES * self.f_edge as usize
            + self.f_global as usize
    }

    /// How many `f32` the payload holds.
    pub fn n_params(&self) -> u64 {
        let d = u64::from(self.width);
        let l = u64::from(self.layers);
        let a = u64::from(self.aux_dim);
        let actions = ACTION_SPACE as u64;
        let linear = |n_in: u64, n_out: u64| (n_in + 1) * n_out;
        match self.arch {
            Arch::Mlp => {
                linear(self.flat_input() as u64, d)
                    + (l.saturating_sub(1)) * linear(d, d)
                    + linear(d, actions)
                    + linear(d, 4)
                    + linear(d, a)
            }
            Arch::Gnn => {
                let embed = linear(self.f_hex.into(), d)
                    + linear(self.f_vertex.into(), d)
                    + linear(self.f_edge.into(), d)
                    + linear(self.f_global.into(), d);
                let block = 2 * linear(4 * d, d) + 2 * linear(3 * d, d) + 4 * 2 * d;
                let global_policy = actions - (2 * N_INTERSECTIONS + N_EDGES + N_HEXES) as u64;
                let heads = linear(d, 2)
                    + linear(d, 1)
                    + linear(d, 1)
                    + linear(d, global_policy)
                    + linear(d, d)
                    + linear(d, 4)
                    + linear(d, d)
                    + linear(d, a);
                embed + l * block + heads
            }
        }
    }

    /// Serialise a whole file: header, checksum and `params`.
    pub(crate) fn encode(&self, params: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + params.len() * 4);
        out.extend_from_slice(&MAGIC);
        for v in [
            VERSION,
            self.arch as u32,
            self.obs_schema,
            self.f_hex,
            self.f_vertex,
            self.f_edge,
            self.f_global,
            self.width,
            self.layers,
            ACTION_SPACE as u32,
            self.aux_dim,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(params.len() as u64).to_le_bytes());
        debug_assert_eq!(out.len(), 56);
        out.extend_from_slice(&[0; 8]);
        for &p in params {
            out.extend_from_slice(&p.to_le_bytes());
        }
        let crc = crc32(&[&out[..56], &out[HEADER_LEN..]]);
        out[56..60].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Verify a whole file and return its header and parameters.
    pub(crate) fn decode(bytes: &[u8]) -> Result<(Header, Vec<f32>), Error> {
        if bytes.len() < HEADER_LEN {
            return Err(invalid(format!(
                "{} bytes, shorter than the header",
                bytes.len()
            )));
        }
        if bytes[..4] != MAGIC {
            return Err(invalid("bad magic"));
        }
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        if u32_at(4) != VERSION {
            return Err(invalid(format!("unsupported version {}", u32_at(4))));
        }
        let arch = match u32_at(8) {
            1 => Arch::Mlp,
            2 => Arch::Gnn,
            other => return Err(invalid(format!("unknown architecture {other}"))),
        };
        if u32_at(40) != ACTION_SPACE as u32 {
            return Err(invalid(format!(
                "action space {}, this engine has {ACTION_SPACE}",
                u32_at(40)
            )));
        }
        if u32_at(60) != 0 {
            return Err(invalid("reserved field is not zero"));
        }
        let header = Header {
            arch,
            obs_schema: u32_at(12),
            f_hex: u32_at(16),
            f_vertex: u32_at(20),
            f_edge: u32_at(24),
            f_global: u32_at(28),
            width: u32_at(32),
            layers: u32_at(36),
            aux_dim: u32_at(44),
        };
        header.validate()?;
        let n = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
        if n != header.n_params() {
            return Err(invalid(format!(
                "header says {n} parameters, these dimensions need {}",
                header.n_params()
            )));
        }
        let payload = &bytes[HEADER_LEN..];
        if payload.len() as u64 != n * 4 {
            return Err(invalid(format!(
                "payload is {} bytes, expected {}",
                payload.len(),
                n * 4
            )));
        }
        if crc32(&[&bytes[..56], payload]) != u32_at(56) {
            return Err(invalid("checksum mismatch"));
        }
        let params: Vec<f32> = payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if params.iter().any(|p| !p.is_finite()) {
            return Err(invalid("non-finite weight"));
        }
        Ok((header, params))
    }
}

/// CRC-32 (IEEE 802.3), the one `zlib.crc32` computes.
fn crc32(parts: &[&[u8]]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut c = !0u32;
    for part in parts {
        for &b in *part {
            c = TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
        }
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_published_check_value() {
        assert_eq!(crc32(&[b"123456789"]), 0xcbf4_3926);
        assert_eq!(crc32(&[b"1234", b"56789"]), 0xcbf4_3926);
    }
}
