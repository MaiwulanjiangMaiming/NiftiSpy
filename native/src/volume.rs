//! Scalar NIfTI readers shared by the optional N-API and WASM bindings.
//! Keep the on-disk layout and orientation rules in sync with src/nifti.
use serde::{Deserialize, Serialize};

#[allow(non_snake_case)]
#[derive(Serialize, Deserialize, Clone)]
pub(crate) struct Header {
    pub(crate) version: u8,
    pub(crate) ndim: i32,
    pub(crate) nx: usize,
    pub(crate) ny: usize,
    pub(crate) nz: usize,
    pub(crate) nt: usize,
    pub(crate) nu: usize,
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) dz: f64,
    pub(crate) dt: f64,
    pub(crate) datatype: i32,
    pub(crate) bitpix: i32,
    pub(crate) voxOffset: usize,
    pub(crate) scl_slope: f64,
    pub(crate) scl_inter: f64,
    pub(crate) littleEndian: bool,
    pub(crate) isGzip: bool,
    pub(crate) bytesPerVoxel: usize,
    pub(crate) totalVoxels3D: usize,
    pub(crate) sliceSizeXY: usize,
    pub(crate) volumeBytes: usize,
    #[serde(default = "positive_qfac")]
    pub(crate) qfac: f64,
    pub(crate) qform_code: i32,
    pub(crate) sform_code: i32,
    pub(crate) quatern_b: f64,
    pub(crate) quatern_c: f64,
    pub(crate) quatern_d: f64,
    pub(crate) qoffset_x: f64,
    pub(crate) qoffset_y: f64,
    pub(crate) qoffset_z: f64,
    pub(crate) srow_x: Vec<f64>,
    pub(crate) srow_y: Vec<f64>,
    pub(crate) srow_z: Vec<f64>,
    pub(crate) descrip: String,
    pub(crate) xyzt_units: i32,
    pub(crate) orientation: String,
}

#[derive(Copy, Clone)]
pub(crate) enum Axis {
    Axial,
    Coronal,
    Sagittal,
}

fn read_i16(data: &[u8], offset: usize, le: bool) -> i16 {
    let bytes: [u8; 2] = data[offset..offset + 2].try_into().unwrap();
    if le {
        i16::from_le_bytes(bytes)
    } else {
        i16::from_be_bytes(bytes)
    }
}

fn read_i32(data: &[u8], offset: usize, le: bool) -> i32 {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
    if le {
        i32::from_le_bytes(bytes)
    } else {
        i32::from_be_bytes(bytes)
    }
}

fn read_u32(data: &[u8], offset: usize, le: bool) -> u32 {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
    if le {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    }
}

fn read_f32(data: &[u8], offset: usize, le: bool) -> f32 {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into().unwrap();
    if le {
        f32::from_le_bytes(bytes)
    } else {
        f32::from_be_bytes(bytes)
    }
}

fn read_f64(data: &[u8], offset: usize, le: bool) -> f64 {
    let bytes: [u8; 8] = data[offset..offset + 8].try_into().unwrap();
    if le {
        f64::from_le_bytes(bytes)
    } else {
        f64::from_be_bytes(bytes)
    }
}

fn read_i64(data: &[u8], offset: usize, le: bool) -> i64 {
    let bytes: [u8; 8] = data[offset..offset + 8].try_into().unwrap();
    if le {
        i64::from_le_bytes(bytes)
    } else {
        i64::from_be_bytes(bytes)
    }
}

fn positive_qfac() -> f64 {
    1.0
}

fn width(datatype: i32) -> Option<usize> {
    match datatype {
        2 | 256 => Some(1),
        4 | 512 => Some(2),
        8 | 16 | 768 => Some(4),
        64 => Some(8),
        _ => None,
    }
}

impl Header {
    // Slice callers may provide their own serialized header. Recompute sizes
    // before any allocation, including the time dimension and byte stride.
    pub(crate) fn validated_frame(&self, available: usize) -> Option<usize> {
        let bytes = width(self.datatype)?;
        if bytes != self.bytesPerVoxel
            || self.bitpix != 8 * bytes as i32
            || self.nu != 1
            || self.nt == 0
            || self.nx == 0
            || self.ny == 0
            || self.nz == 0
        {
            return None;
        }
        let n = self.nx.checked_mul(self.ny)?.checked_mul(self.nz)?;
        let size = n.checked_mul(self.nt)?.checked_mul(bytes)?;
        if n != self.totalVoxels3D || self.voxOffset.checked_add(size)? > available {
            return None;
        }
        Some(n)
    }
}

fn orientation(rows: [[f64; 4]; 3]) -> Option<String> {
    if !rows.iter().flatten().all(|n| n.is_finite()) {
        return None;
    }
    let [x, y, z] = rows;
    let det = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
        + x[2] * (y[0] * z[1] - y[1] * z[0]);
    let lengths = [0, 1, 2].map(|i| x[i].hypot(y[i]).hypot(z[i]));
    if !det.is_finite() || det.abs() <= 1e-10 * lengths[0] * lengths[1] * lengths[2] {
        return None;
    }
    let mut best = -1.;
    let mut label = String::new();
    for axes in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut score = 0.;
        let mut code = String::new();
        for (i, &axis) in axes.iter().enumerate() {
            let v = rows[axis][i] / lengths[i];
            score += v.abs();
            code.push(if v < 0. { b"LPI"[axis] } else { b"RAS"[axis] } as char);
        }
        if score > best {
            best = score;
            label = code;
        }
    }
    Some(label)
}

fn quaternion_orientation(q: [f64; 6], qfac: f64) -> Option<String> {
    let [mut b, mut c, mut d, x, y, z] = q;
    let n = b * b + c * c + d * d;
    let a = if 1. - n < 1e-7 {
        let length = n.sqrt();
        b /= length;
        c /= length;
        d /= length;
        0.
    } else {
        (1. - n).sqrt()
    };
    // Orientation compares normalized columns, so spacing cancels out.
    orientation([
        [
            1. - 2. * (c * c + d * d),
            2. * (b * c - a * d),
            2. * (b * d + a * c) * qfac,
            x,
        ],
        [
            2. * (b * c + a * d),
            1. - 2. * (b * b + d * d),
            2. * (c * d - a * b) * qfac,
            y,
        ],
        [
            2. * (b * d - a * c),
            2. * (c * d + a * b),
            (1. - 2. * (b * b + c * c)) * qfac,
            z,
        ],
    ])
}

pub(crate) fn parse_header_impl(data: &[u8]) -> Option<Header> {
    if data.len() < 348 {
        return None;
    }
    let le = matches!(read_i32(data, 0, true), 348 | 540);
    let (version, v2) = match read_i32(data, 0, le) {
        348 if &data[344..348] == b"n+1\0" => (1, false),
        540 if data.len() >= 540 && &data[4..8] == b"n+2\0" => (2, true),
        _ => return None,
    };
    let dim = |i: usize| {
        if v2 {
            read_i64(data, 16 + 8 * i, le)
        } else {
            read_i16(data, 40 + 2 * i, le) as i64
        }
    };
    let ndim = dim(0);
    if !(1..=7).contains(&ndim) {
        return None;
    }
    let mut dims = [1usize; 7];
    for (k, n) in dims.iter_mut().enumerate().take(ndim as usize) {
        *n = usize::try_from(dim(k + 1)).ok()?;
        if *n == 0 || (k >= 4 && *n != 1) {
            return None;
        }
    }
    let [nx, ny, nz, nt, nu, _, _] = dims;
    let datatype = read_i16(data, if v2 { 12 } else { 70 }, le) as i32;
    let bitpix = read_i16(data, if v2 { 14 } else { 72 }, le) as i32;
    let bpv = width(datatype)?;
    if bitpix != 8 * bpv as i32 {
        return None;
    }
    let vox_offset = if v2 {
        usize::try_from(read_i64(data, 168, le)).ok()?
    } else {
        let v = read_f32(data, 108, le);
        if !v.is_finite() || v.fract() != 0. {
            return None;
        }
        v as usize
    };
    if vox_offset < if v2 { 544 } else { 352 } {
        return None;
    }
    let xy = nx.checked_mul(ny)?;
    let frame = xy.checked_mul(nz)?;
    let size = frame.checked_mul(nt)?.checked_mul(bpv)?;
    if vox_offset.checked_add(size)? as u64 > (1u64 << 53) - 1 {
        return None;
    }

    let real = |v1_pos, v2_pos| {
        if v2 {
            read_f64(data, v2_pos, le)
        } else {
            read_f32(data, v1_pos, le) as f64
        }
    };
    let spacing = |i: usize, default| {
        let v = real(76 + 4 * i, 104 + 8 * i).abs();
        if v.is_finite() && v > 0. {
            v
        } else {
            default
        }
    };
    let qfac = if real(76, 104) < 0. { -1. } else { 1. };
    let slope = real(112, 176);
    let (scl_slope, scl_inter) = if slope.is_finite() && slope != 0. {
        let inter = real(116, 184);
        if !inter.is_finite() {
            return None;
        }
        (slope, inter)
    } else {
        (1., 0.)
    };
    let qform_code = if v2 {
        read_i32(data, 344, le)
    } else {
        read_i16(data, 252, le) as i32
    };
    let sform_code = if v2 {
        read_i32(data, 348, le)
    } else {
        read_i16(data, 254, le) as i32
    };
    let q = [0, 1, 2, 3, 4, 5].map(|i| real(256 + 4 * i, 352 + 8 * i));
    let rows =
        [0, 1, 2].map(|i| [0, 1, 2, 3].map(|j| real(280 + 4 * (4 * i + j), 400 + 8 * (4 * i + j))));
    let orientation = (if sform_code > 0 {
        orientation(rows)
    } else {
        None
    })
    .or_else(|| {
        if qform_code > 0 {
            quaternion_orientation(q, qfac)
        } else {
            None
        }
    })
    .unwrap_or_else(|| "unknown".into());
    let start = if v2 { 240 } else { 148 };
    let desc = &data[start..start + 80];
    let end = desc.iter().position(|b| *b == 0).unwrap_or(desc.len());
    Some(Header {
        version,
        ndim: ndim as i32,
        nx,
        ny,
        nz,
        nt,
        nu,
        dx: spacing(1, 1.),
        dy: spacing(2, 1.),
        dz: spacing(3, 1.),
        dt: spacing(4, 0.),
        datatype,
        bitpix,
        voxOffset: vox_offset,
        scl_slope,
        scl_inter,
        littleEndian: le,
        isGzip: false,
        bytesPerVoxel: bpv,
        totalVoxels3D: frame,
        sliceSizeXY: xy,
        volumeBytes: size,
        qform_code,
        sform_code,
        qfac,
        quatern_b: q[0],
        quatern_c: q[1],
        quatern_d: q[2],
        qoffset_x: q[3],
        qoffset_y: q[4],
        qoffset_z: q[5],
        srow_x: rows[0].to_vec(),
        srow_y: rows[1].to_vec(),
        srow_z: rows[2].to_vec(),
        descrip: String::from_utf8_lossy(&desc[..end]).into_owned(),
        xyzt_units: if v2 {
            read_i32(data, 500, le)
        } else {
            data[123] as i32
        },
        orientation,
    })
}

// Callers validate the frame and scalar width once before iterating.
#[inline]
pub(crate) fn voxel_value(data: &[u8], h: &Header, idx: usize) -> f32 {
    let off = h.voxOffset + idx * h.bytesPerVoxel;
    let le = h.littleEndian;
    let value = match h.datatype {
        2 => data[off] as f64,
        256 => data[off] as i8 as f64,
        4 => read_i16(data, off, le) as f64,
        512 => read_i16(data, off, le) as u16 as f64,
        8 => read_i32(data, off, le) as f64,
        768 => read_u32(data, off, le) as f64,
        16 => read_f32(data, off, le) as f64,
        64 => read_f64(data, off, le),
        _ => unreachable!("unsupported scalar type"),
    };
    (value * h.scl_slope + h.scl_inter) as f32
}

pub(crate) fn extract_slice_impl(
    data: &[u8],
    h: &Header,
    axis: Axis,
    index: usize,
) -> Option<(Vec<f32>, usize, usize)> {
    h.validated_frame(data.len())?;
    let (nx, ny, nz) = (h.nx, h.ny, h.nz);
    let (width, height, start, column, row) = match axis {
        Axis::Axial if index < nz => (nx, ny, index * nx * ny, 1, nx),
        Axis::Coronal if index < ny => (nx, nz, index * nx, 1, nx * ny),
        Axis::Sagittal if index < nx => (ny, nz, index, nx, nx * ny),
        _ => return None,
    };
    let mut out = Vec::new();
    out.try_reserve_exact(width * height).ok()?;
    let fast = h.datatype == 16 && h.scl_slope == 1. && h.scl_inter == 0. && column == 1;
    for y in 0..height {
        let i = start + y * row;
        if fast {
            let first = h.voxOffset + i * 4;
            let bytes = &data[first..first + width * 4];
            out.extend(
                bytes
                    .chunks_exact(4)
                    .map(|v| read_f32(v, 0, h.littleEndian)),
            );
        } else {
            out.extend((0..width).map(|x| voxel_value(data, h, i + x * column)));
        }
    }
    Some((out, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_version_two_never_reads_past_the_header() {
        let mut buf = [0u8; 540];
        buf[0..4].copy_from_slice(&540i32.to_le_bytes());
        buf[4..8].copy_from_slice(b"n+2\0");
        for size in [0, 347, 348, 539, 540] {
            assert!(parse_header_impl(&buf[..size]).is_none());
        }
    }

    #[test]
    fn last_uint16_uses_exactly_two_bytes_and_zero_slope_ignores_intercept() {
        let mut buf = [0u8; 354];
        buf[0..4].copy_from_slice(&348i32.to_be_bytes());
        buf[344..348].copy_from_slice(b"n+1\0");
        for (p, v) in [(40, 3i16), (42, 1), (44, 1), (46, 1), (70, 512), (72, 16)] {
            buf[p..p + 2].copy_from_slice(&v.to_be_bytes());
        }
        buf[108..112].copy_from_slice(&352f32.to_be_bytes());
        buf[116..120].copy_from_slice(&73f32.to_be_bytes());
        buf[352..354].copy_from_slice(&65534u16.to_be_bytes());
        let h = parse_header_impl(&buf).unwrap();
        assert_eq!(h.scl_inter, 0.);
        for a in [Axis::Axial, Axis::Coronal, Axis::Sagittal] {
            assert_eq!(extract_slice_impl(&buf, &h, a, 0).unwrap().0, vec![65534.]);
            assert!(extract_slice_impl(&buf[..353], &h, a, 0).is_none());
        }
        let mut malformed = h.clone();
        malformed.nx = usize::MAX;
        assert!(extract_slice_impl(&buf, &malformed, Axis::Axial, 0).is_none());
    }
}
