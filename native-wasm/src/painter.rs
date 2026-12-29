//! Reusable scratch space shared with the webview. The JS side copies a
//! bounded block in and reads the packed pixels back synchronously. No view
//! is retained across WASM growth, and no voxel buffer is transferred.
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct PixelPainter {
    input: Vec<f32>,
    output: Vec<u32>,
    palette: [u32; 256],
}

#[wasm_bindgen]
impl PixelPainter {
    #[wasm_bindgen(constructor)]
    pub fn new(capacity: usize) -> Self {
        let size = capacity.min(262144);
        Self {
            input: vec![0.; size],
            output: vec![0; size],
            palette: [0; 256],
        }
    }

    pub fn input_ptr(&mut self) -> *mut f32 {
        self.input.as_mut_ptr()
    }

    pub fn output_ptr(&self) -> *const u32 {
        self.output.as_ptr()
    }

    pub fn palette_ptr(&mut self) -> *mut u32 {
        self.palette.as_mut_ptr()
    }

    pub fn paint(&mut self, len: usize, lo: f64, width: f64, min: f64, span: f64, gray: bool) {
        let n = len.min(self.input.len());
        let inp = &self.input[..n];
        let out = &mut self.output[..n];
        let lut = &self.palette;
        let mut i = 0;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let convert = |v: v128| {
                let norm = f64x2_div(f64x2_sub(v, f64x2_splat(min)), f64x2_splat(span));
                let t = f64x2_div(f64x2_sub(norm, f64x2_splat(lo)), f64x2_splat(width));
                let bytes = f64x2_add(f64x2_mul(t, f64x2_splat(255.)), f64x2_splat(0.5));
                u32x4_trunc_sat_f64x2_zero(bytes)
            };
            while i + 4 <= n {
                let a = convert(f64x2(inp[i] as f64, inp[i + 1] as f64));
                let b = convert(f64x2(inp[i + 2] as f64, inp[i + 3] as f64));
                let q = u32x4_min(i32x4_shuffle::<0, 1, 4, 5>(a, b), u32x4_splat(255));
                if gray {
                    let rgb = u32x4_mul(q, u32x4_splat(0x10101));
                    let rgba = v128_or(rgb, u32x4_splat(0xff000000));
                    // The loop guard ensures four consecutive writable u32s.
                    unsafe { v128_store(out.as_mut_ptr().add(i).cast(), rgba) };
                } else {
                    out[i] = lut[u32x4_extract_lane::<0>(q) as u8 as usize];
                    out[i + 1] = lut[u32x4_extract_lane::<1>(q) as u8 as usize];
                    out[i + 2] = lut[u32x4_extract_lane::<2>(q) as u8 as usize];
                    out[i + 3] = lut[u32x4_extract_lane::<3>(q) as u8 as usize];
                }
                i += 4;
            }
        }
        while i < n {
            let norm = (inp[i] as f64 - min) / span;
            let value = (((norm - lo) / width) * 255. + 0.5) as u8;
            out[i] = if gray {
                0xff000000 | (value as u32) * 0x10101
            } else {
                lut[value as usize]
            };
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PixelPainter;

    #[test]
    fn bounds_and_tail() {
        let mut p = PixelPainter::new(5);
        p.input.copy_from_slice(&[-2., 0., 0.5, 1., f32::NAN]);
        p.paint(usize::MAX, 0., 1., 0., 1., true);
        assert_eq!(
            p.output,
            [0xff000000, 0xff000000, 0xff808080, 0xffffffff, 0xff000000]
        );
        p.palette[128] = 0xff123456;
        p.paint(3, 0., 1., 0., 1., false);
        assert_eq!(p.output, [0, 0, 0xff123456, 0xffffffff, 0xff000000]);
    }

    #[test]
    fn capacity_is_bounded() {
        let mut zero = PixelPainter::new(0);
        zero.paint(42, 0., 1., 0., 1., true);
        assert!(zero.output.is_empty());
        let max = PixelPainter::new(usize::MAX);
        assert_eq!(max.input.len(), 256 * 1024);
        assert_eq!(max.input.len(), max.output.len());
    }
}
