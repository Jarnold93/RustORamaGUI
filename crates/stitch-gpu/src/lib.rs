//! Carbon wgpu compute pipeline for inverse spherical warping and multi-band Laplacian pyramid blending.

pub mod context;
pub mod pyramid;
pub mod tonemap;
pub mod warp;

pub use context::{GpuCapabilities, GpuContext};
pub use pyramid::{PyramidBlendParams, TilePyramidBlender};
pub use tonemap::GpuTonemapper;
pub use warp::{InverseWarpPipeline, WarpUniformsGpu};

#[cfg(test)]
mod tests {
    use super::*;
    use stitch_core::model::{CameraIntrinsics, ImagePose};

    #[test]
    fn test_gpu_inverse_warp_and_pyramid_blend_smoke() {
        let ctx = GpuContext::new_blocking().expect("GPU context init failed");
        let warp = InverseWarpPipeline::new(&ctx.device);

        // 1. Warp a uniform [0.5, 0.25, 0.75, 1.0] source image at identity pose
        let intrinsics = CameraIntrinsics::rectilinear(128, 128, 128.0);
        let pose = ImagePose::default();
        let src = vec![[0.5_f32, 0.25, 0.75, 1.0]; 128 * 128];

        let uniforms = WarpUniformsGpu::from_view(
            &intrinsics,
            &pose,
            [256, 128],
            [96, 32],
            [64, 64],
            [0, 0],
            [128, 128],
        );
        let warped = warp.warp_tile_blocking(&ctx.device, &ctx.queue, &uniforms, &src);
        assert_eq!(warped.len(), 64 * 64);

        // Center pixel of tile (32, 32) corresponds to pano (128, 64) -> lon=0, lat=0 -> ray (0,0,1) -> center of src!
        let center = warped[32 * 64 + 32];
        assert!((center[0] - 0.5).abs() < 1e-3, "center={center:?}");
        assert!((center[1] - 0.25).abs() < 1e-3, "center={center:?}");
        assert!((center[2] - 0.75).abs() < 1e-3, "center={center:?}");
        assert!((center[3] - 1.0).abs() < 1e-3, "center={center:?}");

        // 2. Pyramid blend two overlapping constant tiles with a vertical seam split
        let params = PyramidBlendParams {
            inner_tile_size: 64,
            num_levels: 3, // apron = 8, padded = 80
            bright_source_start: 16.0,
            bright_source_full: 64.0,
        };
        let blender = TilePyramidBlender::new(&ctx.device, params.clone(), ctx.supports_clear_texture);
        let padded = params.padded_tile_size() as usize;
        let img_a = vec![[0.4_f32, 0.4, 0.4, 1.0]; padded * padded];
        let img_b = vec![[0.8_f32, 0.8, 0.8, 1.0]; padded * padded];
        let mut mask_a = vec![0.0_f32; padded * padded];
        let mut mask_b = vec![0.0_f32; padded * padded];
        for y in 0..padded {
            for x in 0..padded {
                if x < padded / 2 {
                    mask_a[y * padded + x] = 1.0;
                } else {
                    mask_b[y * padded + x] = 1.0;
                }
            }
        }

        let blended = blender.blend_padded_tile_blocking(
            &ctx.device,
            &ctx.queue,
            &[(&img_a, &mask_a), (&img_b, &mask_b)],
        );
        assert_eq!(blended.len(), 64 * 64);
        // Far left should be ~0.4, far right ~0.8, seam center ~0.6 (smooth multi-band transition!)
        let left = blended[32 * 64 + 2][0];
        let mid = blended[32 * 64 + 32][0];
        let right = blended[32 * 64 + 61][0];
        assert!(left < 0.5 && left > 0.35, "left={left}");
        assert!(mid > 0.5 && mid < 0.7, "mid={mid}");
        assert!(right > 0.7 && right < 0.85, "right={right}");
    }

    #[test]
    fn test_gpu_tonemapper_gamuts_and_false_color() {
        let ctx = GpuContext::new_blocking().expect("GPU context init failed");
        let mut tm = GpuTonemapper::new(ctx.device, ctx.queue);
        let pixels = vec![[0.214_f32, 0.214, 0.214, 1.0]; 64 * 32];
        let srgb = tm.tonemap_blocking(64, 32, &pixels, 1, 0.0, 0, 0, 0);
        let lin = tm.tonemap_blocking(64, 32, &pixels, 1, 0.0, 0, 2, 0);
        let fc = tm.tonemap_blocking(64, 32, &pixels, 1, 0.0, 0, 0, 1);
        assert_eq!(srgb.len(), 64 * 32 * 4);
        // 0.214 linear -> ~0.50 sRGB (~127) vs ~55 in raw linear (gamma 1.0)
        assert!(srgb[0] > 115 && srgb[0] < 140, "srgb={}", srgb[0]);
        assert!(lin[0] > 45 && lin[0] < 65, "lin={}", lin[0]);
        // False-color EV heatmap should produce saturated non-gray color
        assert!(fc[0] != fc[1] || fc[1] != fc[2], "expected chromatic false-color");
    }
}
