// Carbon GPU Compute Shader: Multi-Band Laplacian Pyramid Blending
// Scene-linear Rgba32Float with coverage-normalized downsampling and bright-source pinning.

struct LevelUniforms {
    fine_dims: vec2<u32>,
    coarse_dims: vec2<u32>,
    // .x = bright_source_start, .y = bright_source_full, .z = level_index, .w = is_top_coarsest_level
    radiometry_params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: LevelUniforms;

const KERNEL_5: array<f32, 5> = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);

fn scene_luma(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

fn clamp_reflect(idx: i32, limit: i32) -> i32 {
    if (idx < 0) {
        return min(-idx, limit - 1);
    }
    if (idx >= limit) {
        return max(2 * limit - 2 - idx, 0);
    }
    return idx;
}

// ============================================================================
// PASS 1: Coverage-Normalized Gaussian Downsample
// ============================================================================
@group(1) @binding(0) var fine_img_in: texture_2d<f32>;
@group(1) @binding(1) var fine_mask_in: texture_2d<f32>;
@group(1) @binding(2) var coarse_img_out: texture_storage_2d<rgba32float, write>;
@group(1) @binding(3) var coarse_mask_out: texture_storage_2d<r32float, write>;

@compute @workgroup_size(16, 16, 1)
fn downsample_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.coarse_dims.x || gid.y >= u.coarse_dims.y) {
        return;
    }

    let fw = i32(u.fine_dims.x);
    let fh = i32(u.fine_dims.y);
    let center = vec2<i32>(gid.xy) * 2;

    var rgb_accum = vec3<f32>(0.0);
    var cov_weight_sum: f32 = 0.0;
    var mask_accum: f32 = 0.0;

    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let wy = KERNEL_5[dy + 2];
        let sy = clamp_reflect(center.y + dy, fh);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let w = KERNEL_5[dx + 2] * wy;
            let sx = clamp_reflect(center.x + dx, fw);
            let coord = vec2<i32>(sx, sy);

            let img_texel = textureLoad(fine_img_in, coord, 0);
            let mask_val = textureLoad(fine_mask_in, coord, 0).r;

            let valid_w = w * img_texel.a;
            rgb_accum += img_texel.rgb * valid_w;
            cov_weight_sum += valid_w;
            mask_accum += mask_val * w;
        }
    }

    let out_coord = vec2<i32>(gid.xy);
    let out_rgb = select(vec3<f32>(0.0), rgb_accum / cov_weight_sum, cov_weight_sum > 1e-6);
    let out_cov = select(0.0, 1.0, cov_weight_sum > 1e-4);

    textureStore(coarse_img_out, out_coord, vec4<f32>(out_rgb, out_cov));
    textureStore(coarse_mask_out, out_coord, vec4<f32>(mask_accum, 0.0, 0.0, 1.0));
}

fn upsample_coarse_rgb(coarse_tex: texture_2d<f32>, fc: vec2<i32>, cw: i32, ch: i32) -> vec4<f32> {
    let pos = (vec2<f32>(fc) + vec2<f32>(0.5)) * 0.5 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pos));
    let f = pos - floor(pos);

    let x0 = clamp(base.x, 0, cw - 1);
    let x1 = clamp(base.x + 1, 0, cw - 1);
    let y0 = clamp(base.y, 0, ch - 1);
    let y1 = clamp(base.y + 1, 0, ch - 1);

    let c00 = textureLoad(coarse_tex, vec2<i32>(x0, y0), 0);
    let c10 = textureLoad(coarse_tex, vec2<i32>(x1, y0), 0);
    let c01 = textureLoad(coarse_tex, vec2<i32>(x0, y1), 0);
    let c11 = textureLoad(coarse_tex, vec2<i32>(x1, y1), 0);

    let w00 = (1.0 - f.x) * (1.0 - f.y) * c00.a;
    let w10 = f.x * (1.0 - f.y) * c10.a;
    let w01 = (1.0 - f.x) * f.y * c01.a;
    let w11 = f.x * f.y * c11.a;
    let w_sum = w00 + w10 + w01 + w11;

    if (w_sum <= 1e-6) {
        return vec4<f32>(0.0);
    }
    let rgb = (c00.rgb * w00 + c10.rgb * w10 + c01.rgb * w01 + c11.rgb * w11) / w_sum;
    return vec4<f32>(rgb, 1.0);
}

// ============================================================================
// PASS 2: Weighted Band Accumulation (Scene-Linear + Bright-Source Pinning)
// ============================================================================
@group(1) @binding(0) var curr_gauss_img: texture_2d<f32>;
@group(1) @binding(1) var next_coarse_img: texture_2d<f32>;
@group(1) @binding(2) var curr_gauss_mask: texture_2d<f32>;
@group(1) @binding(3) var level0_hard_mask_coarse: texture_2d<f32>;
@group(1) @binding(4) var accum_band_in: texture_2d<f32>;
@group(1) @binding(5) var accum_band_out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16, 1)
fn accumulate_band(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.fine_dims.x || gid.y >= u.fine_dims.y) {
        return;
    }

    let fc = vec2<i32>(gid.xy);
    let g_curr = textureLoad(curr_gauss_img, fc, 0);
    let prev_accum = textureLoad(accum_band_in, fc, 0);

    if (g_curr.a <= 1e-5) {
        textureStore(accum_band_out, fc, prev_accum);
        return;
    }

    let soft_w = textureLoad(curr_gauss_mask, fc, 0).r;
    let hard_w = textureLoad(level0_hard_mask_coarse, fc, 0).r;

    let lum = scene_luma(g_curr.rgb);
    let bright_start = u.radiometry_params.x;
    let bright_full = max(u.radiometry_params.y, bright_start + 1e-3);
    let pin_t = clamp((lum - bright_start) / (bright_full - bright_start), 0.0, 1.0);
    let w_eff = mix(soft_w, hard_w, pin_t) * g_curr.a;

    var band_rgb: vec3<f32>;
    if (u.radiometry_params.w > 0.5) {
        band_rgb = g_curr.rgb;
    } else {
        let cw = i32(u.coarse_dims.x);
        let ch = i32(u.coarse_dims.y);
        let g_up = upsample_coarse_rgb(next_coarse_img, fc, cw, ch);
        band_rgb = select(vec3<f32>(0.0), g_curr.rgb - g_up.rgb, g_up.a > 1e-5);
    }

    let next_accum = vec4<f32>(
        prev_accum.rgb + band_rgb * w_eff,
        prev_accum.a + w_eff,
    );
    textureStore(accum_band_out, fc, next_accum);
}

// ============================================================================
// PASS 3: Upward Pyramid Collapse & Partition-of-Unity Normalization
// ============================================================================
@group(1) @binding(0) var band_accum_tex: texture_2d<f32>;
@group(1) @binding(1) var coarser_reconstructed_tex: texture_2d<f32>;
@group(1) @binding(2) var collapsed_out: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16, 1)
fn collapse_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.fine_dims.x || gid.y >= u.fine_dims.y) {
        return;
    }

    let fc = vec2<i32>(gid.xy);
    let band_raw = textureLoad(band_accum_tex, fc, 0);

    let norm_band = select(vec3<f32>(0.0), band_raw.rgb / band_raw.a, band_raw.a > 1e-6);
    let valid_cov = select(0.0, 1.0, band_raw.a > 1e-6);

    if (u.radiometry_params.w > 0.5) {
        textureStore(collapsed_out, fc, vec4<f32>(max(norm_band, vec3<f32>(0.0)), valid_cov));
        return;
    }

    let cw = i32(u.coarse_dims.x);
    let ch = i32(u.coarse_dims.y);
    let coarse_up = upsample_coarse_rgb(coarser_reconstructed_tex, fc, cw, ch);

    var reconstructed = coarse_up.rgb + norm_band;
    if (u.radiometry_params.z < 0.5) {
        if (valid_cov < 0.5) {
            textureStore(collapsed_out, fc, vec4<f32>(0.0));
            return;
        }
        reconstructed = max(reconstructed, vec3<f32>(0.0));
    }

    let final_cov = max(valid_cov, coarse_up.a);
    textureStore(collapsed_out, fc, vec4<f32>(reconstructed, final_cov));
}
