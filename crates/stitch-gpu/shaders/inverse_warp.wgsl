// Carbon GPU Compute Shader: Inverse Equirectangular -> Camera Projection Warp
// Explicit 4x4 Catmull-Rom bicubic resampling in scene-linear Rgba32Float.

const PI: f32 = 3.141592653589793;
const TWO_PI: f32 = 6.283185307179586;

struct WarpUniforms {
    // World-to-camera 3x3 rotation packed as 3 vec4 columns.
    // col0.w carries lens projection mode: 0 = Rectilinear, 1 = Equidistant, 2 = Equisolid, 3 = Stereographic.
    world_to_cam_col0: vec4<f32>,
    world_to_cam_col1: vec4<f32>,
    world_to_cam_col2: vec4<f32>,

    // Full equirectangular canvas dimensions & current tile origin (including apron offset)
    pano_dims: vec2<u32>,
    tile_origin: vec2<i32>,
    tile_dims: vec2<u32>,

    // Full source sensor dimensions & uploaded sub-crop pixel origin
    src_full_dims: vec2<u32>,
    src_crop_origin: vec2<i32>,
    src_crop_dims: vec2<u32>,

    // Intrinsics: focal_px, half_minor_axis, principal_point (cx, cy) -> ends at offset 112 (16-byte aligned)
    focal_px: f32,
    r_norm: f32,
    principal_px: vec2<f32>,

    // Brown-Conrady radial [a, b, c, d] where d = 1 - (a + b + c)
    radial_abcd: vec4<f32>,
    // Tangential [p1, p2] + Vignetting [v1, v2]
    tangential_p1p2: vec2<f32>,
    vignetting_v1v2: vec2<f32>,
    // .x = v3, .yzw = linear RGB multiplier (2^ev_offset * wb_gain)
    vignetting_v3_rad: vec4<f32>,
    // Output projection: .x = mode (0=Equirect, 1=Cylindrical, 2=Rectilinear, 3=Mercator, 4=Stereographic),
    // .y = hfov_rad, .z = vfov_rad, .w = wrap_360 (1.0 or 0.0)
    out_proj_fov: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: WarpUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba32float, write>;

fn cubic_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    let w0 = -0.5 * t3 + t2 - 0.5 * t;
    let w1 =  1.5 * t3 - 2.5 * t2 + 1.0;
    let w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t;
    let w3 =  0.5 * t3 - 0.5 * t2;
    return vec4<f32>(w0, w1, w2, w3);
}

fn sample_bicubic_cropped(local_uv: vec2<f32>) -> vec4<f32> {
    let pos = local_uv - vec2<f32>(0.5, 0.5);
    let base = vec2<i32>(floor(pos));
    let frac = pos - floor(pos);

    let wx = cubic_weights(frac.x);
    let wy = cubic_weights(frac.y);
    let w_x = array<f32, 4>(wx.x, wx.y, wx.z, wx.w);
    let w_y = array<f32, 4>(wy.x, wy.y, wy.z, wy.w);

    let max_coord = vec2<i32>(u.src_crop_dims) - vec2<i32>(1, 1);
    var accum = vec4<f32>(0.0);

    for (var j: i32 = -1; j <= 2; j = j + 1) {
        let wy_j = w_y[j + 1];
        let y_clamped = clamp(base.y + j, 0, max_coord.y);
        for (var i: i32 = -1; i <= 2; i = i + 1) {
            let x_clamped = clamp(base.x + i, 0, max_coord.x);
            let texel = textureLoad(src_tex, vec2<i32>(x_clamped, y_clamped), 0);
            accum += texel * (w_x[i + 1] * wy_j);
        }
    }
    return vec4<f32>(max(accum.rgb, vec3<f32>(0.0)), clamp(accum.a, 0.0, 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.tile_dims.x || gid.y >= u.tile_dims.y) {
        return;
    }

    let out_coord = vec2<i32>(gid.xy);
    let pano_w = i32(u.pano_dims.x);
    let pano_h = i32(u.pano_dims.y);

    var gx = u.tile_origin.x + out_coord.x;
    var gy = u.tile_origin.y + out_coord.y;

    let out_mode = i32(round(u.out_proj_fov.x));
    let wrap_360 = u.out_proj_fov.w > 0.5;

    if (out_mode == 0 && wrap_360) {
        // Periodic wrap across 180-degree meridian; polar reflection across zenith/nadir aprons
        if (gy < 0) {
            gy = -gy - 1;
            gx = gx + pano_w / 2;
        } else if (gy >= pano_h) {
            gy = (2 * pano_h - 1) - gy;
            gx = gx + pano_w / 2;
        }
        gx = ((gx % pano_w) + pano_w) % pano_w;
    } else if (wrap_360) {
        gx = ((gx % pano_w) + pano_w) % pano_w;
        gy = clamp(gy, 0, pano_h - 1);
    }

    let u_norm = (f32(gx) + 0.5) / f32(pano_w);
    let v_norm = (f32(gy) + 0.5) / f32(pano_h);
    let su = u_norm - 0.5;
    let sv = v_norm - 0.5;
    let hfov = u.out_proj_fov.y;
    let vfov = u.out_proj_fov.z;

    var ray_world: vec3<f32>;
    if (out_mode == 0) {
        // Equirectangular
        let lon = su * hfov;
        let lat = sv * vfov;
        let cos_lat = cos(lat);
        ray_world = vec3<f32>(cos_lat * sin(lon), sin(lat), cos_lat * cos(lon));
    } else if (out_mode == 1) {
        // Cylindrical
        let lon = su * hfov;
        let half_v = min(vfov * 0.5, 1.48);
        let y = sv * 2.0 * tan(half_v);
        ray_world = normalize(vec3<f32>(sin(lon), y, cos(lon)));
    } else if (out_mode == 2) {
        // Rectilinear
        let half_h = min(hfov * 0.5, 1.48);
        let half_v = min(vfov * 0.5, 1.48);
        let x = su * 2.0 * tan(half_h);
        let y = sv * 2.0 * tan(half_v);
        ray_world = normalize(vec3<f32>(x, y, 1.0));
    } else if (out_mode == 3) {
        // Mercator
        let lon = su * hfov;
        let max_y = asinh(tan(min(vfov * 0.5, 1.48)));
        let lat = atan(sinh(sv * 2.0 * max_y));
        let cos_lat = cos(lat);
        ray_world = vec3<f32>(cos_lat * sin(lon), sin(lat), cos_lat * cos(lon));
    } else if (out_mode == 4) {
        // Stereographic (ultra-wide conformal)
        let max_r = tan(min(hfov * 0.25, 1.48));
        let aspect = vfov / max(hfov, 1e-5);
        let x = su * 2.0 * max_r;
        let y = sv * 2.0 * max_r * aspect;
        let r2 = x * x + y * y;
        let denom = 1.0 + r2;
        ray_world = normalize(vec3<f32>(2.0 * x / denom, 2.0 * y / denom, (1.0 - r2) / denom));
    } else if (out_mode == 5) {
        // Stereographic Down (Little Planet centered on nadir +Y)
        let max_r = tan(min(hfov * 0.25, 1.48));
        let aspect = vfov / max(hfov, 1e-5);
        let x = su * 2.0 * max_r;
        let z = -sv * 2.0 * max_r * aspect;
        let r2 = x * x + z * z;
        let denom = 1.0 + r2;
        ray_world = normalize(vec3<f32>(2.0 * x / denom, (1.0 - r2) / denom, 2.0 * z / denom));
    } else {
        // Equidistant Fisheye output
        let max_theta = min(hfov * 0.5, PI);
        let aspect = vfov / max(hfov, 1e-5);
        let px = su * 2.0 * max_theta;
        let py = sv * 2.0 * max_theta * aspect;
        let theta = length(vec2<f32>(px, py));
        if (theta > PI) {
            textureStore(dst_tex, out_coord, vec4<f32>(0.0));
            return;
        }
        let s = select(1.0, sin(theta) / theta, theta > 1e-6);
        ray_world = vec3<f32>(px * s, py * s, cos(theta));
    }

    let world_to_cam = mat3x3<f32>(
        u.world_to_cam_col0.xyz,
        u.world_to_cam_col1.xyz,
        u.world_to_cam_col2.xyz,
    );
    let ray_cam = world_to_cam * ray_world;

    let proj_mode = i32(round(u.world_to_cam_col0.w));
    var xu: f32 = 0.0;
    var yu: f32 = 0.0;

    if (proj_mode == 0) {
        // Rectilinear
        if (ray_cam.z <= 1e-5) {
            textureStore(dst_tex, out_coord, vec4<f32>(0.0));
            return;
        }
        let scale = u.focal_px / (ray_cam.z * u.r_norm);
        xu = ray_cam.x * scale;
        yu = ray_cam.y * scale;
    } else {
        let rho = length(ray_cam.xy);
        let theta = atan2(rho, ray_cam.z);
        var scale: f32 = u.focal_px / u.r_norm;
        if (proj_mode == 1) {
            // Equidistant fisheye
            if (rho > 1e-6) {
                scale = (u.focal_px * theta) / (rho * u.r_norm);
            }
        } else if (proj_mode == 2) {
            // Equisolid fisheye
            if (rho > 1e-6) {
                scale = (2.0 * u.focal_px * sin(theta * 0.5)) / (rho * u.r_norm);
            }
        } else {
            // Stereographic fisheye
            if (theta >= PI - 1e-3) {
                textureStore(dst_tex, out_coord, vec4<f32>(0.0));
                return;
            }
            if (rho > 1e-6) {
                scale = (2.0 * u.focal_px * tan(theta * 0.5)) / (rho * u.r_norm);
            }
        }
        xu = ray_cam.x * scale;
        yu = ray_cam.y * scale;
    }

    let r2 = xu * xu + yu * yu;
    let r = sqrt(r2);
    // Guard against Brown-Conrady polynomial fold-back outside the physical sensor circle
    let r_max = length(vec2<f32>(u.src_full_dims) * 0.5) / u.r_norm * 1.18;
    if (r > r_max) {
        textureStore(dst_tex, out_coord, vec4<f32>(0.0));
        return;
    }
    let radial = ((u.radial_abcd.x * r + u.radial_abcd.y) * r + u.radial_abcd.z) * r + u.radial_abcd.w;
    if (radial <= 0.1) {
        textureStore(dst_tex, out_coord, vec4<f32>(0.0));
        return;
    }

    let p1 = u.tangential_p1p2.x;
    let p2 = u.tangential_p1p2.y;
    let xd = xu * radial + (2.0 * p1 * xu * yu + p2 * (r2 + 2.0 * xu * xu));
    let yd = yu * radial + (p1 * (r2 + 2.0 * yu * yu) + 2.0 * p2 * xu * yu);

    let sensor_uv = u.principal_px + vec2<f32>(xd, yd) * u.r_norm;

    let full_f = vec2<f32>(u.src_full_dims);
    if (sensor_uv.x < 0.5 || sensor_uv.y < 0.5 || sensor_uv.x > full_f.x - 0.5 || sensor_uv.y > full_f.y - 0.5) {
        textureStore(dst_tex, out_coord, vec4<f32>(0.0));
        return;
    }

    let local_uv = sensor_uv - vec2<f32>(u.src_crop_origin);
    let crop_f = vec2<f32>(u.src_crop_dims);
    if (local_uv.x < 0.0 || local_uv.y < 0.0 || local_uv.x > crop_f.x || local_uv.y > crop_f.y) {
        textureStore(dst_tex, out_coord, vec4<f32>(0.0));
        return;
    }

    let color = sample_bicubic_cropped(local_uv);

    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let vig_gain = max(
        1.0 + u.vignetting_v1v2.x * r2 + u.vignetting_v1v2.y * r4 + u.vignetting_v3_rad.x * r6,
        0.15,
    );
    let rad_scale = u.vignetting_v3_rad.yzw / vig_gain;

    textureStore(dst_tex, out_coord, vec4<f32>(color.rgb * rad_scale, 1.0));
}
