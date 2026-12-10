//! GPU compute shader viewport tonemapper, Scene->Display gamut converter, and HDR False-Color / Zebra overlay.
//!
//! Caches the 32-bit linear `RGBA32Float` source buffer on the GPU so EV scrubbing, gamut switching,
//! and HDR false-color inspection run in <1-2 ms even at 8K without stalling the UI thread.

use bytemuck::{Pod, Zeroable};

const TONEMAP_WGSL: &str = r#"
struct TonemapUniforms {
    width: u32,
    height: u32,
    exposure_scale: f32,
    scene_gamut: u32,   // 0=LinearSrgb, 1=AcesCg, 2=Rec2020
    display_gamut: u32, // 0=Srgb, 1=DisplayP3, 2=Linear, 3=AcesFilmic, 4=Reinhard
    overlay_mode: u32,  // 0=None, 1=FalseColorHDR, 2=ClippingZebra
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: TonemapUniforms;
@group(0) @binding(1) var<storage, read> src_linear: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_rgba8: array<u32>;

fn srgb_oetf(v: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0);
    if (x <= 0.0031308) {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn aces_filmic(x: f32) -> f32 {
    let v = max(x, 0.0);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), 0.0, 1.0);
}

fn scene_to_lin_srgb(rgb: vec3<f32>, sg: u32) -> vec3<f32> {
    if (sg == 1u) {
        // ACEScg (AP1) -> Linear sRGB (D65)
        return vec3<f32>(
             1.7050509 * rgb.x - 0.6217921 * rgb.y - 0.0832588 * rgb.z,
            -0.1302564 * rgb.x + 1.1408047 * rgb.y - 0.0105483 * rgb.z,
            -0.0240033 * rgb.x - 0.1289690 * rgb.y + 1.1529723 * rgb.z
        );
    } else if (sg == 2u) {
        // Rec.2020 -> Linear sRGB (D65)
        return vec3<f32>(
             1.6604910 * rgb.x - 0.5876411 * rgb.y - 0.0728499 * rgb.z,
            -0.1245505 * rgb.x + 1.1328999 * rgb.y - 0.0083494 * rgb.z,
            -0.0181508 * rgb.x - 0.1005789 * rgb.y + 1.1187297 * rgb.z
        );
    }
    return rgb;
}

fn lin_srgb_to_p3(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.8224621 * rgb.x + 0.1775380 * rgb.y + 0.0000000 * rgb.z,
        0.0331941 * rgb.x + 0.9668058 * rgb.y + 0.0000000 * rgb.z,
        0.0170827 * rgb.x + 0.0723974 * rgb.y + 0.9105199 * rgb.z
    );
}

fn false_color_ev(luma: f32) -> vec3<f32> {
    if (luma <= 1e-5) {
        return vec3<f32>(0.06, 0.0, 0.14); // Deep black / empty
    }
    let ev = log2(luma);
    if (ev < -5.0) { return vec3<f32>(0.12, 0.10, 0.55); }
    if (ev < -3.0) { return vec3<f32>(0.08, 0.45, 0.88); }
    if (ev < -1.0) { return vec3<f32>(0.12, 0.78, 0.52); }
    if (ev <  0.0) { return vec3<f32>(0.55, 0.85, 0.25); }
    if (ev <  2.0) { return vec3<f32>(0.95, 0.82, 0.14); }
    if (ev <  4.0) { return vec3<f32>(0.98, 0.48, 0.08); }
    if (ev <  8.0) { return vec3<f32>(0.96, 0.14, 0.14); }
    return vec3<f32>(1.0, 0.20, 0.92); // Unclipped HDR sun peak (> +8 EV / 256 lin)
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let p = src_linear[idx];
    let lin_in = max(p.xyz, vec3<f32>(0.0)) * u.exposure_scale;
    let lin_srgb = scene_to_lin_srgb(lin_in, u.scene_gamut);

    var out_rgb: vec3<f32>;
    if (u.overlay_mode == 1u) {
        let luma = 0.2126 * lin_srgb.x + 0.7152 * lin_srgb.y + 0.0722 * lin_srgb.z;
        out_rgb = false_color_ev(luma);
    } else {
        if (u.display_gamut == 0u) {
            out_rgb = vec3<f32>(srgb_oetf(lin_srgb.x), srgb_oetf(lin_srgb.y), srgb_oetf(lin_srgb.z));
        } else if (u.display_gamut == 1u) {
            let p3 = lin_srgb_to_p3(lin_srgb);
            out_rgb = vec3<f32>(srgb_oetf(p3.x), srgb_oetf(p3.y), srgb_oetf(p3.z));
        } else if (u.display_gamut == 2u) {
            out_rgb = clamp(lin_srgb, vec3<f32>(0.0), vec3<f32>(1.0));
        } else if (u.display_gamut == 3u) {
            out_rgb = vec3<f32>(
                srgb_oetf(aces_filmic(lin_srgb.x)),
                srgb_oetf(aces_filmic(lin_srgb.y)),
                srgb_oetf(aces_filmic(lin_srgb.z))
            );
        } else {
            let r = max(lin_srgb, vec3<f32>(0.0));
            let tm = r / (vec3<f32>(1.0) + r);
            out_rgb = vec3<f32>(srgb_oetf(tm.x), srgb_oetf(tm.y), srgb_oetf(tm.z));
        }

        if (u.overlay_mode == 2u) {
            let max_c = max(lin_srgb.x, max(lin_srgb.y, lin_srgb.z));
            let stripe = ((gid.x + gid.y) / 6u) % 2u == 0u;
            if (max_c > 16.0 && stripe) {
                // High-energy HDR sun disk (> +4 EV)
                out_rgb = vec3<f32>(1.0, 0.15, 0.92);
            } else if (max_c > 1.0 && stripe) {
                // Above SDR display white (> 1.0 linear)
                out_rgb = vec3<f32>(1.0, 0.25, 0.15);
            } else if (p.w <= 0.01 && stripe) {
                // Empty / uncovered pixel
                out_rgb = vec3<f32>(0.10, 0.45, 0.95);
            }
        }
    }

    let r8 = u32(round(clamp(out_rgb.x, 0.0, 1.0) * 255.0));
    let g8 = u32(round(clamp(out_rgb.y, 0.0, 1.0) * 255.0));
    let b8 = u32(round(clamp(out_rgb.z, 0.0, 1.0) * 255.0));
    dst_rgba8[idx] = r8 | (g8 << 8u) | (b8 << 16u) | (255u << 24u);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TonemapUniforms {
    width: u32,
    height: u32,
    exposure_scale: f32,
    scene_gamut: u32,
    display_gamut: u32,
    overlay_mode: u32,
    _pad0: u32,
    _pad1: u32,
}

/// GPU-accelerated 32-bit linear -> RGBA8 tonemapper & gamut converter.
/// Caches the source linear buffer on VRAM so EV/gamut/overlay changes require zero source re-upload.
pub struct GpuTonemapper {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    src_buf: Option<wgpu::Buffer>,
    dst_buf: Option<wgpu::Buffer>,
    readback_buf: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
    cached_dims: (u32, u32),
    cached_generation: u64,
}

impl GpuTonemapper {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rustorama_gpu_tonemap"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tonemap_compute"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap_uniforms"),
            size: std::mem::size_of::<TonemapUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            pipeline,
            bgl,
            uniform_buf,
            src_buf: None,
            dst_buf: None,
            readback_buf: None,
            bind_group: None,
            cached_dims: (0, 0),
            cached_generation: 0,
        }
    }

    /// Runs GPU tonemapping + gamut transform + optional HDR False-Color/Zebra overlay.
    /// Only uploads `pixels` to VRAM when `(width, height, generation)` changes.
    pub fn tonemap_blocking(
        &mut self,
        width: u32,
        height: u32,
        pixels: &[[f32; 4]],
        generation: u64,
        exposure_ev: f32,
        scene_gamut: u32,
        display_gamut: u32,
        overlay_mode: u32,
    ) -> Vec<u8> {
        let n = (width as usize) * (height as usize);
        if n == 0 || pixels.len() < n {
            return Vec::new();
        }
        let src_bytes = (n * 16) as u64;
        let dst_bytes = (n * 4) as u64;

        let dims_changed = self.cached_dims != (width, height) || self.src_buf.is_none();
        if dims_changed {
            let src_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tonemap_src"),
                size: src_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tonemap_dst"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tonemap_readback"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tonemap_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            self.src_buf = Some(src_buf);
            self.dst_buf = Some(dst_buf);
            self.readback_buf = Some(readback_buf);
            self.bind_group = Some(bg);
            self.cached_dims = (width, height);
            self.cached_generation = 0;
        }

        if self.cached_generation != generation {
            if let Some(ref src_buf) = self.src_buf {
                self.queue
                    .write_buffer(src_buf, 0, bytemuck::cast_slice(&pixels[..n]));
                self.cached_generation = generation;
            }
        }

        let u = TonemapUniforms {
            width,
            height,
            exposure_scale: 2.0_f32.powf(exposure_ev),
            scene_gamut,
            display_gamut,
            overlay_mode,
            _pad0: 0,
            _pad1: 0,
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tonemap_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tonemap_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(
            self.dst_buf.as_ref().unwrap(),
            0,
            self.readback_buf.as_ref().unwrap(),
            0,
            dst_bytes,
        );
        self.queue.submit(Some(enc.finish()));

        let rb = self.readback_buf.as_ref().unwrap();
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let _ = rx.recv();
        let out = slice.get_mapped_range().to_vec();
        rb.unmap();
        out
    }
}
