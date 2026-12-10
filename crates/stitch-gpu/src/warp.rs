//! wgpu Compute Pipeline for inverse equirectangular-to-camera warping in Rgba32Float.

use bytemuck::{Pod, Zeroable};
use stitch_core::model::{CameraIntrinsics, ImagePose, LensProjection, OutputProjection};
use std::sync::mpsc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WarpUniformsGpu {
    /// World-to-camera col 0; `.3` stores projection mode (0..3).
    pub world_to_cam_col0: [f32; 4],
    pub world_to_cam_col1: [f32; 4],
    pub world_to_cam_col2: [f32; 4],

    pub pano_dims: [u32; 2],
    pub tile_origin: [i32; 2],
    pub tile_dims: [u32; 2],

    pub src_full_dims: [u32; 2],
    pub src_crop_origin: [i32; 2],
    pub src_crop_dims: [u32; 2],

    pub focal_px: f32,
    pub r_norm: f32,
    pub principal_px: [f32; 2],

    // Offset 112 (16-byte aligned in WGSL uniform layout)
    pub radial_abcd: [f32; 4],
    pub tangential_p1p2: [f32; 2],
    pub vignetting_v1v2: [f32; 2],
    pub vignetting_v3_rad: [f32; 4],
    /// `.0` = output projection mode (0..4), `.1` = hfov_rad, `.2` = vfov_rad, `.3` = wrap_360.
    pub out_proj_fov: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<WarpUniformsGpu>() == 176);

impl WarpUniformsGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn from_view(
        intrinsics: &CameraIntrinsics,
        pose: &ImagePose,
        pano_dims: [u32; 2],
        tile_origin: [i32; 2],
        tile_dims: [u32; 2],
        src_crop_origin: [i32; 2],
        src_crop_dims: [u32; 2],
    ) -> Self {
        Self::from_view_projected(
            intrinsics,
            pose,
            OutputProjection::Equirectangular,
            [360.0, 180.0],
            pano_dims,
            tile_origin,
            tile_dims,
            src_crop_origin,
            src_crop_dims,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_view_projected(
        intrinsics: &CameraIntrinsics,
        pose: &ImagePose,
        out_proj: OutputProjection,
        fov_deg: [f64; 2],
        pano_dims: [u32; 2],
        tile_origin: [i32; 2],
        tile_dims: [u32; 2],
        src_crop_origin: [i32; 2],
        src_crop_dims: [u32; 2],
    ) -> Self {
        let r_mat = pose.world_to_cam_matrix();
        let pp = intrinsics.principal_point();
        let [a, b, c] = intrinsics.radial_abc;
        let d = 1.0 - (a + b + c);
        let ev_gain = 2.0_f64.powf(pose.exposure_ev_offset);
        let proj_mode = match intrinsics.projection {
            LensProjection::Rectilinear => 0.0_f32,
            LensProjection::EquidistantFisheye => 1.0_f32,
            LensProjection::EquisolidFisheye => 2.0_f32,
            LensProjection::StereographicFisheye => 3.0_f32,
        };
        let wrap_360 = if (fov_deg[0] - 360.0).abs() < 1.0 { 1.0_f32 } else { 0.0_f32 };

        Self {
            world_to_cam_col0: [
                r_mat[(0, 0)] as f32,
                r_mat[(1, 0)] as f32,
                r_mat[(2, 0)] as f32,
                proj_mode,
            ],
            world_to_cam_col1: [
                r_mat[(0, 1)] as f32,
                r_mat[(1, 1)] as f32,
                r_mat[(2, 1)] as f32,
                0.0,
            ],
            world_to_cam_col2: [
                r_mat[(0, 2)] as f32,
                r_mat[(1, 2)] as f32,
                r_mat[(2, 2)] as f32,
                0.0,
            ],
            pano_dims,
            tile_origin,
            tile_dims,
            src_full_dims: intrinsics.dimensions,
            src_crop_origin,
            src_crop_dims,
            focal_px: intrinsics.focal_px as f32,
            r_norm: intrinsics.half_minor_axis() as f32,
            principal_px: [pp.x as f32, pp.y as f32],
            radial_abcd: [a as f32, b as f32, c as f32, d as f32],
            tangential_p1p2: [
                intrinsics.tangential_p1p2[0] as f32,
                intrinsics.tangential_p1p2[1] as f32,
            ],
            vignetting_v1v2: [
                intrinsics.vignetting[0] as f32,
                intrinsics.vignetting[1] as f32,
            ],
            vignetting_v3_rad: [
                intrinsics.vignetting[2] as f32,
                (ev_gain * pose.wb_gain_rgb[0]) as f32,
                (ev_gain * pose.wb_gain_rgb[1]) as f32,
                (ev_gain * pose.wb_gain_rgb[2]) as f32,
            ],
            out_proj_fov: [
                out_proj.gpu_mode_id(),
                fov_deg[0].to_radians() as f32,
                fov_deg[1].to_radians() as f32,
                wrap_360,
            ],
        }
    }
}

pub struct InverseWarpPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl InverseWarpPipeline {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inverse_warp_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/inverse_warp.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inverse_warp_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<WarpUniformsGpu>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inverse_warp_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("inverse_warp_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }

    pub fn warp_tile_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &WarpUniformsGpu,
        src_crop_rgba32f: &[[f32; 4]],
    ) -> Vec<[f32; 4]> {
        let [src_w, src_h] = uniforms.src_crop_dims;
        let [dst_w, dst_h] = uniforms.tile_dims;
        assert_eq!(src_crop_rgba32f.len(), (src_w * src_h) as usize);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("warp_uniform_buf"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let src_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("src_crop_rgba32f"),
            size: wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(src_crop_rgba32f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(src_w * 16),
                rows_per_image: Some(src_h),
            },
            wgpu::Extent3d {
                width: src_w,
                height: src_h,
                depth_or_array_layers: 1,
            },
        );

        let dst_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dst_tile_rgba32f"),
            size: wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("warp_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &src_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &dst_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
            ],
        });

        let unpadded_row_bytes = dst_w * 16;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row_bytes = unpadded_row_bytes.div_ceil(align) * align;
        let readback_size = (padded_row_bytes * dst_h) as u64;

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_readback_staging"),
            size: readback_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("warp_encoder"),
        });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inverse_warp_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(dst_w.div_ceil(16), dst_h.div_ceil(16), 1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &dst_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: Some(dst_h),
                },
            },
            wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 1,
            },
        );

        let submission_idx = queue.submit(std::iter::once(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(submission_idx));
        rx.recv()
            .expect("GPU callback channel dropped")
            .expect("Failed to map staging buffer");

        let mapped = slice.get_mapped_range();
        let mut out_pixels = Vec::with_capacity((dst_w * dst_h) as usize);
        for row in 0..dst_h as usize {
            let start = row * (padded_row_bytes as usize);
            let end = start + (unpadded_row_bytes as usize);
            let row_pixels: &[[f32; 4]] = bytemuck::cast_slice(&mapped[start..end]);
            out_pixels.extend_from_slice(row_pixels);
        }
        drop(mapped);
        staging_buf.unmap();

        out_pixels
    }
}
