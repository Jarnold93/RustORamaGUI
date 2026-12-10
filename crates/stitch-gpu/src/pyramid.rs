//! Pre-allocated wgpu Tile Pyramid Blender for zero-thrash multi-band HDR blending.

use bytemuck::{Pod, Zeroable};
use std::sync::mpsc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LevelUniformsGpu {
    pub fine_dims: [u32; 2],
    pub coarse_dims: [u32; 2],
    pub radiometry_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LevelUniformsGpu>() == 32);

#[derive(Debug, Clone)]
pub struct PyramidBlendParams {
    /// Inner unpadded output tile width/height (e.g. 2048).
    pub inner_tile_size: u32,
    /// Number of pyramid levels (e.g. 6 -> apron = 64 px).
    pub num_levels: usize,
    /// Scene-linear radiance where bright-source single-observation pinning starts (e.g. 16.0).
    pub bright_source_start: f32,
    /// Scene-linear radiance where blending becomes 100% single-observation (e.g. 64.0).
    pub bright_source_full: f32,
}

impl Default for PyramidBlendParams {
    fn default() -> Self {
        Self {
            inner_tile_size: 2048,
            num_levels: 6,
            bright_source_start: 16.0,
            bright_source_full: 64.0,
        }
    }
}

impl PyramidBlendParams {
    #[inline]
    pub fn apron_px(&self) -> u32 {
        1u32 << (self.num_levels as u32)
    }

    #[inline]
    pub fn padded_tile_size(&self) -> u32 {
        self.inner_tile_size + 2 * self.apron_px()
    }
}

/// Reusable VRAM pyramid workspace and compiled WGSL pipelines for streaming 32k+ EXR tiles.
pub struct TilePyramidBlender {
    params: PyramidBlendParams,
    level_dims: Vec<[u32; 2]>,
    supports_clear_texture: bool,

    uniform_bgl: wgpu::BindGroupLayout,
    downsample_bgl: wgpu::BindGroupLayout,
    accum_bgl: wgpu::BindGroupLayout,
    collapse_bgl: wgpu::BindGroupLayout,

    downsample_pipe: wgpu::ComputePipeline,
    accum_pipe: wgpu::ComputePipeline,
    collapse_pipe: wgpu::ComputePipeline,

    view_gauss_img: Vec<wgpu::Texture>,
    view_gauss_mask: Vec<wgpu::Texture>,
    view_hard_mask: Vec<wgpu::Texture>,
    band_accum_pingpong: Vec<[wgpu::Texture; 2]>,
    collapsed_levels: Vec<wgpu::Texture>,
    dummy_1x1_rgba: wgpu::Texture,
}

impl TilePyramidBlender {
    pub fn new(
        device: &wgpu::Device,
        params: PyramidBlendParams,
        supports_clear_texture: bool,
    ) -> Self {
        assert!(params.num_levels >= 2 && params.num_levels <= 8);
        let padded = params.padded_tile_size();

        let mut level_dims = Vec::with_capacity(params.num_levels);
        let mut w = padded;
        let mut h = padded;
        for _ in 0..params.num_levels {
            level_dims.push([w.max(1), h.max(1)]);
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("carbon_pyramid_blend_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/pyramid_blend.wgsl").into(),
            ),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyramid_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<LevelUniformsGpu>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let tex_ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let storage_wo_entry =
            |binding: u32, format: wgpu::TextureFormat| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            };

        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyramid_downsample_bgl"),
            entries: &[
                tex_ro_entry(0),
                tex_ro_entry(1),
                storage_wo_entry(2, wgpu::TextureFormat::Rgba32Float),
                storage_wo_entry(3, wgpu::TextureFormat::R32Float),
            ],
        });

        let accum_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyramid_accum_bgl"),
            entries: &[
                tex_ro_entry(0),
                tex_ro_entry(1),
                tex_ro_entry(2),
                tex_ro_entry(3),
                tex_ro_entry(4),
                storage_wo_entry(5, wgpu::TextureFormat::Rgba32Float),
            ],
        });

        let collapse_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyramid_collapse_bgl"),
            entries: &[
                tex_ro_entry(0),
                tex_ro_entry(1),
                storage_wo_entry(2, wgpu::TextureFormat::Rgba32Float),
            ],
        });

        let make_pipe = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[&uniform_bgl, bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let downsample_pipe = make_pipe("downsample_pipe", "downsample_level", &downsample_bgl);
        let accum_pipe = make_pipe("accum_pipe", "accumulate_band", &accum_bgl);
        let collapse_pipe = make_pipe("collapse_pipe", "collapse_level", &collapse_bgl);

        let alloc_tex = |label: &str, [tw, th]: [u32; 2], format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };

        let mut view_gauss_img = Vec::with_capacity(params.num_levels);
        let mut view_gauss_mask = Vec::with_capacity(params.num_levels);
        let mut view_hard_mask = Vec::with_capacity(params.num_levels);
        let mut band_accum_pingpong = Vec::with_capacity(params.num_levels);
        let mut collapsed_levels = Vec::with_capacity(params.num_levels);

        for (lvl, &dims) in level_dims.iter().enumerate() {
            view_gauss_img.push(alloc_tex(
                &format!("view_g_img_L{lvl}"),
                dims,
                wgpu::TextureFormat::Rgba32Float,
            ));
            view_gauss_mask.push(alloc_tex(
                &format!("view_g_mask_L{lvl}"),
                dims,
                wgpu::TextureFormat::R32Float,
            ));
            view_hard_mask.push(alloc_tex(
                &format!("view_h_mask_L{lvl}"),
                dims,
                wgpu::TextureFormat::R32Float,
            ));
            band_accum_pingpong.push([
                alloc_tex(
                    &format!("band_accum_A_L{lvl}"),
                    dims,
                    wgpu::TextureFormat::Rgba32Float,
                ),
                alloc_tex(
                    &format!("band_accum_B_L{lvl}"),
                    dims,
                    wgpu::TextureFormat::Rgba32Float,
                ),
            ]);
            collapsed_levels.push(alloc_tex(
                &format!("collapsed_L{lvl}"),
                dims,
                wgpu::TextureFormat::Rgba32Float,
            ));
        }

        let dummy_1x1_rgba = alloc_tex("dummy_1x1_rgba", [1, 1], wgpu::TextureFormat::Rgba32Float);

        Self {
            params,
            level_dims,
            supports_clear_texture,
            uniform_bgl,
            downsample_bgl,
            accum_bgl,
            collapse_bgl,
            downsample_pipe,
            accum_pipe,
            collapse_pipe,
            view_gauss_img,
            view_gauss_mask,
            view_hard_mask,
            band_accum_pingpong,
            collapsed_levels,
            dummy_1x1_rgba,
        }
    }

    pub fn params(&self) -> &PyramidBlendParams {
        &self.params
    }

    fn make_uniform_buf(
        &self,
        device: &wgpu::Device,
        fine_dims: [u32; 2],
        coarse_dims: [u32; 2],
        lvl: usize,
        is_top: bool,
    ) -> wgpu::Buffer {
        let u = LevelUniformsGpu {
            fine_dims,
            coarse_dims,
            radiometry_params: [
                self.params.bright_source_start,
                self.params.bright_source_full,
                lvl as f32,
                if is_top { 1.0 } else { 0.0 },
            ],
        };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pyramid_level_uniforms"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    fn make_uniform_bg(&self, device: &wgpu::Device, buf: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyramid_uniform_bg"),
            layout: &self.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            }],
        })
    }

    /// Blends `overlapping_views` (each tuple = `(padded_warped_rgba32f, padded_binary_seam_mask_f32)`)
    /// and returns the cropped inner `inner_tile_size x inner_tile_size` scene-linear RGBA32F tile.
    pub fn blend_padded_tile_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlapping_views: &[(&[[f32; 4]], &[f32])],
    ) -> Vec<[f32; 4]> {
        let padded = self.params.padded_tile_size();
        let inner = self.params.inner_tile_size;
        let apron = self.params.apron_px();

        if overlapping_views.is_empty() {
            return vec![[0.0; 4]; (inner * inner) as usize];
        }

        // 1. Zero ping-pong band accumulator slot 0 across all levels
        if self.supports_clear_texture {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile_pyramid_clear_encoder"),
            });
            for lvl in 0..self.params.num_levels {
                encoder.clear_texture(
                    &self.band_accum_pingpong[lvl][0],
                    &wgpu::ImageSubresourceRange::default(),
                );
            }
            queue.submit(std::iter::once(encoder.finish()));
        } else {
            for lvl in 0..self.params.num_levels {
                let [lw, lh] = self.level_dims[lvl];
                let zeros = vec![0u8; (lw * lh * 16) as usize];
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.band_accum_pingpong[lvl][0],
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &zeros,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(lw * 16),
                        rows_per_image: Some(lh),
                    },
                    wgpu::Extent3d {
                        width: lw,
                        height: lh,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }

        let mut ping_idx = 0usize;

        // 2. Stream each overlapping view into the tile's Laplacian accumulator
        for &(warped_rgba, binary_mask) in overlapping_views {
            assert_eq!(warped_rgba.len(), (padded * padded) as usize);
            assert_eq!(binary_mask.len(), (padded * padded) as usize);

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.view_gauss_img[0],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(warped_rgba),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded * 16),
                    rows_per_image: Some(padded),
                },
                wgpu::Extent3d {
                    width: padded,
                    height: padded,
                    depth_or_array_layers: 1,
                },
            );

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.view_gauss_mask[0],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(binary_mask),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded * 4),
                    rows_per_image: Some(padded),
                },
                wgpu::Extent3d {
                    width: padded,
                    height: padded,
                    depth_or_array_layers: 1,
                },
            );

            for lvl in 0..self.params.num_levels {
                let [lw, lh] = self.level_dims[lvl];
                let step = 1usize << lvl;
                let mut sub_hard = Vec::with_capacity((lw * lh) as usize);
                for y in 0..lh as usize {
                    let sy = (y * step).min((padded - 1) as usize);
                    for x in 0..lw as usize {
                        let sx = (x * step).min((padded - 1) as usize);
                        sub_hard.push(binary_mask[sy * (padded as usize) + sx]);
                    }
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.view_hard_mask[lvl],
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&sub_hard),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(lw * 4),
                        rows_per_image: Some(lh),
                    },
                    wgpu::Extent3d {
                        width: lw,
                        height: lh,
                        depth_or_array_layers: 1,
                    },
                );
            }

            let mut view_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("view_pyramid_pass"),
            });

            // 2a. Gaussian downsample L_0 -> L_{N-1}
            for lvl in 0..(self.params.num_levels - 1) {
                let fine_dims = self.level_dims[lvl];
                let coarse_dims = self.level_dims[lvl + 1];
                let u_buf = self.make_uniform_buf(device, fine_dims, coarse_dims, lvl, false);
                let u_bg = self.make_uniform_bg(device, &u_buf);

                let ds_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ds_bg"),
                    layout: &self.downsample_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_img[lvl].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_mask[lvl].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_img[lvl + 1].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_mask[lvl + 1].create_view(&Default::default()),
                            ),
                        },
                    ],
                });

                let mut cpass = view_enc.begin_compute_pass(&Default::default());
                cpass.set_pipeline(&self.downsample_pipe);
                cpass.set_bind_group(0, &u_bg, &[]);
                cpass.set_bind_group(1, &ds_bg, &[]);
                cpass.dispatch_workgroups(
                    coarse_dims[0].div_ceil(16),
                    coarse_dims[1].div_ceil(16),
                    1,
                );
            }

            // 2b. Accumulate weighted Laplacian bands into ping-pong accumulator
            let pong_idx = 1 - ping_idx;
            for lvl in 0..self.params.num_levels {
                let is_top = lvl + 1 == self.params.num_levels;
                let fine_dims = self.level_dims[lvl];
                let coarse_dims = if is_top {
                    [1, 1]
                } else {
                    self.level_dims[lvl + 1]
                };

                let u_buf = self.make_uniform_buf(device, fine_dims, coarse_dims, lvl, is_top);
                let u_bg = self.make_uniform_bg(device, &u_buf);

                let next_coarse_tex = if is_top {
                    &self.dummy_1x1_rgba
                } else {
                    &self.view_gauss_img[lvl + 1]
                };

                let acc_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("accum_bg"),
                    layout: &self.accum_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_img[lvl].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &next_coarse_tex.create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_gauss_mask[lvl].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(
                                &self.view_hard_mask[lvl].create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(
                                &self.band_accum_pingpong[lvl][ping_idx]
                                    .create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(
                                &self.band_accum_pingpong[lvl][pong_idx]
                                    .create_view(&Default::default()),
                            ),
                        },
                    ],
                });

                let mut cpass = view_enc.begin_compute_pass(&Default::default());
                cpass.set_pipeline(&self.accum_pipe);
                cpass.set_bind_group(0, &u_bg, &[]);
                cpass.set_bind_group(1, &acc_bg, &[]);
                cpass.dispatch_workgroups(fine_dims[0].div_ceil(16), fine_dims[1].div_ceil(16), 1);
            }

            queue.submit(std::iter::once(view_enc.finish()));
            ping_idx = pong_idx;
        }

        // 3. Collapse accumulated Laplacian pyramid upward: L_{N-1} -> L_0
        let mut collapse_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("collapse_pyramid_encoder"),
        });

        for lvl in (0..self.params.num_levels).rev() {
            let is_top = lvl + 1 == self.params.num_levels;
            let fine_dims = self.level_dims[lvl];
            let coarse_dims = if is_top {
                [1, 1]
            } else {
                self.level_dims[lvl + 1]
            };

            let u_buf = self.make_uniform_buf(device, fine_dims, coarse_dims, lvl, is_top);
            let u_bg = self.make_uniform_bg(device, &u_buf);

            let coarser_recon = if is_top {
                &self.dummy_1x1_rgba
            } else {
                &self.collapsed_levels[lvl + 1]
            };

            let col_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("collapse_bg"),
                layout: &self.collapse_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &self.band_accum_pingpong[lvl][ping_idx]
                                .create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &coarser_recon.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &self.collapsed_levels[lvl].create_view(&Default::default()),
                        ),
                    },
                ],
            });

            let mut cpass = collapse_enc.begin_compute_pass(&Default::default());
            cpass.set_pipeline(&self.collapse_pipe);
            cpass.set_bind_group(0, &u_bg, &[]);
            cpass.set_bind_group(1, &col_bg, &[]);
            cpass.dispatch_workgroups(fine_dims[0].div_ceil(16), fine_dims[1].div_ceil(16), 1);
        }

        // 4. Crop the apron directly on the GPU DMA transfer
        let unpadded_row_bytes = inner * 16;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row_bytes = unpadded_row_bytes.div_ceil(align) * align;

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cropped_exr_tile_staging"),
            size: (padded_row_bytes * inner) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        collapse_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.collapsed_levels[0],
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: apron,
                    y: apron,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: Some(inner),
                },
            },
            wgpu::Extent3d {
                width: inner,
                height: inner,
                depth_or_array_layers: 1,
            },
        );

        let sub_idx = queue.submit(std::iter::once(collapse_enc.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::WaitForSubmissionIndex(sub_idx));
        rx.recv()
            .expect("GPU callback dropped")
            .expect("Failed to map pyramid staging buffer");

        let mapped = slice.get_mapped_range();
        let mut out_pixels = Vec::with_capacity((inner * inner) as usize);
        for row in 0..inner as usize {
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
