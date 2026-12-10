//! Headless wgpu device & queue lifecycle with runtime GPU capability probing for Carbon compute passes.

use anyhow::{Context, Result};

/// Hardware limits & safe tile sizing probed from the active wgpu adapter/device at startup.
#[derive(Debug, Clone, Copy)]
pub struct GpuCapabilities {
    pub max_texture_dim_2d: u32,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
    /// Safe upper bound for `RenderOptions::tile_size` based on device buffer/texture limits.
    pub recommended_tile_size: u32,
}

impl GpuCapabilities {
    pub fn from_limits(limits: &wgpu::Limits, device_type: wgpu::DeviceType) -> Self {
        let max_tex = limits.max_texture_dimension_2d;
        let max_storage = limits.max_storage_buffer_binding_size as u64;
        let max_buf = limits.max_buffer_size;

        // 2048px tile + 128px apron = 2176^2 * 16 bytes ≈ 75 MB per storage buffer (plus pyramid ~512 MB).
        // Downscale automatically on integrated / low-limit GPUs to prevent VRAM OOM or validation errors.
        let recommended_tile_size = if max_tex < 4096 || max_storage < (64 * 1024 * 1024) {
            512
        } else if matches!(device_type, wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu)
            || max_storage < (128 * 1024 * 1024)
        {
            1024
        } else {
            2048
        };

        Self {
            max_texture_dim_2d: max_tex,
            max_storage_buffer_binding_size: max_storage,
            max_buffer_size: max_buf,
            recommended_tile_size,
        }
    }
}

pub struct GpuContext {
    pub adapter_info: wgpu::AdapterInfo,
    pub capabilities: GpuCapabilities,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub supports_clear_texture: bool,
}

impl GpuContext {
    /// Initializes a high-performance headless wgpu compute device (Vulkan/DX12/Metal),
    /// falling back gracefully to default/integrated adapters if needed.
    pub fn new_blocking() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await
                .context("No suitable GPU or fallback adapter found for wgpu compute")?,
        };

        let adapter_info = adapter.get_info();
        let adapter_features = adapter.features();
        let supports_clear_texture = adapter_features.contains(wgpu::Features::CLEAR_TEXTURE);

        let mut required_features = wgpu::Features::empty();
        if supports_clear_texture {
            required_features |= wgpu::Features::CLEAR_TEXTURE;
        }

        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("carbon_compute_device"),
                    required_features,
                    required_limits: adapter_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .context("Failed to request wgpu compute device")?;

        let capabilities = GpuCapabilities::from_limits(&device.limits(), adapter_info.device_type);

        Ok(Self {
            adapter_info,
            capabilities,
            device,
            queue,
            supports_clear_texture,
        })
    }
}
