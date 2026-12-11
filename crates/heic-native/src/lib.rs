//! Zero-C++ native OS HEIC/HEIF image decoder in 100% safe Rust.
//!
//! - **Windows:** Uses WinRT `Windows::Graphics::Imaging::BitmapDecoder` (hardware-accelerated
//!   via Microsoft's built-in WIC/HEIF codecs; zero C++ build dependencies, zero `unsafe`).
//! - **macOS:** Uses Apple's built-in `ImageIO` via `/usr/bin/sips`.
//! - **Linux/Unix:** Uses `heif-convert` or `ffmpeg` if present on `PATH`.

#![forbid(unsafe_code)]

use anyhow::Result;
use std::path::Path;

/// Decoded 8-bit sRGB RGBA image produced by the native OS HEIC/HEIF decoder.
#[derive(Debug, Clone)]
pub struct DecodedHeic {
    pub width: u32,
    pub height: u32,
    /// Interleaved 8-bit sRGB RGBA pixels (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
}

/// Returns `true` if `ext_lower` (lowercase without leading dot) is a HEIC/HEIF extension.
#[inline]
pub fn is_heic_extension(ext_lower: &str) -> bool {
    matches!(ext_lower, "heic" | "heif" | "hif")
}

/// Decodes a `.heic` / `.heif` / `.hif` image file using the host OS's native codec stack.
pub fn decode_heic_file(path: &Path) -> Result<DecodedHeic> {
    if !path.exists() {
        anyhow::bail!("HEIC file not found: {}", path.display());
    }
    platform::decode(path)
}

#[cfg(windows)]
mod platform {
    use super::DecodedHeic;
    use anyhow::{Context, Result};
    use std::path::Path;
    use windows::Graphics::Imaging::{
        BitmapAlphaMode, BitmapDecoder, BitmapPixelFormat, BitmapTransform, ColorManagementMode,
        ExifOrientationMode,
    };
    use windows::Storage::{FileAccessMode, StorageFile};
    use windows::core::HSTRING;

    pub fn decode(path: &Path) -> Result<DecodedHeic> {
        // WinRT StorageFile requires an absolute canonical path without the `\\?\` extended prefix.
        let abs = std::fs::canonicalize(path)
            .with_context(|| format!("Failed to resolve path {}", path.display()))?;
        let raw_str = abs.to_string_lossy();
        let clean_str = raw_str.strip_prefix(r"\\?\").unwrap_or(&raw_str);
        let hpath = HSTRING::from(clean_str);

        let file = StorageFile::GetFileFromPathAsync(&hpath)
            .context("WinRT StorageFile::GetFileFromPathAsync failed")?
            .get()
            .with_context(|| format!("Failed to open {} via WinRT StorageFile", path.display()))?;

        let stream = file
            .OpenAsync(FileAccessMode::Read)
            .context("WinRT StorageFile::OpenAsync failed")?
            .get()
            .context("Failed to open WinRT read stream")?;

        let decoder = BitmapDecoder::CreateAsync(&stream)
            .context("WinRT BitmapDecoder::CreateAsync failed")?
            .get()
            .map_err(|e| {
                anyhow::anyhow!(
                    "Windows could not decode {} ({e}). If this is an iPhone .heic file, install Microsoft's free 'HEIF Image Extensions' from the Microsoft Store.",
                    path.display()
                )
            })?;

        let width = decoder
            .OrientedPixelWidth()
            .context("Failed to query OrientedPixelWidth")?;
        let height = decoder
            .OrientedPixelHeight()
            .context("Failed to query OrientedPixelHeight")?;

        let transform = BitmapTransform::new().context("Failed to create BitmapTransform")?;
        let pixel_provider = decoder
            .GetPixelDataTransformedAsync(
                BitmapPixelFormat::Rgba8,
                BitmapAlphaMode::Straight,
                &transform,
                ExifOrientationMode::RespectExifOrientation,
                ColorManagementMode::ColorManageToSRgb,
            )
            .context("WinRT GetPixelDataTransformedAsync failed")?
            .get()
            .context("Failed to decode RGBA8 pixels from HEIC")?;

        let pixels = pixel_provider
            .DetachPixelData()
            .context("Failed to detach decoded RGBA8 pixel buffer")?;
        let rgba8: Vec<u8> = pixels.to_vec();
        let expected = (width as usize) * (height as usize) * 4;
        if rgba8.len() < expected {
            anyhow::bail!(
                "Decoded HEIC pixel buffer too short ({} < {})",
                rgba8.len(),
                expected
            );
        }

        Ok(DecodedHeic {
            width,
            height,
            rgba8,
        })
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::DecodedHeic;
    use anyhow::{Context, Result, bail};
    use std::path::Path;
    use std::process::Command;

    pub fn decode(path: &Path) -> Result<DecodedHeic> {
        let tmp = std::env::temp_dir().join(format!(
            "heic_native_{}_{}.png",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let status = Command::new("/usr/bin/sips")
            .args(["-s", "format", "png"])
            .arg(path)
            .arg("--out")
            .arg(&tmp)
            .status()
            .context("Failed to invoke macOS sips for HEIC decoding")?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            bail!("macOS sips failed to decode HEIC file {}", path.display());
        }
        let img = image::open(&tmp)
            .with_context(|| format!("Failed to load sips PNG output for {}", path.display()))?
            .to_rgba8();
        let _ = std::fs::remove_file(&tmp);
        let (width, height) = img.dimensions();
        Ok(DecodedHeic {
            width,
            height,
            rgba8: img.into_raw(),
        })
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use super::DecodedHeic;
    use anyhow::{Context, Result, bail};
    use std::path::Path;
    use std::process::Command;

    pub fn decode(path: &Path) -> Result<DecodedHeic> {
        let tmp = std::env::temp_dir().join(format!(
            "heic_native_{}_{}.png",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let ok = Command::new("heif-convert")
            .arg("-q")
            .arg("100")
            .arg(path)
            .arg(&tmp)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
            || Command::new("ffmpeg")
                .args(["-y", "-loglevel", "error", "-i"])
                .arg(path)
                .arg(&tmp)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            bail!(
                "Could not decode HEIC on Linux: install `libheif-examples` (`heif-convert`) or `ffmpeg`."
            );
        }
        let img = image::open(&tmp)
            .with_context(|| format!("Failed to read decoded PNG for {}", path.display()))?
            .to_rgba8();
        let _ = std::fs::remove_file(&tmp);
        let (width, height) = img.dimensions();
        Ok(DecodedHeic {
            width,
            height,
            rgba8: img.into_raw(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_heic_extension() {
        assert!(is_heic_extension("heic"));
        assert!(is_heic_extension("heif"));
        assert!(is_heic_extension("hif"));
        assert!(!is_heic_extension("jpg"));
        assert!(!is_heic_extension("dng"));
    }

    #[test]
    fn test_missing_file_returns_err() {
        let missing = std::env::temp_dir().join("definitely_missing_heic_native_test.heic");
        assert!(decode_heic_file(&missing).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn test_windows_winrt_bitmap_decoder_roundtrip() {
        // Exercises the exact WinRT BitmapDecoder pipeline used for .heic on Windows
        let tmp = std::env::temp_dir().join("heic_native_winrt_smoke.png");
        let img = image::RgbaImage::from_pixel(16, 12, image::Rgba([220, 120, 40, 255]));
        img.save(&tmp).expect("failed to write temp png");
        let decoded = decode_heic_file(&tmp).expect("WinRT BitmapDecoder failed");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!((decoded.width, decoded.height), (16, 12));
        assert_eq!(decoded.rgba8.len(), 16 * 12 * 4);
        assert!((decoded.rgba8[0] as i32 - 220).abs() <= 2);
        assert!((decoded.rgba8[1] as i32 - 120).abs() <= 2);
        assert!((decoded.rgba8[2] as i32 - 40).abs() <= 2);
    }
}
