//! VFX Mode UI widgets & floating Lookdev Spheres window (`vfx_mode == true`).
//!
//! Kept completely separate from Simple mode so casual panorama users get a clean,
//! uncluttered interface while VFX/lookdev artists can flip on the top-left `VFX` toggle.

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke,
    TextureOptions, Vec2,
};
use stitch_engine::vfx::{
    CinemaSensor, analyze_sun_and_hdri, extract_cinema_backplate, reconstruct_clipped_sun,
    render_lookdev_spheres, write_blender_world_script, write_usd_domelight_rig,
};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, BG_ELEVATED, BORDER_SLATE, TEXT_MUTED, TEXT_PRIMARY, card_frame,
};
use crate::worker::WorkerCmd;
use crate::RustORamaApp;

impl RustORamaApp {
    /// Blend-tab VFX card: Solar telemetry, Center Sun at 0°, and Clipped Sun-Disk Reconstruction.
    pub(crate) fn ui_vfx_sun_card(&mut self, ui: &mut egui::Ui) {
        if !self.vfx_mode {
            return;
        }
        ui.add_space(7.0);
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("VFX Sun & HDRI Telemetry")
                        .size(14.0)
                        .strong()
                        .color(ACCENT_CYAN),
                );
                if ui
                    .small_button("Scan")
                    .on_hover_text("Re-analyze solar peak, azimuth, elevation, and dynamic range.")
                    .clicked()
                    && let Some(ref lin) = self.preview_linear
                {
                    self.vfx_sun_analysis = Some(analyze_sun_and_hdri(lin));
                }
            });

            if self.vfx_sun_analysis.is_none()
                && let Some(ref lin) = self.preview_linear
            {
                self.vfx_sun_analysis = Some(analyze_sun_and_hdri(lin));
            }

            if let Some(sun) = self.vfx_sun_analysis {
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    let badge_txt = if sun.clipped {
                        "CLIPPED SDR SUN"
                    } else {
                        "TRUE 32-BIT HDR"
                    };
                    let badge_col = if sun.clipped {
                        Color32::from_rgb(248, 113, 113)
                    } else {
                        Color32::from_rgb(74, 222, 128)
                    };
                    ui.label(
                        RichText::new(badge_txt)
                            .monospace()
                            .size(10.5)
                            .strong()
                            .color(badge_col),
                    );
                    ui.label(
                        RichText::new(format!("DR: {:.1} EV", sun.dynamic_range_ev))
                            .monospace()
                            .size(11.0)
                            .color(ACCENT_AMBER),
                    );
                });
                ui.label(
                    RichText::new(format!(
                        "Az: {:+.1}°  ·  El: {:+.1}°  ·  Peak: {:.1} lin ({:+.1} EV)",
                        sun.azimuth_deg, sun.elevation_deg, sun.peak_linear, sun.peak_ev
                    ))
                    .monospace()
                    .size(10.8)
                    .color(TEXT_MUTED),
                );
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !self.busy && !self.frames.is_empty(),
                            egui::Button::new("Center Sun at 0°"),
                        )
                        .on_hover_text("Rotate all camera poses horizontally so the solar peak sits dead-center at 0° azimuth.")
                        .clicked()
                    {
                        let dy = -sun.azimuth_deg as f64;
                        self.busy = true;
                        self.progress = 0.2;
                        self.status_msg = format!("Centering sun ({dy:+.1}° yaw)...");
                        let _ = self.worker.tx.send(WorkerCmd::RotateAllViewsYpr {
                            dyaw_deg: dy,
                            dpitch_deg: 0.0,
                            droll_deg: 0.0,
                            projection: self.projection,
                            fov_deg: self.fov_deg,
                            crop_fill_mode: self.crop_fill_mode,
                            pyramid_levels: self.pyramid_levels,
                            bright_start: self.bright_source_start,
                            exposure_comp: self.exposure_comp,
                        });
                    }
                    if ui
                        .add_enabled(
                            self.preview_linear.is_some(),
                            egui::Button::new(if self.lookdev_open {
                                "Lookdev: ON"
                            } else {
                                "3D Lookdev"
                            }),
                        )
                        .on_hover_text("Open live 3D Chrome, 18% Matte Gray & Brushed Metal spheres lit in real time by your 32-bit HDRI.")
                        .clicked()
                    {
                        self.lookdev_open = !self.lookdev_open;
                        self.lookdev_dirty = true;
                    }
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Target Sun EV:").size(11.0).color(TEXT_MUTED))
                        .on_hover_text("Target unclipped linear solar peak (e.g. +11 EV = 2048 linear radiance for crisp sunlight shadows).");
                    ui.add(egui::Slider::new(&mut self.vfx_sun_target_ev, 6.0..=14.0).suffix(" EV"));
                });
                if ui
                    .add_enabled(
                        !self.busy && self.preview_linear.is_some(),
                        egui::Button::new("Reconstruct Clipped Sun Peak")
                            .min_size(Vec2::new(ui.available_width(), 26.0)),
                    )
                    .on_hover_text("Fit a physical Gaussian solar core + atmospheric corona onto a clipped sun disk so 3D renders cast razor-sharp real sunlight shadows.")
                    .clicked()
                {
                    self.push_undo(true);
                    if let Some(ref mut lin) = self.preview_linear {
                        let target_lin = 2.0_f32.powf(self.vfx_sun_target_ev);
                        let updated = reconstruct_clipped_sun(lin, target_lin, 0.75);
                        self.vfx_sun_analysis = Some(updated);
                        self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                        self.preview_dirty_tonemap = true;
                        self.lookdev_dirty = true;
                        self.status_msg = format!(
                            "Reconstructed HDR sun peak to {:.0} lin ({:+.1} EV).",
                            updated.peak_linear, updated.peak_ev
                        );
                    }
                }
            } else {
                ui.label(
                    RichText::new("Load and align images to analyze solar peak & dynamic range.")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
            }
        });
    }

    /// Render-tab VFX cards: Virtual Cinema Backplate Extractor + USD / Blender Rig Export.
    pub(crate) fn ui_vfx_render_cards(&mut self, ui: &mut egui::Ui) {
        if !self.vfx_mode {
            return;
        }
        ui.add_space(7.0);
        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("Virtual Cinema Backplate")
                    .size(14.0)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(
                RichText::new("Extract distortion-free rectilinear VFX plates aimed at your current 360° Look yaw/pitch.")
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Sensor:").size(11.0).color(TEXT_MUTED));
                egui::ComboBox::from_id_salt("vfx_sensor")
                    .selected_text(self.vfx_sensor.label())
                    .width(155.0)
                    .show_ui(ui, |ui| {
                        for s in CinemaSensor::ALL {
                            ui.selectable_value(&mut self.vfx_sensor, s, s.label());
                        }
                    });
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Lens:").size(11.0).color(TEXT_MUTED));
                for mm in [24.0_f32, 35.0, 50.0, 85.0] {
                    ui.selectable_value(&mut self.vfx_focal_mm, mm, format!("{mm:.0}mm"));
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Aspect:").size(11.0).color(TEXT_MUTED));
                for (a, lbl) in [(2.39_f32, "2.39:1"), (1.7778, "16:9"), (1.5, "3:2")] {
                    ui.selectable_value(&mut self.vfx_aspect, a, lbl);
                }
            });
            ui.add_space(4.0);
            if ui
                .add_enabled(
                    self.preview_linear.is_some(),
                    egui::Button::new("Snap Cinema Backplate (EXR + PNG)")
                        .min_size(Vec2::new(ui.available_width(), 26.0)),
                )
                .on_hover_text("Export a rectilinear 32-bit EXR + ACES PNG backplate using the selected cinema sensor, focal length, and current 360° Look aim.")
                .clicked()
                && let Some(ref lin) = self.preview_linear
                && let Some(path) = rfd::FileDialog::new()
                    .set_file_name("backplate_35mm.exr")
                    .add_filter("OpenEXR 32-bit", &["exr"])
                    .save_file()
            {
                let yaw_deg = self.look360_yaw.to_degrees();
                let pitch_deg = self.look360_pitch.to_degrees();
                let plate = extract_cinema_backplate(
                    lin,
                    yaw_deg,
                    pitch_deg,
                    self.vfx_sensor,
                    self.vfx_focal_mm,
                    self.vfx_aspect,
                    3840,
                );
                let png_path = path.with_extension("png");
                let r1 = stitch_io::write_exr_rgba32f(&path, &plate);
                let r2 = stitch_io::write_tonemapped_png(&png_path, &plate, self.exposure_ev);
                match (r1, r2) {
                    (Ok(()), Ok(())) => {
                        self.status_msg = format!(
                            "Snapped {}x{} cinema backplate ({}, {:.0}mm) to {}",
                            plate.width,
                            plate.height,
                            self.vfx_sensor.label(),
                            self.vfx_focal_mm,
                            path.display()
                        );
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        self.last_error = Some(format!("Backplate export failed: {e:#}"));
                    }
                }
            }
        });

        ui.add_space(7.0);
        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("3D Pipeline Rig Export")
                    .size(14.0)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(
                RichText::new("Export a matched DomeLight + directional Sun rig with exact azimuth & elevation.")
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            let sun = self
                .vfx_sun_analysis
                .or_else(|| self.preview_linear.as_ref().map(analyze_sun_and_hdri))
                .unwrap_or_default();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(self.preview_linear.is_some(), egui::Button::new("Export USD (.usda)"))
                    .on_hover_text("Write a Universal Scene Description (.usda) DomeLight + DistantLight sun rig for Houdini / Solaris / Maya / Unreal.")
                    .clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .set_file_name("hdri_rig.usda")
                        .add_filter("USD ASCII", &["usda"])
                        .save_file()
                {
                    let hdri_name = format!(
                        "{}.exr",
                        self.project_name.trim_end_matches(".rustorama")
                    );
                    match write_usd_domelight_rig(&p, &hdri_name, &sun) {
                        Ok(()) => self.status_msg = format!("Exported USD DomeLight rig: {}", p.display()),
                        Err(e) => self.last_error = Some(format!("{e:#}")),
                    }
                }
                if ui
                    .add_enabled(self.preview_linear.is_some(), egui::Button::new("Blender (.py)"))
                    .on_hover_text("Write a ready-to-run Blender Python script that loads the HDRI World and matched Sun lamp.")
                    .clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .set_file_name("blender_hdri_rig.py")
                        .add_filter("Blender Python Script", &["py"])
                        .save_file()
                {
                    let hdri_name = format!(
                        "{}.exr",
                        self.project_name.trim_end_matches(".rustorama")
                    );
                    match write_blender_world_script(&p, &hdri_name, &sun) {
                        Ok(()) => self.status_msg = format!("Exported Blender rig script: {}", p.display()),
                        Err(e) => self.last_error = Some(format!("{e:#}")),
                    }
                }
            });
        });
    }

    /// Floating Live 3D VFX Lookdev Spheres window (Chrome Mirror, 18% Matte Gray, Brushed Metal).
    pub(crate) fn ui_lookdev_window(&mut self, ctx: &egui::Context) {
        if !self.vfx_mode || !self.lookdev_open {
            return;
        }
        if self.lookdev_dirty
            && let Some(ref lin) = self.preview_linear
        {
            let spheres_lin = render_lookdev_spheres(lin, self.lookdev_yaw_rad, 660, 240);
            let rgba = spheres_lin.to_tonemapped_rgba8_gamuts(
                self.exposure_ev,
                self.scene_gamut,
                self.tonemap,
            );
            self.lookdev_tex = Some(ctx.load_texture(
                "rustorama_vfx_lookdev",
                ColorImage::from_rgba_unmultiplied(
                    [spheres_lin.width as usize, spheres_lin.height as usize],
                    &rgba,
                ),
                TextureOptions::LINEAR,
            ));
            self.lookdev_dirty = false;
        }

        let mut open = self.lookdev_open;
        egui::Window::new("VFX Lookdev — Live 32-bit HDRI IBL Spheres")
            .open(&mut open)
            .default_size(Vec2::new(680.0, 305.0))
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Drag horizontally to spin the 32-bit HDRI around the spheres  ·  Responds live to EV & Gamut")
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Reset Yaw").clicked() {
                            self.lookdev_yaw_rad = 0.0;
                            self.lookdev_dirty = true;
                        }
                    });
                });
                ui.separator();
                let w = ui.available_width().max(320.0);
                let h = (w * 240.0 / 660.0).min(ui.available_height().max(160.0));
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), Sense::drag());
                if resp.dragged() {
                    self.lookdev_yaw_rad += resp.drag_delta().x * 0.012;
                    self.lookdev_dirty = true;
                }
                if let Some(ref tex) = self.lookdev_tex {
                    ui.painter().image(
                        tex.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    ui.painter().rect_filled(rect, CornerRadius::same(6), BG_ELEVATED);
                }
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0_f32, BORDER_SLATE),
                    egui::StrokeKind::Inside,
                );
                // Labels below each sphere
                for (i, lbl) in [
                    "CHROME MIRROR",
                    "18% MATTE GRAY (DIFFUSE IBL)",
                    "BRUSHED METAL (R=0.25)",
                ]
                .iter()
                .enumerate()
                {
                    let cx = rect.min.x + rect.width() * [0.20, 0.50, 0.80][i];
                    ui.painter().text(
                        Pos2::new(cx, rect.max.y - 10.0),
                        Align2::CENTER_CENTER,
                        *lbl,
                        FontId::monospace(10.0),
                        TEXT_PRIMARY,
                    );
                }
            });
        self.lookdev_open = open;
    }
}
