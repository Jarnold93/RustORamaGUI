//! VFX Mode UI widgets, dedicated `VFX` tab 3D PBR Stage viewport, Macbeth ColorChecker CCM,
//! Compact 16-bit Half-Float EXR export, and floating Lookdev Spheres window (`vfx_mode == true`).
//!
//! Kept completely separate from Simple mode so casual panorama users get a clean,
//! uncluttered interface while VFX/lookdev artists can flip on the top-left `VFX` toggle.

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText,
    Sense, Stroke, TextureOptions, Vec2,
};
use stitch_engine::mesh_viewer::{
    LookdevMaterialMode, LookdevMesh, LookdevMeshPreset, render_pbr_mesh_stage,
};
use stitch_engine::vfx::{
    CinemaSensor, analyze_sun_and_hdri, apply_color_matrix_3x3, calibrate_macbeth_colorchecker,
    extract_cinema_backplate, reconstruct_clipped_sun, render_lookdev_spheres,
    write_blender_world_script, write_usd_domelight_rig,
};

use crate::theme::{
    ACCENT_AMBER, ACCENT_CYAN, BG_ELEVATED, BORDER_SLATE, TEXT_MUTED, TEXT_PRIMARY, card_frame,
};
use crate::worker::WorkerCmd;
use crate::RustORamaApp;

impl RustORamaApp {
    /// Full-viewport interactive 3D PBR Lookdev Stage rendered when `active_tab == WorkspaceTab::Vfx`.
    /// Left-drag orbits the 3D model, right-drag spins the 32-bit HDRI environment, scroll zooms.
    pub(crate) fn ui_vfx_tab_viewport(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        avail: Rect,
    ) {
        let Some(ref lin) = self.preview_linear else {
            ui.scope_builder(egui::UiBuilder::new().max_rect(avail), |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        RichText::new("Load & Stitch an HDRI first to light 3D models in the VFX Stage.")
                            .size(16.0)
                            .color(TEXT_MUTED),
                    );
                });
            });
            return;
        };

        let resp = ui.interact(avail, ui.id().with("vfx_3d_stage"), Sense::click_and_drag());
        let right_or_shift = ctx.input(|i| i.pointer.secondary_down() || i.modifiers.shift);
        if resp.dragged() {
            let d = resp.drag_delta();
            if right_or_shift {
                self.vfx_stage_params.env_yaw_rad += d.x * 0.010;
            } else {
                self.vfx_stage_params.cam_yaw_rad -= d.x * 0.010;
                self.vfx_stage_params.cam_pitch_rad =
                    (self.vfx_stage_params.cam_pitch_rad + d.y * 0.008).clamp(-1.42, 1.42);
            }
            self.vfx_stage_dirty = true;
        }
        if resp.hovered() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                self.vfx_stage_params.cam_dist =
                    (self.vfx_stage_params.cam_dist * (1.0 - scroll * 0.002)).clamp(1.4, 8.0);
                self.vfx_stage_dirty = true;
            }
        }

        let rw = (avail.width().round() as u32).clamp(480, 1080);
        let rh = (avail.height().round() as u32).clamp(300, 680);
        if self.vfx_stage_dirty || self.vfx_stage_tex.is_none() {
            let stage_lin =
                render_pbr_mesh_stage(&self.vfx_mesh, lin, &self.vfx_stage_params, rw, rh);
            let rgba = stage_lin.to_tonemapped_rgba8_gamuts(
                self.exposure_ev,
                self.scene_gamut,
                self.tonemap,
            );
            self.vfx_stage_tex = Some(ctx.load_texture(
                "rustorama_vfx_3d_stage",
                ColorImage::from_rgba_unmultiplied(
                    [stage_lin.width as usize, stage_lin.height as usize],
                    &rgba,
                ),
                TextureOptions::LINEAR,
            ));
            self.vfx_stage_dirty = false;
        }

        if let Some(ref tex) = self.vfx_stage_tex {
            ui.painter().with_clip_rect(avail.shrink(2.0)).image(
                tex.id(),
                avail.shrink(2.0),
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Top-left 3D Stage HUD badge
        egui::Area::new(egui::Id::new("rustorama_vfx_stage_hud"))
            .fixed_pos(avail.min + Vec2::new(14.0, 12.0))
            .show(ctx, |ui| {
                Frame::new()
                    .fill(Color32::from_rgba_unmultiplied(18, 21, 28, 224))
                    .stroke(Stroke::new(1.0_f32, ACCENT_CYAN))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "3D PBR STAGE  ·  {} ({} tris)  ·  {}  ·  Left-drag: Orbit · Right/Shift-drag: Spin HDRI · Scroll: Zoom",
                                    self.vfx_mesh.name,
                                    self.vfx_mesh.indices.len(),
                                    self.vfx_stage_params.material_mode.label(),
                                ))
                                .monospace()
                                .size(11.0)
                                .color(ACCENT_CYAN),
                            );
                            if ui.small_button("Reset").clicked() {
                                self.vfx_stage_params.cam_yaw_rad = 0.45;
                                self.vfx_stage_params.cam_pitch_rad = 0.22;
                                self.vfx_stage_params.cam_dist = 2.8;
                                self.vfx_stage_params.env_yaw_rad = 0.0;
                                self.vfx_stage_dirty = true;
                            }
                        });
                    });
            });
    }

    /// Right-hand inspector panels for the dedicated `VFX` workspace tab.
    pub(crate) fn ui_vfx_tab_inspector(&mut self, ui: &mut egui::Ui) {
        // CARD 1: 3D Lookdev Model & PBR Material Controls
        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("3D Model & HDRI Lookdev")
                    .size(14.0)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(
                RichText::new("Load any .OBJ or .GLB 3D model to inspect how your 32-bit HDRI lights real geometry, textures, reflections, and roughness.")
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                if ui
                    .selectable_label(
                        self.vfx_mesh_preset == LookdevMeshPreset::TorusKnot,
                        "Torus Knot",
                    )
                    .clicked()
                {
                    self.vfx_mesh_preset = LookdevMeshPreset::TorusKnot;
                    self.vfx_mesh = LookdevMesh::procedural_torus_knot();
                    self.vfx_stage_dirty = true;
                }
                if ui
                    .selectable_label(
                        self.vfx_mesh_preset == LookdevMeshPreset::LookdevSphere,
                        "Sphere",
                    )
                    .clicked()
                {
                    self.vfx_mesh_preset = LookdevMeshPreset::LookdevSphere;
                    self.vfx_mesh = LookdevMesh::procedural_sphere();
                    self.vfx_stage_dirty = true;
                }
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .button("Load 3D Model (.obj / .glb)...")
                    .on_hover_text("Load a Wavefront .obj (with optional .mtl diffuse texture) or binary glTF 2.0 .glb model with embedded base-color texture.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Load 3D Lookdev Model (.obj / .glb)")
                        .add_filter("3D Models (.obj, .glb)", &["obj", "glb"])
                        .pick_file()
                {
                    match LookdevMesh::load_from_path(&path) {
                        Ok(mesh) => {
                            self.status_msg = format!(
                                "Loaded 3D model {} ({} triangles{}).",
                                mesh.name,
                                mesh.indices.len(),
                                if mesh.albedo_tex.is_some() { ", textured" } else { "" }
                            );
                            self.vfx_mesh = mesh;
                            self.vfx_mesh_preset = LookdevMeshPreset::CustomModel;
                            self.vfx_stage_dirty = true;
                        }
                        Err(e) => {
                            self.last_error = Some(format!("3D model load failed: {e:#}"));
                        }
                    }
                }
            });

            ui.horizontal(|ui| {
                if ui
                    .small_button("Load Albedo Texture...")
                    .on_hover_text("Load a custom PNG/JPEG/EXR base-color texture onto the active 3D model.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Load Base-Color Texture")
                        .add_filter("Images", &["png", "jpg", "jpeg", "tif", "tiff", "exr"])
                        .pick_file()
                {
                    match stitch_io::load_linear_image(&path) {
                        Ok(tex) => {
                            self.vfx_mesh.albedo_tex = Some(tex);
                            self.vfx_stage_params.material_mode = LookdevMaterialMode::Textured;
                            self.vfx_stage_dirty = true;
                            self.status_msg = format!("Applied albedo texture: {}", path.display());
                        }
                        Err(e) => self.last_error = Some(format!("Texture load failed: {e:#}")),
                    }
                }
                if self.vfx_mesh.albedo_tex.is_some() && ui.small_button("Clear Tex").clicked() {
                    self.vfx_mesh.albedo_tex = None;
                    self.vfx_stage_dirty = true;
                }
            });

            ui.add_space(4.0);
            ui.separator();
            ui.label(RichText::new("Material Override").size(11.5).strong());
            ui.horizontal(|ui| {
                for mode in LookdevMaterialMode::ALL {
                    let short = match mode {
                        LookdevMaterialMode::Textured => "Textured",
                        LookdevMaterialMode::MatteGray18 => "18% Gray",
                        LookdevMaterialMode::ChromeMirror => "Chrome",
                    };
                    if ui
                        .selectable_value(&mut self.vfx_stage_params.material_mode, mode, short)
                        .changed()
                    {
                        self.vfx_stage_dirty = true;
                    }
                }
            });

            if self.vfx_stage_params.material_mode == LookdevMaterialMode::Textured {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Roughness:").size(11.0).color(TEXT_MUTED));
                    if ui
                        .add(
                            egui::Slider::new(&mut self.vfx_stage_params.roughness, 0.02..=1.0)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        self.vfx_stage_dirty = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Metalness:").size(11.0).color(TEXT_MUTED));
                    if ui
                        .add(
                            egui::Slider::new(&mut self.vfx_stage_params.metalness, 0.0..=1.0)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        self.vfx_stage_dirty = true;
                    }
                });
            }

            let mut env_deg = self.vfx_stage_params.env_yaw_rad.to_degrees();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Env Spin:").size(11.0).color(TEXT_MUTED));
                if ui
                    .add(egui::Slider::new(&mut env_deg, -180.0..=180.0).suffix("°"))
                    .changed()
                {
                    self.vfx_stage_params.env_yaw_rad = env_deg.to_radians();
                    self.vfx_stage_dirty = true;
                }
            });
            if ui
                .checkbox(&mut self.vfx_stage_params.show_sky_backdrop, "Show HDRI Sky Backdrop")
                .changed()
            {
                self.vfx_stage_dirty = true;
            }
        });

        // CARD 2: Macbeth 24-Patch ColorChecker Calibration
        ui.add_space(7.0);
        card_frame().show(ui, |ui| {
            ui.label(
                RichText::new("Macbeth ColorChecker Calibration")
                    .size(14.0)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(
                RichText::new("Load a cropped 6×4 Macbeth ColorChecker reference shot to solve a 3×3 linear CCM & neutral white balance.")
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .button("Load Chart Frame...")
                    .on_hover_text("Load a 24-patch ColorChecker image (RAW/DNG/EXR/PNG/JPG) to compute the exact 3×3 linear color matrix.")
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .set_title("Load Macbeth 24-Patch ColorChecker Frame")
                        .add_filter("Images & RAW", &["dng", "exr", "png", "jpg", "jpeg", "tif", "tiff", "heic"])
                        .pick_file()
                {
                    match stitch_io::load_linear_image(&path) {
                        Ok(chart_img) => {
                            let cal = calibrate_macbeth_colorchecker(
                                &chart_img,
                                [0.05, 0.05, 0.95, 0.95],
                            );
                            self.vfx_macbeth_cal = Some(cal);
                            self.status_msg = format!(
                                "Solved Macbeth 3×3 CCM (RMS {:.4} -> {:.4}).",
                                cal.rms_before, cal.rms_after
                            );
                        }
                        Err(e) => self.last_error = Some(format!("Chart load failed: {e:#}")),
                    }
                }
                if let Some(cal) = self.vfx_macbeth_cal
                    && ui
                        .add_enabled(
                            self.preview_linear.is_some(),
                            egui::Button::new("Apply CCM"),
                        )
                        .on_hover_text("Apply the solved 3×3 linear color correction matrix to the active 32-bit HDRI (Ctrl+Z undoes).")
                        .clicked()
                {
                    self.push_undo(true);
                    if let Some(ref mut lin) = self.preview_linear {
                        apply_color_matrix_3x3(lin, cal.matrix);
                        self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                        self.preview_dirty_tonemap = true;
                        self.vfx_stage_dirty = true;
                        self.lookdev_dirty = true;
                        self.status_msg = "Applied Macbeth 3×3 linear CCM to HDRI.".into();
                    }
                }
            });
            if let Some(cal) = self.vfx_macbeth_cal {
                ui.label(
                    RichText::new(format!(
                        "24-Patch RMS Error: {:.4} → {:.4} lin",
                        cal.rms_before, cal.rms_after
                    ))
                    .monospace()
                    .size(10.8)
                    .color(Color32::from_rgb(74, 222, 128)),
                );
            }
        });

        // CARD 3: Solar Telemetry & Clipped Sun Reconstruction
        self.ui_vfx_sun_card(ui);

        // CARDS 4 & 5: Virtual Cinema Backplate + USD / Blender / Compact 16f EXR Export
        self.ui_vfx_render_cards(ui);
    }

    /// VFX Sun & HDRI Telemetry card.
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
                                "3-Ball Popout: ON"
                            } else {
                                "3-Ball Popout"
                            }),
                        )
                        .on_hover_text("Open floating Chrome + 18% Matte Gray + Brushed Metal comparison balls.")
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
                        self.vfx_stage_dirty = true;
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

    /// Virtual Cinema Backplate Extractor + Compact 16-bit Half-Float EXR + USD / Blender Rig Export.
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
                RichText::new("3D Pipeline & Compact HDR Export")
                    .size(14.0)
                    .strong()
                    .color(ACCENT_CYAN),
            );
            ui.label(
                RichText::new("Export a compact 16-bit half-float EXR (~1/4 size) or matched USD / Blender DomeLight + Sun rig.")
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            if ui
                .add_enabled(
                    self.preview_linear.is_some(),
                    egui::Button::new("Export Compact 16-bit Half-Float EXR")
                        .min_size(Vec2::new(ui.available_width(), 25.0)),
                )
                .on_hover_text("Writes a compact 16-bit half-float OpenEXR (~1/4 the disk size of 32-bit EXR while preserving full HDR range up to 65,504 linear).")
                .clicked()
                && let Some(ref lin) = self.preview_linear
                && let Some(p) = rfd::FileDialog::new()
                    .set_file_name("panorama_16f.exr")
                    .add_filter("OpenEXR 16-bit Half-Float", &["exr"])
                    .save_file()
            {
                match stitch_io::write_exr_rgba16f(&p, lin) {
                    Ok(()) => self.status_msg = format!("Exported 16-bit half-float EXR: {}", p.display()),
                    Err(e) => self.last_error = Some(format!("{e:#}")),
                }
            }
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
