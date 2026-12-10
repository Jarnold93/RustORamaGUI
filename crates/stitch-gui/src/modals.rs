//! Floating pro tool windows for Rust'o'rama:
//! - Full-Resolution Source Frame Inspector (with A/B RAW Denoise split)
//! - Nadir / Zenith Rectilinear Tripod Patcher
//! - Side-by-Side Manual Control Point Editor

use eframe::egui::{
    self, Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke,
    TextureOptions, Vec2,
};
use stitch_engine::AlignOptions;

use crate::theme::{ACCENT_AMBER, ACCENT_CYAN, BG_VIEWPORT, BORDER_SLATE, TEXT_MUTED, TEXT_PRIMARY};
use crate::worker::WorkerCmd;
use crate::RustORamaApp;

impl RustORamaApp {
    /// Dedicated full-resolution source frame inspector window (opened on filmstrip double-click).
    pub(crate) fn ui_fullres_inspector_window(&mut self, ctx: &egui::Context) {
        if !self.inspect_open {
            return;
        }
        let mut open = self.inspect_open;
        let title = if let Some(ref lin) = self.inspect_linear {
            format!(
                "Full-Res Inspector — {} ({} × {})",
                self.inspect_label, lin.width, lin.height
            )
        } else {
            format!("Full-Res Inspector — {}", self.inspect_label)
        };
        egui::Window::new(title)
            .open(&mut open)
            .default_size([960.0, 660.0])
            .min_size([520.0, 380.0])
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("Zoom: {:.0}%", self.inspect_zoom * 100.0))
                            .monospace()
                            .color(ACCENT_CYAN),
                    );
                    if ui
                        .small_button("Fit")
                        .on_hover_text("Fit the full source frame inside the inspector window.")
                        .clicked()
                    {
                        self.inspect_zoom = 1.0;
                        self.inspect_pan = Vec2::ZERO;
                    }
                    if ui
                        .small_button("100%")
                        .on_hover_text("Zoom in to inspect fine source pixel detail.")
                        .clicked()
                    {
                        self.inspect_zoom = 3.0;
                        self.inspect_pan = Vec2::ZERO;
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!("EV: {:+.1}", self.inspect_ev))
                            .monospace()
                            .size(12.0),
                    )
                    .on_hover_text("Linear HDR exposure adjustment for this source frame.");
                    if ui
                        .add(egui::Slider::new(&mut self.inspect_ev, -4.0..=4.0).show_value(false))
                        .on_hover_text("Adjust inspection exposure (-4.0 to +4.0 EV).")
                        .changed()
                    {
                        self.inspect_dirty = true;
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            !self.busy && self.inspect_view_idx.is_some(),
                            egui::Button::new("RAW Denoise"),
                        )
                        .on_hover_text("Denoise this individual source frame in 32-bit scene-linear HDR using Photographic RAW Sensor Denoise (Anscombe VST + Guided Bilateral Chroma/Luma), then activate the A/B Split Compare slider.")
                        .clicked()
                        && let Some(vi) = self.inspect_view_idx
                    {
                        if self.inspect_before_linear.is_none() {
                            self.inspect_before_linear = self.inspect_linear.clone();
                        }
                        self.inspect_ab_enabled = true;
                        self.inspect_ab_split = 0.5;
                        self.busy = true;
                        self.progress = 0.05;
                        self.last_error = None;
                        self.status_msg = format!("RAW denoising {}...", self.inspect_label);
                        let _ = self.worker.tx.send(WorkerCmd::DenoiseSourceFrames {
                            only_view: Some(vi),
                            luma_strength: self.denoise_luma,
                            chroma_strength: self.denoise_chroma,
                            projection: self.projection,
                            fov_deg: self.fov_deg,
                            crop_fill_mode: self.crop_fill_mode,
                            pyramid_levels: self.pyramid_levels,
                            bright_start: self.bright_source_start,
                            exposure_comp: self.exposure_comp,
                        });
                    }
                    ui.label(RichText::new("L").size(10.5).color(TEXT_MUTED))
                        .on_hover_text("Luma denoise strength");
                    ui.add(egui::DragValue::new(&mut self.denoise_luma).range(0.0..=2.5).speed(0.05));
                    ui.label(RichText::new("C").size(10.5).color(TEXT_MUTED))
                        .on_hover_text("Chroma denoise strength");
                    ui.add(egui::DragValue::new(&mut self.denoise_chroma).range(0.0..=2.5).speed(0.05));
                    if self.inspect_before_texture.is_some() {
                        ui.checkbox(&mut self.inspect_ab_enabled, "A/B Split")
                            .on_hover_text("Compare Original (left) vs RAW Denoised (right).");
                        if self.inspect_ab_enabled {
                            ui.add(
                                egui::Slider::new(&mut self.inspect_ab_split, 0.05..=0.95)
                                    .show_value(false),
                            )
                            .on_hover_text("Slide left/right to compare Original vs RAW Denoised.");
                        }
                    }
                    ui.label(
                        RichText::new("Scroll to zoom · Drag to pan")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                });
                ui.separator();

                // Allocate full remaining interior so the window border & bottom-right resize handle
                // properly wrap the image instead of floating above it.
                let canvas_sz = ui.available_size().max(Vec2::new(320.0, 240.0));
                let (avail, drag) = ui.allocate_exact_size(canvas_sz, Sense::drag());
                ui.painter()
                    .rect_filled(avail, CornerRadius::same(6), BG_VIEWPORT);
                ui.painter().rect_stroke(
                    avail,
                    CornerRadius::same(6),
                    Stroke::new(1.0_f32, BORDER_SLATE),
                    egui::StrokeKind::Inside,
                );
                if drag.dragged() {
                    self.inspect_pan += drag.drag_delta();
                }
                if drag.hovered() {
                    let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.1 {
                        let old_zoom = self.inspect_zoom;
                        let new_zoom = (old_zoom * (1.0 + scroll * 0.003)).clamp(0.5, 12.0);
                        // Zoom toward the mouse cursor position inside the inspector
                        if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                            let offset = pointer - (avail.center() + self.inspect_pan);
                            let ratio = new_zoom / old_zoom;
                            self.inspect_pan += offset * (1.0 - ratio);
                        }
                        self.inspect_zoom = new_zoom;
                    }
                }
                if let Some(ref tex) = self.inspect_texture {
                    let tsz = tex.size_vec2();
                    let fit = (avail.width() / tsz.x).min(avail.height() / tsz.y);
                    let draw_sz = tsz * fit * self.inspect_zoom;
                    let max_pan_x = ((draw_sz.x - avail.width()) * 0.5 + 24.0).max(0.0);
                    let max_pan_y = ((draw_sz.y - avail.height()) * 0.5 + 24.0).max(0.0);
                    self.inspect_pan.x = if draw_sz.x <= avail.width() {
                        0.0
                    } else {
                        self.inspect_pan.x.clamp(-max_pan_x, max_pan_x)
                    };
                    self.inspect_pan.y = if draw_sz.y <= avail.height() {
                        0.0
                    } else {
                        self.inspect_pan.y.clamp(-max_pan_y, max_pan_y)
                    };
                    let img_rect =
                        Rect::from_center_size(avail.center() + self.inspect_pan, draw_sz);
                    let inner = avail.shrink(1.0);
                    if self.inspect_ab_enabled
                        && let Some(ref before_tex) = self.inspect_before_texture
                    {
                        let split_x =
                            inner.min.x + inner.width() * self.inspect_ab_split.clamp(0.05, 0.95);
                        let left_clip = Rect::from_min_max(inner.min, Pos2::new(split_x, inner.max.y));
                        let right_clip = Rect::from_min_max(Pos2::new(split_x, inner.min.y), inner.max);
                        // Left = Original, Right = RAW Denoised
                        ui.painter().with_clip_rect(left_clip).image(
                            before_tex.id(),
                            img_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        ui.painter().with_clip_rect(right_clip).image(
                            tex.id(),
                            img_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        // Vertical divider line + corner labels
                        ui.painter().line_segment(
                            [Pos2::new(split_x, inner.min.y), Pos2::new(split_x, inner.max.y)],
                            Stroke::new(2.0_f32, ACCENT_CYAN),
                        );
                        let badge_bg = Color32::from_rgba_unmultiplied(15, 18, 24, 210);
                        let l_rect = Rect::from_min_size(inner.min + Vec2::new(10.0, 10.0), Vec2::new(72.0, 22.0));
                        ui.painter().rect_filled(l_rect, CornerRadius::same(4), badge_bg);
                        ui.painter().text(
                            l_rect.center(),
                            Align2::CENTER_CENTER,
                            "ORIGINAL",
                            FontId::proportional(10.5),
                            TEXT_PRIMARY,
                        );
                        let r_rect = Rect::from_min_size(
                            Pos2::new(inner.max.x - 94.0, inner.min.y + 10.0),
                            Vec2::new(84.0, 22.0),
                        );
                        ui.painter().rect_filled(r_rect, CornerRadius::same(4), badge_bg);
                        ui.painter().text(
                            r_rect.center(),
                            Align2::CENTER_CENTER,
                            "DENOISED",
                            FontId::proportional(10.5),
                            ACCENT_CYAN,
                        );
                    } else {
                        ui.painter().with_clip_rect(inner).image(
                            tex.id(),
                            img_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                }
            });
        self.inspect_open = open;
    }

    /// Floating Nadir / Zenith rectilinear tripod patcher window.
    pub(crate) fn ui_pole_patch_window(&mut self, ctx: &egui::Context) {
        if !self.pole_patch_open {
            return;
        }
        if self.pole_patch_dirty
            && let Some(ref patch) = self.pole_patch_linear
        {
            let rgba = patch.to_tonemapped_rgba8_gamuts(self.exposure_ev, self.scene_gamut, self.tonemap);
            self.pole_patch_tex = Some(ctx.load_texture(
                "rustorama_pole_patch",
                ColorImage::from_rgba_unmultiplied([patch.width as usize, patch.height as usize], &rgba),
                TextureOptions::LINEAR,
            ));
            self.pole_patch_dirty = false;
        }

        let mut open = self.pole_patch_open;
        let title = if self.pole_is_zenith {
            "Zenith (Sky Pole) Rectilinear Patcher — Alt+Click Source · Drag to Clone Stamp"
        } else {
            "Nadir (Tripod) Rectilinear Patcher — Alt+Click Source · Drag to Clone Stamp"
        };
        egui::Window::new(title)
            .open(&mut open)
            .default_size(Vec2::new(660.0, 720.0))
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Brush:").size(11.5).color(TEXT_MUTED));
                    ui.add(egui::Slider::new(&mut self.brush_radius_px, 8.0..=140.0).suffix(" px"));
                    if ui
                        .button("Re-inject into 360°")
                        .on_hover_text("Project this retouched flat rectilinear pole patch back into the 360° equirectangular panorama.")
                        .clicked()
                        && let (Some(lin), Some(patch)) =
                            (self.preview_linear.as_mut(), self.pole_patch_linear.as_ref())
                    {
                        let patch_clone = patch.clone();
                        let is_zen = self.pole_is_zenith;
                        // Re-inject seamlessly into preview_linear
                        stitch_engine::reinject_pole_patch(lin, &patch_clone, is_zen, 110.0);
                        self.preview_linear_gen = self.preview_linear_gen.wrapping_add(1);
                        self.preview_dirty_tonemap = true;
                        self.look360_dirty = true;
                        self.status_msg = if is_zen {
                            "Re-injected retouched Zenith patch into 360° panorama.".into()
                        } else {
                            "Re-injected retouched Nadir (tripod) patch into 360° panorama.".into()
                        };
                    }
                });
                ui.separator();
                let side = ui.available_width().min(ui.available_height()).max(260.0);
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(side), Sense::click_and_drag());
                if let Some(ref tex) = self.pole_patch_tex {
                    ui.painter().image(
                        tex.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                let alt = ctx.input(|i| i.modifiers.alt);
                if (resp.clicked() || resp.dragged())
                    && let Some(pos) = resp.interact_pointer_pos()
                    && rect.contains(pos)
                {
                    let u = ((pos.x - rect.min.x) / rect.width()).clamp(0.0, 0.9999);
                    let v = ((pos.y - rect.min.y) / rect.height()).clamp(0.0, 0.9999);
                    if alt {
                        self.pole_clone_src = Some([u, v]);
                        self.pole_clone_off = None;
                    } else if let Some(src) = self.pole_clone_src {
                        if resp.drag_started() || resp.clicked() {
                            self.pole_clone_off = Some([src[0] - u, src[1] - v]);
                        }
                        let off = self.pole_clone_off.unwrap_or([src[0] - u, src[1] - v]);
                        if let Some(ref mut patch) = self.pole_patch_linear {
                            let w = patch.width as f32;
                            let h = patch.height as f32;
                            stitch_engine::apply_clone_stamp_dab_wrapped(
                                patch,
                                ((u + off[0]) * w).clamp(0.0, w - 1.0),
                                ((v + off[1]) * h).clamp(0.0, h - 1.0),
                                u * w,
                                v * h,
                                self.brush_radius_px,
                                self.clone_feather,
                                false,
                            );
                            self.pole_patch_dirty = true;
                        }
                    }
                }
                if let Some(src) = self.pole_clone_src {
                    let sp = Pos2::new(rect.min.x + src[0] * rect.width(), rect.min.y + src[1] * rect.height());
                    let s = Stroke::new(1.5_f32, ACCENT_AMBER);
                    ui.painter().line_segment([sp - Vec2::new(7.0, 0.0), sp + Vec2::new(7.0, 0.0)], s);
                    ui.painter().line_segment([sp - Vec2::new(0.0, 7.0), sp + Vec2::new(0.0, 7.0)], s);
                }
            });
        self.pole_patch_open = open;
    }

    /// Floating side-by-side Manual Control Point Editor window for rescuing low-texture frames.
    pub(crate) fn ui_control_point_window(&mut self, ctx: &egui::Context) {
        if !self.cp_open {
            return;
        }
        let mut open = self.cp_open;
        let frame_count = self.frames.len();
        egui::Window::new("Manual Tie-Point Editor")
            .open(&mut open)
            .default_size(Vec2::new(980.0, 560.0))
            .resizable(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    let prev_a = self.cp_view_a;
                    let prev_b = self.cp_view_b;
                    ui.label("Frame A:");
                    egui::ComboBox::from_id_salt("cp_sel_a")
                        .selected_text(self.frames.get(self.cp_view_a).map(|f| f.label.as_str()).unwrap_or("-"))
                        .show_ui(ui, |ui| {
                            for i in 0..frame_count {
                                ui.selectable_value(&mut self.cp_view_a, i, &self.frames[i].label);
                            }
                        });
                    ui.label("Frame B:");
                    egui::ComboBox::from_id_salt("cp_sel_b")
                        .selected_text(self.frames.get(self.cp_view_b).map(|f| f.label.as_str()).unwrap_or("-"))
                        .show_ui(ui, |ui| {
                            for i in 0..frame_count {
                                ui.selectable_value(&mut self.cp_view_b, i, &self.frames[i].label);
                            }
                        });
                    if self.cp_view_a != prev_a || self.cp_view_b != prev_b {
                        self.cp_pending_a = None;
                        let _ = self.worker.tx.send(WorkerCmd::LoadControlPointPair {
                            view_a: self.cp_view_a,
                            view_b: self.cp_view_b,
                        });
                    }
                    ui.separator();
                    ui.label(
                        RichText::new(format!("{} manual tie-point(s) queued", self.cp_pairs.len()))
                            .color(ACCENT_CYAN),
                    );
                    if ui
                        .add_enabled(!self.busy && !self.cp_pairs.is_empty(), egui::Button::new("Re-Optimize Bundle"))
                        .clicked()
                    {
                        let pts = std::mem::take(&mut self.cp_pairs);
                        self.busy = true;
                        self.progress = 0.2;
                        self.status_msg = "Re-optimizing bundle with manual tie-points...".into();
                        let _ = self.worker.tx.send(WorkerCmd::AddManualControlPoints {
                            points: pts,
                            opts: AlignOptions {
                                optimize_distortion: self.optimize_distortion,
                                optimize_principal: self.optimize_principal,
                                prune_threshold_px: self.prune_threshold_px,
                                lowe_ratio: self.lowe_ratio,
                                ..Default::default()
                            },
                            exposure_comp: self.exposure_comp,
                            preview_proj: self.projection,
                            preview_fov: self.fov_deg,
                            crop_fill_mode: self.crop_fill_mode,
                            pyramid_levels: self.pyramid_levels,
                            bright_start: self.bright_source_start,
                        });
                    }
                    if ui.small_button("Clear").clicked() {
                        self.cp_pairs.clear();
                        self.cp_pending_a = None;
                    }
                });
                ui.label(
                    RichText::new("Click a landmark on Frame A (left), then click the matching point on Frame B (right).")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                ui.separator();
                let pane_w = (ui.available_width() - 12.0) * 0.5;
                let pane_h = ui.available_height().max(240.0);
                ui.horizontal(|ui| {
                    let (ra, respa) = ui.allocate_exact_size(Vec2::new(pane_w, pane_h), Sense::click());
                    if let Some(ref ta) = self.cp_tex_a {
                        ui.painter().image(ta.id(), ra, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                    }
                    if respa.clicked()
                        && let Some(p) = respa.interact_pointer_pos()
                    {
                        self.cp_pending_a = Some([
                            ((p.x - ra.min.x) / ra.width()).clamp(0.0, 1.0) as f64,
                            ((p.y - ra.min.y) / ra.height()).clamp(0.0, 1.0) as f64,
                        ]);
                    }
                    if let Some(pa) = self.cp_pending_a {
                        let sp = Pos2::new(ra.min.x + pa[0] as f32 * ra.width(), ra.min.y + pa[1] as f32 * ra.height());
                        ui.painter().circle_stroke(sp, 6.0_f32, Stroke::new(2.0_f32, ACCENT_AMBER));
                    }

                    let (rb, respb) = ui.allocate_exact_size(Vec2::new(pane_w, pane_h), Sense::click());
                    if let Some(ref tb) = self.cp_tex_b {
                        ui.painter().image(tb.id(), rb, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                    }
                    if respb.clicked()
                        && let Some(p) = respb.interact_pointer_pos()
                        && let Some(pa) = self.cp_pending_a.take()
                    {
                        let pb = [
                            ((p.x - rb.min.x) / rb.width()).clamp(0.0, 1.0) as f64,
                            ((p.y - rb.min.y) / rb.height()).clamp(0.0, 1.0) as f64,
                        ];
                        self.cp_pairs.push((self.cp_view_a, self.cp_view_b, pa, pb));
                    }

                    for &(va, vb, pa, pb) in &self.cp_pairs {
                        if va == self.cp_view_a && vb == self.cp_view_b {
                            let spa = Pos2::new(ra.min.x + pa[0] as f32 * ra.width(), ra.min.y + pa[1] as f32 * ra.height());
                            let spb = Pos2::new(rb.min.x + pb[0] as f32 * rb.width(), rb.min.y + pb[1] as f32 * rb.height());
                            ui.painter().circle_stroke(spa, 5.0_f32, Stroke::new(1.6_f32, ACCENT_CYAN));
                            ui.painter().circle_stroke(spb, 5.0_f32, Stroke::new(1.6_f32, ACCENT_CYAN));
                        }
                    }
                });
            });
        self.cp_open = open;
    }
}
