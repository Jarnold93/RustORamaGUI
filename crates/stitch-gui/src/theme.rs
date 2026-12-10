//! Carbon obsidian VFX dark-mode theme for egui.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin,
    Pos2, Stroke, Visuals,
};
use std::sync::Arc;

pub const BG_OBSIDIAN: Color32 = Color32::from_rgb(18, 20, 24);
pub const BG_VIEWPORT: Color32 = Color32::from_rgb(12, 14, 18);
pub const BG_CARD: Color32 = Color32::from_rgb(24, 27, 34);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(31, 35, 44);
pub const BORDER_SLATE: Color32 = Color32::from_rgb(44, 50, 62);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 236, 244);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(142, 150, 166);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_AMBER_DARK: Color32 = Color32::from_rgb(56, 40, 18);
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);

pub fn apply_carbon_theme(ctx: &egui::Context) {
    // Register embedded SIL-OFL retro-futuristic typeface (Audiowide) for the Rust'o'rama wordmark
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "audiowide".to_owned(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/Audiowide-Regular.ttf"
        ))),
    );
    fonts.families.insert(
        FontFamily::Name("futurama".into()),
        vec!["audiowide".to_owned()],
    );
    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.window_fill = BG_OBSIDIAN;
    visuals.panel_fill = BG_OBSIDIAN;
    visuals.faint_bg_color = BG_CARD;
    visuals.extreme_bg_color = BG_VIEWPORT;
    visuals.code_bg_color = BG_ELEVATED;

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SLATE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SLATE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(42, 48, 60);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(42, 48, 60);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_AMBER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = ACCENT_AMBER_DARK;
    visuals.widgets.active.weak_bg_fill = ACCENT_AMBER_DARK;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_AMBER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(245, 158, 11, 55);
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT_AMBER);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.slider_width = 130.0;
    ctx.set_style(style);
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SLATE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

/// Paints an animated 6-blade camera aperture icon whose iris smoothly breathes open/closed
/// while a glowing orbital progress ring sweeps progressively around the lens barrel!
pub fn draw_animated_aperture_progress(ui: &mut egui::Ui, size: f32, time_s: f64, progress: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let p = ui.painter();
    let c = rect.center();
    let r = size * 0.44;
    let t = time_s as f32;

    // Outer metallic lens barrel + dark glass recess
    p.circle_filled(c, r, Color32::from_rgb(20, 24, 32));
    p.circle_stroke(c, r, Stroke::new(2.0_f32, BORDER_SLATE));

    // Breathing iris opening radius (smoothly expands & contracts!)
    let breathe = 0.5 + 0.5 * (t * 3.2).sin();
    let inner_r = r * (0.20 + 0.24 * breathe);
    let rot = t * 0.65;

    // 6 overlapping layered aperture blades
    for i in 0..6 {
        let a0 = rot + (i as f32) * std::f32::consts::TAU / 6.0;
        let a1 = a0 + std::f32::consts::TAU / 6.0;
        let a_inner = a0 + 0.45 + 0.25 * (1.0 - breathe);
        let p_out0 = Pos2::new(c.x + r * 0.88 * a0.cos(), c.y + r * 0.88 * a0.sin());
        let p_out1 = Pos2::new(c.x + r * 0.88 * a1.cos(), c.y + r * 0.88 * a1.sin());
        let p_in0 = Pos2::new(c.x + inner_r * a_inner.cos(), c.y + inner_r * a_inner.sin());
        let blade_col = if i % 2 == 0 {
            Color32::from_rgb(44, 52, 66)
        } else {
            Color32::from_rgb(34, 40, 52)
        };
        p.add(egui::Shape::convex_polygon(
            vec![p_out0, p_out1, p_in0],
            blade_col,
            Stroke::new(0.8_f32, Color32::from_rgb(82, 96, 118)),
        ));
    }

    // Center glowing glass pupil
    p.circle_filled(c, inner_r * 0.82, Color32::from_rgb(12, 22, 34));
    p.circle_stroke(c, inner_r * 0.85, Stroke::new(1.2_f32, ACCENT_CYAN));

    // Progressive amber/cyan orbital ring sweeping smoothly across 0..=progress * 360°
    let prog = progress.clamp(0.04, 1.0);
    let segs = ((prog * 48.0).ceil() as usize).max(4);
    let start_angle = -std::f32::consts::FRAC_PI_2;
    let end_angle = start_angle + prog * std::f32::consts::TAU;
    let ring_r = r + 2.5;
    let pts: Vec<Pos2> = (0..=segs)
        .map(|k| {
            let frac = k as f32 / segs as f32;
            let a = start_angle + frac * (end_angle - start_angle);
            Pos2::new(c.x + ring_r * a.cos(), c.y + ring_r * a.sin())
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(3.0_f32, ACCENT_AMBER)));

    // Leading bright cyan spark dot on the ring tip
    let tip = Pos2::new(c.x + ring_r * end_angle.cos(), c.y + ring_r * end_angle.sin());
    p.circle_filled(tip, 2.8, ACCENT_CYAN);
}

/// Paints a crisp vector emerald checkmark badge.
pub fn draw_aligned_check(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
    let c = rect.center();
    ui.painter().circle_filled(c, 6.5, ACCENT_EMERALD);
    let p1 = egui::pos2(c.x - 3.2, c.y + 0.2);
    let p2 = egui::pos2(c.x - 0.8, c.y + 2.6);
    let p3 = egui::pos2(c.x + 3.4, c.y - 2.4);
    let stroke = Stroke::new(1.6_f32, Color32::from_rgb(12, 16, 20));
    ui.painter().line_segment([p1, p2], stroke);
    ui.painter().line_segment([p2, p3], stroke);
}

/// Draws a sleek iOS/Resolve-style pill toggle switch.
pub fn toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let desired_size = egui::vec2(34.0, 18.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
        let bg = if *on { ACCENT_EMERALD } else { Color32::from_rgb(56, 62, 76) };
        let radius = rect.height() * 0.5;
        ui.painter().rect_filled(rect, CornerRadius::same(radius as u8), bg);
        let circle_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        let center = egui::pos2(circle_x, rect.center().y);
        ui.painter()
            .circle_filled(center, radius - 2.5, Color32::WHITE);
    }
    response
}

/// Paints the layered 6-blade camera lens aperture + 360° amber orbital ring logo mark.
pub fn draw_rustorama_logo(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size + 8.0, size), egui::Sense::hover());
    let c = rect.center();
    let outer_r = size * 0.42;

    // Tilted 360° amber orbital ring (back + front halves)
    let mut back_ring = Vec::with_capacity(18);
    let mut front_ring = Vec::with_capacity(18);
    let tilt = -0.34_f32;
    let (st, ct) = tilt.sin_cos();
    let rx = outer_r * 1.48;
    let ry = outer_r * 0.46;
    for i in 0..=16 {
        let t_back = std::f32::consts::PI + (i as f32 / 16.0) * std::f32::consts::PI;
        let lx = rx * t_back.cos();
        let ly = ry * t_back.sin();
        back_ring.push(Pos2::new(c.x + lx * ct - ly * st, c.y + lx * st + ly * ct));

        let t_front = (i as f32 / 16.0) * std::f32::consts::PI;
        let fx = rx * t_front.cos();
        let fy = ry * t_front.sin();
        front_ring.push(Pos2::new(c.x + fx * ct - fy * st, c.y + fx * st + fy * ct));
    }
    let ring_stroke = Stroke::new(2.0_f32, ACCENT_AMBER);
    ui.painter().add(egui::Shape::line(back_ring, ring_stroke));

    // Anodized lens barrel + teal focus ring
    ui.painter()
        .circle_filled(c, outer_r, Color32::from_rgb(34, 40, 52));
    ui.painter()
        .circle_stroke(c, outer_r, Stroke::new(1.1_f32, Color32::from_rgb(110, 122, 145)));

    let ap_r = outer_r * 0.78;
    ui.painter()
        .circle_filled(c, ap_r, Color32::from_rgb(24, 108, 110));

    // 6 layered iris aperture blade seams framing a hexagonal optical center
    let hole_r = outer_r * 0.34;
    let mut hex_pts = Vec::with_capacity(6);
    let blade_stroke = Stroke::new(1.1_f32, Color32::from_rgb(12, 16, 22));
    for k in 0..6 {
        let a0 = (k as f32) * std::f32::consts::FRAC_PI_3 - 0.15;
        let p0 = Pos2::new(c.x + hole_r * a0.cos(), c.y + hole_r * a0.sin());
        hex_pts.push(p0);
        let a_edge = a0 + 0.85;
        let p_out = Pos2::new(c.x + ap_r * a_edge.cos(), c.y + ap_r * a_edge.sin());
        ui.painter().line_segment([p0, p_out], blade_stroke);
    }
    ui.painter().add(egui::Shape::convex_polygon(
        hex_pts,
        Color32::from_rgb(10, 22, 30),
        blade_stroke,
    ));

    // Teal inner bezel
    ui.painter()
        .circle_stroke(c, ap_r, Stroke::new(1.1_f32, Color32::from_rgb(45, 212, 191)));

    // Front half of amber orbital ring
    ui.painter().add(egui::Shape::line(front_ring, ring_stroke));
}

/// Paints the "RUST'O'RAMA" wordmark in a Futurama-inspired retro-futuristic yellow/red-orange style.
pub fn draw_rustorama_wordmark(ui: &mut egui::Ui) {
    let font = FontId::new(17.5, FontFamily::Name("futurama".into()));
    let text = "RUST'O'RAMA";
    let galley = ui.painter().layout_no_wrap(
        text.to_owned(),
        font.clone(),
        Color32::from_rgb(250, 204, 21),
    );
    let size = galley.size() + egui::vec2(4.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let base = Pos2::new(rect.left() + 1.0, rect.center().y);

    // Retro red-orange drop shadow / outline (signature Futurama title palette)
    let shadow_color = Color32::from_rgb(220, 38, 38);
    let outline_color = Color32::from_rgb(154, 52, 18);
    ui.painter().text(
        base + egui::vec2(1.8, 1.8),
        Align2::LEFT_CENTER,
        text,
        font.clone(),
        shadow_color,
    );
    ui.painter().text(
        base + egui::vec2(-0.8, -0.6),
        Align2::LEFT_CENTER,
        text,
        font.clone(),
        outline_color,
    );
    // Bright retro-gold main face
    ui.painter().text(
        base,
        Align2::LEFT_CENTER,
        text,
        font,
        Color32::from_rgb(253, 224, 71),
    );
}
