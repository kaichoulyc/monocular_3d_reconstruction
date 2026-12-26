//! Scene Effects & Multi-Item 3D Prop Transform panel matching
//! `frontend/src/components/studio/EffectsPanel.jsx`.

use egui::{Align, Button, Color32, Layout, RichText};
use splat_bridge::ExtractPropsRequest;
use splat_render::LightEmitter;

use crate::state::{AppState, WorkerCommand};
use crate::theme::{card_frame, dock_label, StudioPalette};
use crate::ui::video_panel::render_video_panel;
use crate::worker::WorkerHandle;

pub const LIGHT_PRESETS: &[(&str, &str)] = &[
    ("lantern_flicker", "Lantern Flicker"),
    ("headlight_flare", "Headlight Flare"),
    ("taillight_glow", "Taillight Glow"),
    ("streetlight_shimmer", "Streetlight Shimmer"),
    ("traffic_blink", "Traffic Blink"),
    ("steady", "Steady"),
];

pub const LIGHT_KINDS: &[(&str, &str)] = &[
    ("headlight", "Headlight"),
    ("lantern", "Lantern"),
    ("taillight", "Taillight"),
    ("streetlight", "Streetlight"),
    ("traffic_light", "Traffic Light"),
];

/// Apply `EffectsPanel.jsx`'s `KIND_DEFAULT_PATCH` defaults for `kind` to `light`.
pub fn apply_light_kind_defaults(light: &mut LightEmitter, kind: &str) {
    light.kind = kind.to_string();
    match kind {
        "headlight" => {
            light.preset = "headlight_flare".to_string();
            light.cone = true;
            light.cone_length_m = 11.0;
            light.cone_angle_rad = 0.42;
            light.ray_intensity = 1.25;
            light.ray_speed = 1.0;
            light.halo_size = 3.2;
        }
        "lantern" => {
            light.preset = "lantern_flicker".to_string();
            light.cone = false;
            light.halo_size = 3.0;
        }
        "taillight" => {
            light.preset = "taillight_glow".to_string();
            light.cone = false;
            light.halo_size = 2.6;
        }
        "streetlight" => {
            light.preset = "streetlight_shimmer".to_string();
            light.cone = true;
            light.cone_length_m = 10.0;
            light.cone_angle_rad = 0.45;
            light.ray_intensity = 1.0;
            light.ray_speed = 1.0;
            light.halo_size = 3.4;
        }
        "traffic_light" => {
            light.preset = "traffic_blink".to_string();
            light.cone = false;
            light.halo_size = 2.4;
        }
        _ => {}
    }
}

/// Generate a collision-free light emitter ID (`light_1`, `light_2`, ...).
pub fn next_light_id(lights: &[LightEmitter]) -> String {
    let mut n = 1usize;
    loop {
        let candidate = format!("light_{n}");
        if !lights.iter().any(|l| l.id == candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// Construct a new manual [`LightEmitter`] initialized with `KIND_DEFAULT_PATCH` for `kind`.
pub fn make_default_light(id: String, kind: &str, position_cv: [f32; 3]) -> LightEmitter {
    let (color_rgb, radius_m, intensity, amplitude, speed) = match kind {
        "headlight" => ([1.0, 0.96, 0.86], 1.0, 1.3, 0.32, 2.0),
        "lantern" => ([1.0, 0.42, 0.16], 1.0, 1.3, 0.38, 2.0),
        "taillight" => ([1.0, 0.14, 0.1], 0.8, 1.25, 0.28, 1.0),
        "streetlight" => ([1.0, 0.88, 0.65], 1.2, 1.25, 0.22, 1.0),
        "traffic_light" => ([0.2, 1.0, 0.35], 0.8, 1.3, 0.4, 1.0),
        _ => ([1.0, 0.6, 0.25], 1.0, 1.2, 0.25, 1.0),
    };
    let mut light = LightEmitter {
        id,
        kind: kind.to_string(),
        preset: "lantern_flicker".to_string(),
        position_cv,
        color_rgb,
        radius_m,
        intensity,
        amplitude,
        speed,
        phase: 0.0,
        halo_size: 2.0,
        cone: false,
        cone_length_m: 8.0,
        cone_angle_rad: 0.35,
        cone_yaw_deg: 0.0,
        cone_pitch_deg: 0.0,
        ray_intensity: 1.0,
        ray_speed: 1.0,
        enabled: true,
        source_label: "manual".to_string(),
    };
    apply_light_kind_defaults(&mut light, kind);
    light
}

/// Render the Hybrid 3D Scene Effects, Lighting, Multi-Item Prop Transform, Water/Mist/Wind, and Camera Motion panel.
pub fn render_effects_panel(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    flow_brush_open: &mut bool,
) {
    let bridge_ok = state.bridge_ready();
    let scene_ref = state.hybrid_ui.bridge_scene_ref.clone();
    let local_scene_dir = state
        .hybrid_ui
        .scene_json_path
        .as_ref()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));

    // Playback & Save row
    ui.horizontal(|ui| {
        let play_lbl = if state.hybrid_ui.playing {
            "Pause"
        } else {
            "Play"
        };
        if ui.button(play_lbl).clicked() {
            state.hybrid_ui.playing = !state.hybrid_ui.playing;
        }
        if ui.button("Save Effects").clicked() {
            if let Some(dir) = &local_scene_dir {
                worker.send(WorkerCommand::SaveLocalEffects {
                    scene_dir: dir.clone(),
                    effects: state.hybrid_ui.effects.clone(),
                });
            }
            if bridge_ok {
                if let Some(sref) = &scene_ref {
                    worker.send(WorkerCommand::BridgeSaveEffects {
                        url: state.bridge_url.clone(),
                        scene_ref: sref.clone(),
                        effects: state.hybrid_ui.effects.clone(),
                    });
                }
            }
        }
    });

    ui.add_space(8.0);
    ui.separator();
    ui.add_space(6.0);

    // ─── Lights & Volumetric Rays ───────────────────────────────────────────
    ui.horizontal(|ui| {
        dock_label(ui, pal, "Lights & Rays");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button("+ Light").clicked() {
                let id = next_light_id(&state.hybrid_ui.effects.lights);
                let z = state.hybrid_ui.home_pivot_depth_m.max(8.0);
                let light = make_default_light(
                    id.clone(),
                    &state.hybrid_ui.place_light_kind,
                    [0.0, 0.0, z],
                );
                state.hybrid_ui.effects.lights.push(light);
                state.hybrid_ui.selected_light_id = Some(id);
            }
            if ui
                .add_enabled(
                    bridge_ok && scene_ref.is_some(),
                    Button::new("Auto Lights").small(),
                )
                .on_disabled_hover_text("Requires local Python/CUDA bridge")
                .clicked()
            {
                if let Some(sref) = &scene_ref {
                    worker.send(WorkerCommand::BridgeAutoLights {
                        url: state.bridge_url.clone(),
                        scene_ref: sref.clone(),
                    });
                }
            }
        });
    });

    ui.horizontal(|ui| {
        let selected_kind_lbl = LIGHT_KINDS
            .iter()
            .find(|(id, _)| *id == state.hybrid_ui.place_light_kind)
            .map(|(_, l)| *l)
            .unwrap_or(&state.hybrid_ui.place_light_kind);
        egui::ComboBox::from_id_salt("place_light_kind")
            .selected_text(selected_kind_lbl)
            .width(104.0)
            .show_ui(ui, |ui| {
                for &(id, lbl) in LIGHT_KINDS {
                    if ui
                        .selectable_label(state.hybrid_ui.place_light_kind == id, lbl)
                        .clicked()
                    {
                        state.hybrid_ui.place_light_kind = id.to_string();
                    }
                }
            });
        let place_lbl = if state.hybrid_ui.placing_light {
            "Click 3D…"
        } else {
            "Place Light"
        };
        let place_btn = Button::new(RichText::new(place_lbl).size(11.0).color(
            if state.hybrid_ui.placing_light {
                pal.accent
            } else {
                pal.text
            },
        ))
        .fill(if state.hybrid_ui.placing_light {
            pal.accent_soft
        } else {
            pal.panel
        });
        if ui
            .add(place_btn)
            .on_hover_text("Click in the Hybrid 3D viewport to place a light")
            .clicked()
        {
            state.hybrid_ui.placing_light = !state.hybrid_ui.placing_light;
        }
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Boost").size(11.0).color(pal.muted));
        ui.add(egui::Slider::new(
            &mut state.hybrid_ui.effects.light_boost,
            0.1..=3.0,
        ));
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Ray Speed").size(11.0).color(pal.muted));
        ui.add(egui::Slider::new(
            &mut state.hybrid_ui.effects.ray_speed,
            0.0..=4.0,
        ));
    });

    let mut remove_light_idx: Option<usize> = None;
    for (idx, light) in state.hybrid_ui.effects.lights.iter_mut().enumerate() {
        let selected = state.hybrid_ui.selected_light_id.as_deref() == Some(light.id.as_str());
        card_frame(pal, selected).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut light.enabled, "");
                if ui
                    .selectable_label(selected, RichText::new(&light.id).size(11.0))
                    .clicked()
                {
                    state.hybrid_ui.selected_light_id = Some(light.id.clone());
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("×").clicked() {
                        remove_light_idx = Some(idx);
                    }
                    let mut rgb = [
                        (light.color_rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (light.color_rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (light.color_rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
                    ];
                    if ui.color_edit_button_srgb(&mut rgb).changed() {
                        light.color_rgb = [
                            f32::from(rgb[0]) / 255.0,
                            f32::from(rgb[1]) / 255.0,
                            f32::from(rgb[2]) / 255.0,
                        ];
                    }
                });
            });
            if selected {
                ui.horizontal(|ui| {
                    let kind_lbl = LIGHT_KINDS
                        .iter()
                        .find(|(id, _)| *id == light.kind)
                        .map(|(_, l)| *l)
                        .unwrap_or(&light.kind);
                    egui::ComboBox::from_id_salt(("light_kind", idx))
                        .selected_text(kind_lbl)
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for &(id, lbl) in LIGHT_KINDS {
                                if ui.selectable_label(light.kind == id, lbl).clicked() {
                                    apply_light_kind_defaults(light, id);
                                }
                            }
                        });
                    egui::ComboBox::from_id_salt(("light_preset", idx))
                        .selected_text(
                            LIGHT_PRESETS
                                .iter()
                                .find(|(id, _)| *id == light.preset)
                                .map(|(_, l)| *l)
                                .unwrap_or(&light.preset),
                        )
                        .width(126.0)
                        .show_ui(ui, |ui| {
                            for &(id, lbl) in LIGHT_PRESETS {
                                if ui.selectable_label(light.preset == id, lbl).clicked() {
                                    light.preset = id.to_string();
                                }
                            }
                        });
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Pos").size(10.5).color(pal.muted));
                    ui.label(RichText::new("X").size(9.5).color(pal.muted));
                    ui.add(
                        egui::DragValue::new(&mut light.position_cv[0])
                            .speed(0.1)
                            .max_decimals(2),
                    );
                    ui.label(RichText::new("Y").size(9.5).color(pal.muted));
                    ui.add(
                        egui::DragValue::new(&mut light.position_cv[1])
                            .speed(0.1)
                            .max_decimals(2),
                    );
                    ui.label(RichText::new("Z").size(9.5).color(pal.muted));
                    ui.add(
                        egui::DragValue::new(&mut light.position_cv[2])
                            .speed(0.1)
                            .max_decimals(2),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Int").size(10.5).color(pal.muted));
                    ui.add(egui::Slider::new(&mut light.intensity, 0.0..=4.0));
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Pulse").size(10.5).color(pal.muted));
                    ui.add(egui::Slider::new(&mut light.amplitude, 0.0..=0.85));
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Speed").size(10.5).color(pal.muted));
                    ui.add(
                        egui::Slider::new(&mut light.speed, 1.0..=4.0)
                            .step_by(1.0)
                            .suffix("×"),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Radius").size(10.5).color(pal.muted));
                    ui.add(egui::Slider::new(&mut light.radius_m, 0.2..=6.0).suffix(" m"));
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Halo").size(10.5).color(pal.muted));
                    ui.add(egui::Slider::new(&mut light.halo_size, 0.5..=6.0));
                });
                ui.checkbox(&mut light.cone, "Volumetric Cone");
                if light.cone {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Len").size(10.5).color(pal.muted));
                        ui.add(
                            egui::Slider::new(&mut light.cone_length_m, 1.0..=30.0).suffix(" m"),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Spread").size(10.5).color(pal.muted));
                        let mut spread_deg = light.cone_angle_rad.to_degrees().clamp(8.0, 55.0);
                        if ui
                            .add(egui::Slider::new(&mut spread_deg, 8.0..=55.0).suffix("°"))
                            .changed()
                        {
                            light.cone_angle_rad = spread_deg.to_radians();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ray").size(10.5).color(pal.muted));
                        ui.add(egui::Slider::new(&mut light.ray_intensity, 0.0..=3.0));
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ray Spd").size(10.5).color(pal.muted));
                        ui.add(egui::Slider::new(&mut light.ray_speed, 0.0..=4.0).suffix("×"));
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Yaw").size(10.5).color(pal.muted));
                        ui.add(
                            egui::Slider::new(&mut light.cone_yaw_deg, -180.0..=180.0).suffix("°"),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Pitch").size(10.5).color(pal.muted));
                        ui.add(
                            egui::Slider::new(&mut light.cone_pitch_deg, -60.0..=60.0).suffix("°"),
                        );
                    });
                }
            }
        });
        ui.add_space(2.0);
    }
    if let Some(i) = remove_light_idx {
        let removed_id = state.hybrid_ui.effects.lights.remove(i).id;
        if state.hybrid_ui.selected_light_id.as_deref() == Some(removed_id.as_str()) {
            state.hybrid_ui.selected_light_id = None;
        }
    }

    // ─── Multi-Item 3D Prop Transform (Bridge) ──────────────────────────────
    ui.add_space(8.0);
    ui.separator();
    ui.add_space(6.0);
    dock_label(ui, pal, "3D Prop Transform (Bridge)");
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.hybrid_ui.draft_prompt)
                .desired_width(178.0)
                .hint_text("e.g. red paper lantern"),
        );
        if ui.small_button("Add").clicked() {
            let trimmed = state.hybrid_ui.draft_prompt.trim().to_string();
            if !trimmed.is_empty() && !state.hybrid_ui.prompt_list.contains(&trimmed) {
                state.hybrid_ui.prompt_list.push(trimmed);
                state.hybrid_ui.draft_prompt.clear();
            }
        }
    });
    if !state.hybrid_ui.prompt_list.is_empty() {
        let mut drop_idx = None;
        ui.horizontal_wrapped(|ui| {
            for (i, p) in state.hybrid_ui.prompt_list.iter().enumerate() {
                if ui.small_button(format!("{p} ×")).clicked() {
                    drop_idx = Some(i);
                }
            }
        });
        if let Some(i) = drop_idx {
            state.hybrid_ui.prompt_list.remove(i);
        }
    }
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.hybrid_ui.prop_mode,
            "unique".to_string(),
            "Unique",
        );
        ui.selectable_value(
            &mut state.hybrid_ui.prop_mode,
            "instanced".to_string(),
            "Instanced",
        );
        ui.checkbox(&mut state.hybrid_ui.prop_cutout, "Cutout");
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Max/prompt").size(10.5).color(pal.muted));
        ui.add(egui::DragValue::new(&mut state.hybrid_ui.prop_max_per_prompt).range(1..=24));
        if state.hybrid_ui.prop_mode == "instanced" {
            ui.label(RichText::new("Heroes").size(10.5).color(pal.muted));
            ui.add(egui::DragValue::new(&mut state.hybrid_ui.prop_heroes).range(1..=6));
        }
    });
    ui.horizontal(|ui| {
        if ui
            .add_enabled(
                bridge_ok && scene_ref.is_some() && !state.hybrid_ui.prompt_list.is_empty(),
                Button::new("Extract Props"),
            )
            .on_disabled_hover_text("Requires local Python/CUDA bridge with SAM 3D")
            .clicked()
        {
            if let Some(sref) = &scene_ref {
                worker.send(WorkerCommand::BridgeExtractProps {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                    req: ExtractPropsRequest {
                        prompts: state.hybrid_ui.prompt_list.clone(),
                        mode: state.hybrid_ui.prop_mode.clone(),
                        heroes: state.hybrid_ui.prop_heroes,
                        max_per_prompt: state.hybrid_ui.prop_max_per_prompt,
                        cutout_inpaint: state.hybrid_ui.prop_cutout,
                    },
                });
            }
        }
        if ui
            .add_enabled(
                bridge_ok && scene_ref.is_some(),
                Button::new("Cutout Street").small(),
            )
            .clicked()
        {
            if let Some(sref) = &scene_ref {
                worker.send(WorkerCommand::BridgeCutoutInpaint {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                });
            }
        }
        if state.hybrid_ui.street_has_backup
            && ui
                .add_enabled(
                    bridge_ok && scene_ref.is_some(),
                    Button::new("Restore").small(),
                )
                .clicked()
        {
            if let Some(sref) = &scene_ref {
                worker.send(WorkerCommand::BridgeRestoreStreet {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                });
            }
        }
    });

    // ─── Water FX & Mist & Wind Sway ────────────────────────────────────────
    ui.add_space(8.0);
    ui.separator();
    ui.add_space(6.0);
    dock_label(ui, pal, "Water, Mist & Wind");
    ui.add_space(4.0);

    ui.checkbox(&mut state.hybrid_ui.effects.water.enabled, "Water Flow FX");
    ui.horizontal(|ui| {
        if ui.small_button("Flow Brush…").clicked() {
            *flow_brush_open = true;
        }
        if ui
            .add_enabled(
                bridge_ok && scene_ref.is_some(),
                Button::new("Auto Water").small(),
            )
            .clicked()
        {
            if let Some(sref) = &scene_ref {
                worker.send(WorkerCommand::BridgeAutoWater {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                });
            }
        }
        if ui
            .add_enabled(
                bridge_ok && scene_ref.is_some(),
                Button::new("AI Flow").small(),
            )
            .clicked()
        {
            if let Some(sref) = &scene_ref {
                worker.send(WorkerCommand::BridgeAiWaterFlow {
                    url: state.bridge_url.clone(),
                    scene_ref: sref.clone(),
                });
            }
        }
    });
    if state.hybrid_ui.effects.water.enabled {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Speed").size(10.5).color(pal.muted));
            ui.add(egui::Slider::new(
                &mut state.hybrid_ui.effects.water.speed,
                0.2..=4.0,
            ));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Amp").size(10.5).color(pal.muted));
            ui.add(egui::Slider::new(
                &mut state.hybrid_ui.effects.water.amplitude,
                0.0..=2.0,
            ));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new("Shimmer").size(10.5).color(pal.muted));
            ui.add(egui::Slider::new(
                &mut state.hybrid_ui.effects.water.shimmer,
                0.0..=1.5,
            ));
        });
    }

    ui.add_space(4.0);
    ui.checkbox(
        &mut state.hybrid_ui.effects.mist.enabled,
        "Atmospheric Mist",
    );
    if state.hybrid_ui.effects.mist.enabled {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Density").size(10.5).color(pal.muted));
            ui.add(egui::Slider::new(
                &mut state.hybrid_ui.effects.mist.density,
                0.0..=1.0,
            ));
        });
    }

    ui.horizontal(|ui| {
        ui.label(RichText::new("Wind Sway").size(10.5).color(pal.muted));
        ui.add(egui::Slider::new(
            &mut state.hybrid_ui.effects.wind_sway,
            0.0..=2.5,
        ));
    });
    if !bridge_ok {
        ui.label(
            RichText::new("Bridge offline — local Flow Brush & effects still save to disk.")
                .size(9.5)
                .color(Color32::from_rgb(139, 147, 161)),
        );
    }

    // Embedded C2 Camera Motion & MP4 Export
    ui.add_space(10.0);
    ui.separator();
    ui.add_space(8.0);
    render_video_panel(ui, pal, state, worker, true);
}
