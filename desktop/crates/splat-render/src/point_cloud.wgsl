const PI: f32 = 3.14159265;

const OP_DECIMATE: u32 = 1u;
const OP_MORPH: u32 = 2u;
const OP_LEAK: u32 = 3u;
const OP_NOISE: u32 = 4u;
const OP_WIND: u32 = 5u;

struct ModifierSlot {
    // x=op_code, y=aux_u32_0 (stagger_mode / endpoint_lock / mid_bell), z/w=reserved
    header: vec4<u32>,
    params_0: vec4<f32>,
    params_1: vec4<f32>,
    params_2: vec4<f32>,
};

struct Uniforms {
    world_to_camera_c0: vec4<f32>,
    world_to_camera_c1: vec4<f32>,
    world_to_camera_c2: vec4<f32>,
    camera_pos_and_focal: vec4<f32>,
    // x=vw, y=vh, z=target_is_srgb (0/1), w=endpoint_lock_override (-1=slot, 0=off, 1=on)
    frame_and_flags: vec4<f32>,
    // x=progress [0..1], y=time_s, z=loop_duration_s, w=modifier_count
    timing: vec4<f32>,
    // x=size_px, y=motion_size_scale, z=softness, w=bokeh_near_boost
    style_0: vec4<f32>,
    // xyz=bg_rgb (sRGB), w=glow_boost
    style_1: vec4<f32>,
    modifiers: array<ModifierSlot, 8>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> cloud_a_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cloud_a_col: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cloud_b_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> cloud_b_col: array<vec4<f32>>;

struct PointVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) cam_z: f32,
};

struct WboitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: vec4<f32>,
};

fn cull_point() -> PointVertexOut {
    var out: PointVertexOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0, 0.0);
    out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.cam_z = 1.0;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow(max((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(1e-6)), vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let l = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = l * 12.92;
    let high = 1.055 * pow(max(l, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}

fn srgb_to_linear_hdr(c: vec3<f32>) -> vec3<f32> {
    let raw = max(c, vec3<f32>(0.0));
    let peak = max(max(raw.r, raw.g), max(raw.b, 1.0));
    return srgb_to_linear(raw / peak) * peak;
}

fn trig_potential(p: vec3<f32>) -> vec3<f32> {
    let a = sin(p.yzx + vec3<f32>(1.7, 9.2, 4.3))
        * cos(p.zxy * 1.3 + vec3<f32>(2.8, 0.7, 6.1));
    let b = sin(p.zxy * 2.13 + vec3<f32>(5.1, 3.4, 8.2))
        * cos(p.yzx * 1.91 + vec3<f32>(4.2, 7.6, 1.5))
        * 0.5;
    return a + b;
}

fn curl_noise(p: vec3<f32>) -> vec3<f32> {
    let e = 0.08;
    let dx = trig_potential(p + vec3<f32>(e, 0.0, 0.0))
        - trig_potential(p - vec3<f32>(e, 0.0, 0.0));
    let dy = trig_potential(p + vec3<f32>(0.0, e, 0.0))
        - trig_potential(p - vec3<f32>(0.0, e, 0.0));
    let dz = trig_potential(p + vec3<f32>(0.0, 0.0, e))
        - trig_potential(p - vec3<f32>(0.0, 0.0, e));
    let inv = 0.5 / e;
    let raw = vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) * inv;
    return clamp(raw * 0.35, vec3<f32>(-1.5), vec3<f32>(1.5));
}

fn quad_corner(vertex_index: u32) -> vec2<f32> {
    switch vertex_index {
        case 0u: { return vec2<f32>(-1.0, -1.0); }
        case 1u: { return vec2<f32>(1.0, -1.0); }
        case 2u: { return vec2<f32>(-1.0, 1.0); }
        case 3u: { return vec2<f32>(-1.0, 1.0); }
        case 4u: { return vec2<f32>(1.0, -1.0); }
        default: { return vec2<f32>(1.0, 1.0); }
    }
}

fn morph_stagger_01(mode: u32, pos_a: vec3<f32>, col_a: vec3<f32>, seed: f32) -> f32 {
    switch mode {
        case 1u: { return clamp((pos_a.z - 1.0) / 5.0, 0.0, 1.0); }
        case 2u: { return 1.0 - clamp((pos_a.z - 1.0) / 5.0, 0.0, 1.0); }
        case 3u: { return clamp(length(pos_a.xy / max(pos_a.z, 0.1)) * 1.25, 0.0, 1.0); }
        case 4u: { return clamp(dot(col_a, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0); }
        case 5u: { return seed; }
        default: { return 0.0; }
    }
}

fn effective_lock(slot_flag: u32, override_flag: f32) -> bool {
    return select(slot_flag > 0u, override_flag > 0.5, override_flag > -0.5);
}

fn soft_disc_alpha(local: vec2<f32>, softness: f32, opacity: f32) -> f32 {
    let r2 = dot(local, local);
    if r2 > 1.0 {
        return 0.0;
    }
    let soft = clamp(softness, 0.0, 1.0);
    let rim = 1.0 - smoothstep(mix(0.65, 0.15, soft), 1.0, r2);
    let gauss = exp(-r2 * mix(0.8, 3.8, soft)) * (1.0 - smoothstep(0.75, 1.0, r2));
    let shape = mix(rim, gauss, soft);
    return clamp(shape * opacity, 0.0, 0.99);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> PointVertexOut {
    let pos_a = cloud_a_pos[instance_index];
    let col_a = cloud_a_col[instance_index];
    let pos_b = cloud_b_pos[instance_index];
    let col_b = cloud_b_col[instance_index];

    var pos = pos_a.xyz;
    var rgb = col_a.rgb;
    var edge = clamp(pos_a.w, 0.0, 1.0);
    let seed = clamp(col_a.w, 0.0, 1.0);
    var alpha_mul = 1.0;
    var motion = 0.0;

    let progress = clamp(u.timing.x, 0.0, 1.0);
    let time_s = u.timing.y;
    let loop_dur = max(u.timing.z, 0.5);
    let mod_count = min(u32(max(u.timing.w, 0.0) + 0.5), 8u);
    let lock_override = u.frame_and_flags.w;
    let global_bell = select(max(sin(progress * PI), 0.0), 0.0, progress <= 0.0 || progress >= 1.0);

    for (var i = 0u; i < mod_count; i = i + 1u) {
        let slot = u.modifiers[i];
        let op = slot.header.x;

        if op == OP_DECIMATE {
            let density = clamp(slot.params_0.x, 0.0, 1.0);
            let edge_preserve = clamp(slot.params_0.y, 0.0, 1.0);
            let keep_prob = mix(density, 1.0, edge_preserve * edge);
            if seed > keep_prob {
                return cull_point();
            }
        } else if op == OP_MORPH {
            let stagger_amt = clamp(slot.params_0.x, 0.0, 0.7);
            let s01 = morph_stagger_01(slot.header.y, pos_a.xyz, col_a.rgb, seed);
            let delay = s01 * stagger_amt;
            let span = max(1.0 - stagger_amt, 0.05);
            let t_lin = clamp((progress - delay) / span, 0.0, 1.0);
            let t_local = t_lin * t_lin * t_lin * (t_lin * (t_lin * 6.0 - 15.0) + 10.0);
            let arc_bell = select(
                max(sin(t_local * PI), 0.0),
                0.0,
                t_local <= 0.0 || t_local >= 1.0,
            );

            pos = mix(pos, pos_b.xyz, t_local);
            pos.z += slot.params_0.y * arc_bell;
            let ang = slot.params_0.z * arc_bell;
            let ca = cos(ang);
            let sa = sin(ang);
            pos = vec3<f32>(pos.x * ca - pos.y * sa, pos.x * sa + pos.y * ca, pos.z);
            edge = mix(edge, clamp(pos_b.w, 0.0, 1.0), t_local);
            motion = max(motion, arc_bell);

            let mid_desat = clamp(slot.params_0.w, 0.0, 1.0);
            let mid_tint = slot.params_1.xyz;
            let mid_bright = max(slot.params_1.w, 0.0);
            let ret_start = clamp(slot.params_2.x, 0.05, 0.99);
            let base_rgb = mix(rgb, col_b.rgb, t_local);
            let luma = dot(base_rgb, vec3<f32>(0.299, 0.587, 0.114));
            let desat_rgb = mix(base_rgb, vec3<f32>(luma) * mid_tint, mid_desat) * mid_bright;
            let enter_end = max(ret_start * 0.5, 0.05);
            let stage_in = smoothstep(0.0, enter_end, t_local);
            let stage_out = 1.0 - smoothstep(ret_start, 1.0, t_local);
            let desat_w = select(stage_in * stage_out, 0.0, t_local <= 0.0 || t_local >= 1.0);
            rgb = mix(base_rgb, clamp(desat_rgb, vec3<f32>(0.0), vec3<f32>(2.0)), desat_w);
        } else if op == OP_LEAK {
            let frac = clamp(slot.params_0.x, 0.0, 1.0);
            let edge_bias = clamp(slot.params_0.y, 0.0, 1.0);
            let dist = max(slot.params_0.z, 0.0);
            let speed = max(slot.params_0.w, 0.0);
            let leak_dir = slot.params_1.xyz;
            let curl_str = max(slot.params_1.w, 0.0);
            let fade_out = clamp(slot.params_2.x, 0.0, 1.0);
            let env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            let sel_thresh = clamp(frac * mix(1.0, 0.2 + 1.8 * edge, edge_bias), 0.0, 1.0);
            if seed < sel_thresh && env > 1e-6 && dist > 1e-6 {
                let cyc = max(1.0, round(speed * loop_dur * 0.25));
                let phase = fract((time_s / loop_dur) * cyc + seed);
                let life = phase * env;
                let curl_p = pos * 1.1 + vec3<f32>(0.0, time_s * speed * 0.4, seed * 7.3);
                let curl = curl_noise(curl_p);
                pos += leak_dir * (dist * life) + curl * (curl_str * dist * life);
                alpha_mul *= clamp(1.0 - fade_out * life, 0.0, 1.0);
                motion = max(motion, life);
            }
        } else if op == OP_NOISE {
            let amp = slot.params_0.x;
            let freq = max(slot.params_0.y, 0.01);
            let speed = slot.params_0.z;
            let env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            if env > 1e-6 && abs(amp) > 1e-6 {
                let t_off = vec3<f32>(
                    time_s * speed * 0.65,
                    -time_s * speed * 0.43,
                    time_s * speed * 0.31,
                );
                let disp = curl_noise(pos * freq + t_off) * (amp * env);
                pos += disp;
                motion = max(motion, clamp(length(disp) * 2.0, 0.0, 1.0));
            }
        } else if op == OP_WIND {
            let wind_dir = slot.params_0.xyz;
            let strength = slot.params_0.w;
            let turb = max(slot.params_1.x, 0.0);
            let env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            if env > 1e-6 && abs(strength) > 1e-6 {
                let gust = 0.75 + 0.25 * sin(time_s * 1.4 + pos.x * 0.7 + pos.z * 0.35);
                let turb_p = pos * 0.85 + vec3<f32>(-time_s * 0.7, seed * 3.1, 0.0);
                let turb_vec = curl_noise(turb_p) * turb;
                let disp = (wind_dir * gust + turb_vec) * (strength * env);
                pos += disp;
                motion = max(motion, clamp(length(disp) * 1.5, 0.0, 1.0));
            }
        }
    }

    if alpha_mul < (1.0 / 255.0) {
        return cull_point();
    }

    let world_to_camera = mat3x3<f32>(
        u.world_to_camera_c0.xyz,
        u.world_to_camera_c1.xyz,
        u.world_to_camera_c2.xyz,
    );
    let cam_pos = u.camera_pos_and_focal.xyz;
    let focal = max(u.camera_pos_and_focal.w, 1.0);
    let frame = max(u.frame_and_flags.xy, vec2<f32>(1.0, 1.0));

    let p_cam = world_to_camera * (pos - cam_pos);
    if p_cam.z < 0.05 {
        return cull_point();
    }

    // Resolution-independent dot sizing relative to canonical 1080px vertical reference.
    let ref_scale = frame.y / 1080.0;
    let near_factor = clamp((3.0 - p_cam.z) / 2.2, 0.0, 1.0);
    let bokeh_mul = 1.0 + max(u.style_0.w, 0.0) * near_factor;
    let motion_mul = mix(1.0, max(u.style_0.y, 0.1), clamp(motion, 0.0, 1.0));
    let raw_r_px = max(u.style_0.x, 0.1) * ref_scale * bokeh_mul * motion_mul;
    let drawn_r_px = min(max(raw_r_px, 0.75), 128.0);
    let aa_fade = clamp(raw_r_px / max(drawn_r_px, 1e-6), 0.25, 1.0);

    let center_px = p_cam.xy * (focal / p_cam.z);
    let half_frame = frame * 0.5;
    if abs(center_px.x) - drawn_r_px > half_frame.x
        || abs(center_px.y) - drawn_r_px > half_frame.y
    {
        return cull_point();
    }

    let corner = quad_corner(vertex_index);
    let pixel = center_px + corner * drawn_r_px;
    let ndc = (pixel / frame) * vec2<f32>(2.0, -2.0);

    var out: PointVertexOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local = corner;
    out.color = vec4<f32>(max(rgb, vec3<f32>(0.0)), clamp(alpha_mul * aa_fade, 0.0, 1.0));
    out.cam_z = p_cam.z;
    return out;
}

@fragment
fn fs_wboit_accum(in: PointVertexOut) -> WboitOut {
    let alpha = soft_disc_alpha(in.local, u.style_0.z, in.color.a);
    if alpha < (1.0 / 255.0) {
        discard;
    }
    let rgb_lin = min(
        srgb_to_linear_hdr(in.color.rgb) * max(u.style_1.w, 0.0),
        vec3<f32>(4.0),
    );
    let z_norm = max(in.cam_z, 0.1) / 3.0;
    // Scale weights down so dense overlaps stay well inside Rgba16Float (max 65504)
    // while keeping far-depth weights safely above f16 min normal (~6.1e-5).
    let depth_w = clamp(0.02 / (0.05 + pow(max(z_norm, 1e-4), 2.2)), 0.001, 0.4);
    let weight = alpha * depth_w;
    var out: WboitOut;
    out.accum = vec4<f32>(rgb_lin * weight, weight);
    out.reveal = vec4<f32>(alpha, alpha, alpha, alpha);
    return out;
}

@fragment
fn fs_additive(in: PointVertexOut) -> @location(0) vec4<f32> {
    let alpha = soft_disc_alpha(in.local, u.style_0.z, in.color.a);
    if alpha < (1.0 / 255.0) {
        discard;
    }
    let boost = max(u.style_1.w, 0.0);
    // Always accumulate in linear HDR into Rgba16Float so sRGB preview and Unorm export match.
    let rgb_lin = min(srgb_to_linear_hdr(in.color.rgb) * (alpha * boost), vec3<f32>(16.0));
    return vec4<f32>(rgb_lin, alpha);
}
