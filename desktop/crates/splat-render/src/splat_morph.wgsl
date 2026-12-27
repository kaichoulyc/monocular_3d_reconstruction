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
    // x=bookend_intensity [0..1], y=near_plane, z=0, w=0
    timing_extra: vec4<f32>,
    // x=size_px, y=motion_size_scale, z=softness, w=bokeh_near_boost
    style_0: vec4<f32>,
    // x=bokeh_blend [0..1], y=use_mip_comp_a, z=use_mip_comp_b, w=blend_mode (0=SoftSolid, 1=AdditiveGlow)
    style_0_extra: vec4<f32>,
    // xyz=bg_rgb (sRGB), w=glow_boost
    style_1: vec4<f32>,
    // xyz=sh_scales_a, w=ewa_filter_a
    scene_a: vec4<f32>,
    // xyz=sh_scales_b, w=ewa_filter_b
    scene_b: vec4<f32>,
    // x=sh_degree, y=sh_stride, z=splat_count, w=reserved
    sh_meta: vec4<u32>,
    modifiers: array<ModifierSlot, 8>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> a_pos_alpha_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> a_geom_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b_pos_alpha_buf: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> b_geom_buf: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> pair_meta_buf: array<vec4<f32>>;
// Packed SH bands per scene (`band * u.sh_meta.y + idx`) keeps vertex-stage storage buffers at 7 (<= 8 WebGPU baseline).
@group(0) @binding(6) var<storage, read> a_sh_packed_buf: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> b_sh_packed_buf: array<vec4<u32>>;

struct SplatInstance {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) sort_index: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec2<f32>, // x=bokeh, y=max_sigma
};

fn unpack_snorm4x8u(p: u32) -> vec4<f32> {
    let raw = vec4<f32>(
        f32(p & 0xFFu),
        f32((p >> 8u) & 0xFFu),
        f32((p >> 16u) & 0xFFu),
        f32((p >> 24u) & 0xFFu),
    );
    return (raw - 128.0) / 127.0;
}

fn decode_quat(p: u32) -> vec4<f32> {
    let largest = (p >> 30u) & 3u;
    let a = (f32(p & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
    let b = (f32((p >> 10u) & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
    let c = (f32((p >> 20u) & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
    let w = sqrt(max(0.0, 1.0 - (a * a + b * b + c * c)));
    if largest == 0u {
        return vec4<f32>(w, a, b, c);
    }
    if largest == 1u {
        return vec4<f32>(a, w, b, c);
    }
    if largest == 2u {
        return vec4<f32>(a, b, w, c);
    }
    return vec4<f32>(a, b, c, w);
}

fn slerp_shortest(qa: vec4<f32>, qb_in: vec4<f32>, t: f32) -> vec4<f32> {
    var d = dot(qa, qb_in);
    let qb = select(qb_in, -qb_in, d < 0.0);
    d = abs(d);
    if d > 0.9995 {
        return normalize(mix(qa, qb, t));
    }
    let theta = acos(clamp(d, -1.0, 1.0));
    let sin_theta = sin(theta);
    if abs(sin_theta) < 1e-5 {
        return normalize(mix(qa, qb, t));
    }
    let wa = sin((1.0 - t) * theta) / sin_theta;
    let wb = sin(t * theta) / sin_theta;
    return normalize(wa * qa + wb * qb);
}

fn cull_vertex() -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0, 0.0);
    out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.params = vec2<f32>(0.0, 1.0);
    return out;
}

fn eval_sh_band1(s0: vec4<u32>, sh_scale: f32, dir: vec3<f32>) -> vec3<f32> {
    let a0 = unpack_snorm4x8u(s0.x);
    let a1 = unpack_snorm4x8u(s0.y);
    let a2 = unpack_snorm4x8u(s0.z);
    let c0 = vec3<f32>(a0.x, a0.y, a0.z);
    let c1 = vec3<f32>(a0.w, a1.x, a1.y);
    let c2 = vec3<f32>(a1.z, a1.w, a2.x);
    return sh_scale * (
        -0.4886025119029199 * dir.y * c0
        + 0.4886025119029199 * dir.z * c1
        - 0.4886025119029199 * dir.x * c2
    );
}

fn eval_sh_band2(s0: vec4<u32>, s1: vec4<u32>, sh_scale: f32, dir: vec3<f32>) -> vec3<f32> {
    let a2 = unpack_snorm4x8u(s0.z);
    let a3 = unpack_snorm4x8u(s0.w);
    let b0 = unpack_snorm4x8u(s1.x);
    let b1 = unpack_snorm4x8u(s1.y);
    let c3 = vec3<f32>(a2.y, a2.z, a2.w);
    let c4 = vec3<f32>(a3.x, a3.y, a3.z);
    let c5 = vec3<f32>(a3.w, b0.x, b0.y);
    let c6 = vec3<f32>(b0.z, b0.w, b1.x);
    let c7 = vec3<f32>(b1.y, b1.z, b1.w);
    let xx = dir.x * dir.x;
    let yy = dir.y * dir.y;
    let zz = dir.z * dir.z;
    let xy = dir.x * dir.y;
    let yz = dir.y * dir.z;
    let xz = dir.x * dir.z;
    return sh_scale * (
        1.0925484305920792 * xy * c3
        - 1.0925484305920792 * yz * c4
        + 0.31539156525252005 * (2.0 * zz - xx - yy) * c5
        - 1.0925484305920792 * xz * c6
        + 0.5462742152960396 * (xx - yy) * c7
    );
}

fn eval_sh_band3(s1: vec4<u32>, s2: vec4<u32>, sh_scale: f32, dir: vec3<f32>) -> vec3<f32> {
    let b2 = unpack_snorm4x8u(s1.z);
    let b3 = unpack_snorm4x8u(s1.w);
    let d0 = unpack_snorm4x8u(s2.x);
    let d1 = unpack_snorm4x8u(s2.y);
    let d2 = unpack_snorm4x8u(s2.z);
    let d3 = unpack_snorm4x8u(s2.w);
    let c8 = vec3<f32>(b2.x, b2.y, b2.z);
    let c9 = vec3<f32>(b2.w, b3.x, b3.y);
    let c10 = vec3<f32>(b3.z, b3.w, d0.x);
    let c11 = vec3<f32>(d0.y, d0.z, d0.w);
    let c12 = vec3<f32>(d1.x, d1.y, d1.z);
    let c13 = vec3<f32>(d1.w, d2.x, d2.y);
    let c14 = vec3<f32>(d2.z, d2.w, d3.x);
    let xx = dir.x * dir.x;
    let yy = dir.y * dir.y;
    let zz = dir.z * dir.z;
    let xy = dir.x * dir.y;
    return sh_scale * (
        -0.5900435899266435 * dir.y * (3.0 * xx - yy) * c8
        + 2.890611442640554 * xy * dir.z * c9
        - 0.4570457994644658 * dir.y * (4.0 * zz - xx - yy) * c10
        + 0.3731763325901154 * dir.z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * c11
        - 0.4570457994644658 * dir.x * (4.0 * zz - xx - yy) * c12
        + 1.445305721320277 * dir.z * (xx - yy) * c13
        - 0.5900435899266435 * dir.x * (xx - 3.0 * yy) * c14
    );
}

fn eval_sh_rest_a(idx: u32, sh_deg: u32, dir: vec3<f32>) -> vec3<f32> {
    if sh_deg == 0u {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let stride = u.sh_meta.y;
    let s0 = a_sh_packed_buf[idx];
    var delta = eval_sh_band1(s0, u.scene_a.x, dir);
    if sh_deg >= 2u {
        let s1 = a_sh_packed_buf[stride + idx];
        delta += eval_sh_band2(s0, s1, u.scene_a.y, dir);
        if sh_deg >= 3u {
            let s2 = a_sh_packed_buf[2u * stride + idx];
            delta += eval_sh_band3(s1, s2, u.scene_a.z, dir);
        }
    }
    return delta;
}

fn eval_sh_rest_b(idx: u32, sh_deg: u32, dir: vec3<f32>) -> vec3<f32> {
    if sh_deg == 0u {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let stride = u.sh_meta.y;
    let s0 = b_sh_packed_buf[idx];
    var delta = eval_sh_band1(s0, u.scene_b.x, dir);
    if sh_deg >= 2u {
        let s1 = b_sh_packed_buf[stride + idx];
        delta += eval_sh_band2(s0, s1, u.scene_b.y, dir);
        if sh_deg >= 3u {
            let s2 = b_sh_packed_buf[2u * stride + idx];
            delta += eval_sh_band3(s1, s2, u.scene_b.z, dir);
        }
    }
    return delta;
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

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
}

fn srgb_to_linear_hdr(c: vec3<f32>) -> vec3<f32> {
    let raw = max(c, vec3<f32>(0.0));
    let peak = max(max(raw.r, raw.g), max(raw.b, 1.0));
    return srgb_to_linear(raw / peak) * peak;
}

@vertex
fn vs_main(in: SplatInstance) -> VertexOutput {
    let idx = in.sort_index;
    let pos_alpha_a = a_pos_alpha_buf[idx];
    let pos_alpha_b = b_pos_alpha_buf[idx];
    let geom_a = a_geom_buf[idx];
    let geom_b = b_geom_buf[idx];
    let pair_meta = pair_meta_buf[idx];

    let ls01_a = unpack2x16float(geom_a.x);
    let ls2r_a = unpack2x16float(geom_a.y);
    let dcgb_a = unpack2x16float(geom_a.z);
    let dc_a = vec3<f32>(ls2r_a.y, dcgb_a.x, dcgb_a.y);

    let ls01_b = unpack2x16float(geom_b.x);
    let ls2r_b = unpack2x16float(geom_b.y);
    let dcgb_b = unpack2x16float(geom_b.z);
    let dc_b = vec3<f32>(ls2r_b.y, dcgb_b.x, dcgb_b.y);

    var world_pos = pos_alpha_a.xyz;
    var edge = clamp(pair_meta.x, 0.0, 1.0);
    let edge_b = clamp(pair_meta.y, 0.0, 1.0);
    let seed = clamp(pair_meta.z, 0.0, 1.0);
    var alpha_mul = 1.0;
    var motion = 0.0;
    var t_morph = 0.0;

    var desat_w = 0.0;
    var desat_amt = 0.0;
    var desat_tint = vec3<f32>(1.0, 1.0, 1.0);
    var desat_bright = 1.0;

    let progress = clamp(u.timing.x, 0.0, 1.0);
    let time_s = u.timing.y;
    let loop_dur = max(u.timing.z, 0.5);
    let mod_count = min(u32(max(u.timing.w, 0.0) + 0.5), 8u);
    let bookend_intensity = clamp(u.timing_extra.x, 0.0, 1.0);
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
                return cull_vertex();
            }
        } else if op == OP_MORPH {
            let stagger_amt = clamp(slot.params_0.x, 0.0, 0.7);
            let s01 = morph_stagger_01(slot.header.y, pos_alpha_a.xyz, dc_a, seed);
            let delay = s01 * stagger_amt;
            let span = max(1.0 - stagger_amt, 0.05);
            let t_lin = clamp((progress - delay) / span, 0.0, 1.0);
            let t_local = t_lin * t_lin * t_lin * (t_lin * (t_lin * 6.0 - 15.0) + 10.0);
            let arc_bell = select(
                max(sin(t_local * PI), 0.0),
                0.0,
                t_local <= 0.0 || t_local >= 1.0,
            );

            world_pos = mix(world_pos, pos_alpha_b.xyz, t_local);
            world_pos.z += slot.params_0.y * arc_bell;
            let ang = slot.params_0.z * arc_bell;
            if abs(ang) > 0.0 {
                let ca = cos(ang);
                let sa = sin(ang);
                world_pos = vec3<f32>(
                    world_pos.x * ca - world_pos.y * sa,
                    world_pos.x * sa + world_pos.y * ca,
                    world_pos.z,
                );
            }
            edge = mix(edge, edge_b, t_local);
            motion = max(motion, arc_bell);
            t_morph = t_local;

            let ret_start = clamp(slot.params_2.x, 0.05, 0.99);
            let enter_end = max(ret_start * 0.5, 0.05);
            let stage_in = smoothstep(0.0, enter_end, t_local);
            let stage_out = 1.0 - smoothstep(ret_start, 1.0, t_local);
            desat_w = select(stage_in * stage_out, 0.0, t_local <= 0.0 || t_local >= 1.0);
            desat_amt = clamp(slot.params_0.w, 0.0, 1.0);
            desat_tint = slot.params_1.xyz;
            desat_bright = max(slot.params_1.w, 0.0);
        } else if op == OP_LEAK {
            let frac = clamp(slot.params_0.x, 0.0, 1.0);
            let edge_bias = clamp(slot.params_0.y, 0.0, 1.0);
            let dist = max(slot.params_0.z, 0.0);
            let speed = max(slot.params_0.w, 0.0);
            let leak_dir = slot.params_1.xyz;
            let curl_str = max(slot.params_1.w, 0.0);
            let fade_out = clamp(slot.params_2.x, 0.0, 1.0);
            let base_env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            let env = base_env * bookend_intensity;
            let sel_thresh = clamp(frac * mix(1.0, 0.2 + 1.8 * edge, edge_bias), 0.0, 1.0);
            if seed < sel_thresh && env > 1e-6 && dist > 1e-6 {
                let cyc = max(1.0, round(speed * loop_dur * 0.25));
                let phase = fract((time_s / loop_dur) * cyc + seed);
                let life = phase * env;
                let curl_p = world_pos * 1.1 + vec3<f32>(0.0, time_s * speed * 0.4, seed * 7.3);
                let curl = curl_noise(curl_p);
                world_pos += leak_dir * (dist * life) + curl * (curl_str * dist * life);
                alpha_mul *= clamp(1.0 - fade_out * life, 0.0, 1.0);
                motion = max(motion, life);
            }
        } else if op == OP_NOISE {
            let amp = slot.params_0.x;
            let freq = max(slot.params_0.y, 0.01);
            let speed = slot.params_0.z;
            let base_env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            let env = base_env * bookend_intensity;
            if env > 1e-6 && abs(amp) > 1e-6 {
                let t_off = vec3<f32>(
                    time_s * speed * 0.65,
                    -time_s * speed * 0.43,
                    time_s * speed * 0.31,
                );
                let disp = curl_noise(world_pos * freq + t_off) * (amp * env);
                world_pos += disp;
                motion = max(motion, clamp(length(disp) * 2.0, 0.0, 1.0));
            }
        } else if op == OP_WIND {
            let wind_dir = slot.params_0.xyz;
            let strength = slot.params_0.w;
            let turb = max(slot.params_1.x, 0.0);
            let base_env = select(1.0, global_bell, effective_lock(slot.header.y, lock_override));
            let env = base_env * bookend_intensity;
            if env > 1e-6 && abs(strength) > 1e-6 {
                let gust = 0.75 + 0.25 * sin(time_s * 1.4 + world_pos.x * 0.7 + world_pos.z * 0.35);
                let turb_p = world_pos * 0.85 + vec3<f32>(-time_s * 0.7, seed * 3.1, 0.0);
                let turb_vec = curl_noise(turb_p) * turb;
                let disp = (wind_dir * gust + turb_vec) * (strength * env);
                world_pos += disp;
                motion = max(motion, clamp(length(disp) * 1.5, 0.0, 1.0));
            }
        }
    }

    let base_alpha = mix(pos_alpha_a.w, pos_alpha_b.w, t_morph);
    if base_alpha * alpha_mul < (1.0 / 255.0) {
        return cull_vertex();
    }

    let world_to_camera = mat3x3<f32>(
        u.world_to_camera_c0.xyz,
        u.world_to_camera_c1.xyz,
        u.world_to_camera_c2.xyz,
    );
    let camera_pos = u.camera_pos_and_focal.xyz;
    let focal = u.camera_pos_and_focal.w;
    let frame = u.frame_and_flags.xy;
    let near_plane = u.timing_extra.y;
    let sh_deg = u.sh_meta.x;

    let p_cam = world_to_camera * (world_pos - camera_pos);
    if p_cam.z < near_plane {
        return cull_vertex();
    }

    let log_scale_a = vec3<f32>(ls01_a.x, ls01_a.y, ls2r_a.x);
    let log_scale_b = vec3<f32>(ls01_b.x, ls01_b.y, ls2r_b.x);
    let scale = exp(mix(log_scale_a, log_scale_b, t_morph));

    let q_a = decode_quat(geom_a.w);
    let q_b = decode_quat(geom_b.w);
    var q = q_a;
    if t_morph >= 1.0 {
        q = q_b;
    } else if t_morph > 0.0 {
        q = slerp_shortest(q_a, q_b, t_morph);
    }

    let w = q.x;
    let qx = q.y;
    let qy = q.z;
    let qz = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + w * qz), 2.0 * (qx * qz - w * qy)),
        vec3<f32>(2.0 * (qx * qy - w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + w * qx)),
        vec3<f32>(2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)),
    );

    let ewa_filter = mix(u.scene_a.w, u.scene_b.w, t_morph);
    let use_mip_comp = mix(u.style_0_extra.y, u.style_0_extra.z, t_morph);

    let lim_x = 1.3 * (0.5 * frame.x / max(focal, 1e-3));
    let lim_y = 1.3 * (0.5 * frame.y / max(focal, 1e-3));
    let tx = clamp(p_cam.x / p_cam.z, -lim_x, lim_x);
    let ty = clamp(p_cam.y / p_cam.z, -lim_y, lim_y);
    let proj = focal / p_cam.z;
    let dx = vec3<f32>(proj, 0.0, -proj * tx);
    let dy = vec3<f32>(0.0, proj, -proj * ty);
    let px = (dx * world_to_camera) * rotation * scale;
    let py = (dy * world_to_camera) * rotation * scale;

    let a0 = dot(px, px);
    let b = dot(px, py);
    let d0 = dot(py, py);
    let det_orig = max(a0 * d0 - b * b, 0.0);
    let a = a0 + ewa_filter;
    let d = d0 + ewa_filter;
    let det_blur = max(a * d - b * b, 1e-6);
    let comp_raw = sqrt(clamp(det_orig / det_blur, 0.0, 1.0));
    let comp = mix(1.0, comp_raw, use_mip_comp);

    let eff_alpha = base_alpha * comp * alpha_mul;
    if eff_alpha < (1.0 / 255.0) {
        return cull_vertex();
    }

    let half_trace = 0.5 * (a + d);
    let radius = length(vec2<f32>(0.5 * (a - d), b));
    let major = half_trace + radius;
    let minor = max(ewa_filter, half_trace - radius);
    let max_sigma = min(3.33, sqrt(2.0 * log(eff_alpha * 255.0)));
    let rx_gauss = min(sqrt(major) * max_sigma, 1024.0);
    let ry_gauss = min(sqrt(minor) * max_sigma, 1024.0);

    let bokeh = clamp(motion * clamp(u.style_0_extra.x, 0.0, 1.0), 0.0, 1.0);
    var rx = rx_gauss;
    var ry = ry_gauss;
    if bokeh > 0.0 {
        let ref_scale = frame.y / 1080.0;
        let near_factor = clamp((3.0 - p_cam.z) / 2.2, 0.0, 1.0);
        let bokeh_near_scale = 1.0 + max(u.style_0.w, 0.0) * near_factor;
        let r_bokeh = clamp(
            max(u.style_0.x, 0.1)
                * ref_scale
                * (1.0 + max(u.style_0.y, 0.0) * motion)
                * bokeh_near_scale,
            0.75,
            128.0,
        );
        rx = mix(rx_gauss, r_bokeh, bokeh);
        ry = mix(ry_gauss, r_bokeh, bokeh);
    }

    let center_px = p_cam.xy * proj;
    let max_r = max(rx, ry);
    let half_frame = frame * 0.5;
    if abs(center_px.x) - max_r > half_frame.x || abs(center_px.y) - max_r > half_frame.y {
        return cull_vertex();
    }

    var axis: vec2<f32>;
    if abs(b) > 0.00001 {
        axis = normalize(vec2<f32>(b, major - a));
    } else if a >= d {
        axis = vec2<f32>(1.0, 0.0);
    } else {
        axis = vec2<f32>(0.0, 1.0);
    }

    let corner = vec2<f32>(
        select(1.0, -1.0, (in.vertex_index & 1u) == 0u),
        select(1.0, -1.0, (in.vertex_index & 2u) == 0u),
    );
    let local = corner * max_sigma;
    let ellipse = axis * (corner.x * rx) + vec2<f32>(-axis.y, axis.x) * (corner.y * ry);
    let pixel = center_px + ellipse;

    var rgb = mix(dc_a, dc_b, t_morph);
    if sh_deg > 0u {
        let dir = normalize(world_pos - camera_pos);
        var sh_delta = vec3<f32>(0.0, 0.0, 0.0);
        if t_morph <= 0.0 {
            sh_delta = eval_sh_rest_a(idx, sh_deg, dir);
        } else if t_morph >= 1.0 {
            sh_delta = eval_sh_rest_b(idx, sh_deg, dir);
        } else {
            sh_delta = mix(eval_sh_rest_a(idx, sh_deg, dir), eval_sh_rest_b(idx, sh_deg, dir), t_morph);
        }
        rgb += sh_delta;
    }
    if desat_w > 0.0 {
        let luma = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
        let desat_rgb = mix(rgb, vec3<f32>(luma) * desat_tint, desat_amt) * desat_bright;
        rgb = mix(rgb, clamp(desat_rgb, vec3<f32>(0.0), vec3<f32>(2.0)), desat_w);
    }

    let base_rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(base_rgb, base_rgb * (1.0 + max(u.style_1.w, 0.0) * bokeh), bokeh > 0.0);

    var out: VertexOutput;
    out.clip_position = vec4<f32>(pixel / frame * vec2<f32>(2.0, -2.0), 0.0, 1.0);
    out.local = local;
    out.color = vec4<f32>(out_rgb, eff_alpha);
    out.params = vec2<f32>(bokeh, max_sigma);
    return out;
}

fn eval_morph_alpha(in: VertexOutput) -> f32 {
    let r2 = dot(in.local, in.local);
    let bokeh = in.params.x;
    if bokeh <= 0.0 {
        if r2 > 11.1 {
            return 0.0;
        }
        return min(0.99, in.color.a * exp(-0.5 * r2));
    }
    let gauss_alpha = select(min(0.99, in.color.a * exp(-0.5 * r2)), 0.0, r2 > 11.1);
    let max_sigma = max(in.params.y, 1e-4);
    let disc_alpha = soft_disc_alpha(in.local / max_sigma, u.style_0.z, in.color.a);
    return mix(gauss_alpha, disc_alpha, bokeh);
}

@fragment
fn fs_solid_direct(in: VertexOutput) -> @location(0) vec4<f32> {
    let alpha = eval_morph_alpha(in);
    if alpha < (1.0 / 255.0) {
        discard;
    }
    let clamped = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let rgb = select(clamped, srgb_to_linear(clamped), u.frame_and_flags.z > 0.5);
    return vec4<f32>(rgb * alpha, alpha);
}

@fragment
fn fs_solid_pass(in: VertexOutput) -> @location(0) vec4<f32> {
    let bokeh = clamp(in.params.x, 0.0, 1.0);
    let alpha = eval_morph_alpha(in);
    let alpha_solid = alpha * (1.0 - bokeh);
    if alpha_solid < (1.0 / 255.0) {
        discard;
    }
    let clamped = clamp(in.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    // Match the target color space (linear on *Srgb swapchains, sRGB on Rgba8Unorm offscreen)
    // so resting AdditiveGlow (bokeh == 0) matches SplatRenderer without gamma mismatch.
    let rgb = select(clamped, srgb_to_linear(clamped), u.frame_and_flags.z > 0.5);
    return vec4<f32>(rgb * alpha_solid, alpha_solid);
}

@fragment
fn fs_additive_pass(in: VertexOutput) -> @location(0) vec4<f32> {
    let bokeh = clamp(in.params.x, 0.0, 1.0);
    if bokeh <= 0.0 {
        discard;
    }
    let alpha = eval_morph_alpha(in);
    let alpha_add = alpha * bokeh;
    if alpha_add < (1.0 / 255.0) {
        discard;
    }
    let rgb_hdr = select(
        max(in.color.rgb, vec3<f32>(0.0)),
        srgb_to_linear_hdr(in.color.rgb),
        u.frame_and_flags.z > 0.5,
    );
    let scaled = min(rgb_hdr * alpha_add, vec3<f32>(16.0));
    return vec4<f32>(scaled, 0.0);
}
