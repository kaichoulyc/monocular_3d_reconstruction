struct MeshUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    params: vec4<f32>,            // x=brightness, y=lit_mode (0=unlit,1=lit), z=alpha_opacity, w=point_light_count
    tint: vec4<f32>,              // rgb=instance tint (linear), a=1.0
    normal_mat_c0: vec4<f32>,     // inverse-transpose 3x3 column 0
    normal_mat_c1: vec4<f32>,     // inverse-transpose 3x3 column 1
    normal_mat_c2: vec4<f32>,     // inverse-transpose 3x3 column 2
    base_color_factor: vec4<f32>, // glTF pbrMetallicRoughness.baseColorFactor (linear RGBA)
    shading_flags: vec4<f32>,     // x=alpha_cutoff (<0 disables discard), y=target_is_srgb, z=is_blend, w=emissive_glow
    point_lights_pos: array<vec4<f32>, 4>, // xyz=position_cv, w=radius_m
    point_lights_col: array<vec4<f32>, 4>, // rgb=color_rgb (linear), w=energy
};

@group(0) @binding(0) var<uniform> m: MeshUniforms;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_samp: sampler;

struct MeshInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) world_pos: vec3<f32>,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let l = max(c, vec3<f32>(0.0));
    let low = l * 12.92;
    let high = 1.055 * pow(max(l, vec3<f32>(1e-7)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}

@vertex
fn vs_mesh(in: MeshInput) -> MeshOut {
    var out: MeshOut;
    let world = m.model * vec4<f32>(in.pos, 1.0);
    let n_mat = mat3x3<f32>(
        m.normal_mat_c0.xyz,
        m.normal_mat_c1.xyz,
        m.normal_mat_c2.xyz,
    );
    out.clip_pos = m.view_proj * world;
    out.normal = n_mat * in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.world_pos = world.xyz;
    return out;
}

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tex = textureSample(albedo_tex, albedo_samp, in.uv);
    let alpha = tex.a * m.base_color_factor.a * in.color.a * m.tint.a * m.params.z;
    if m.shading_flags.x >= 0.0 && alpha < m.shading_flags.x {
        discard;
    }
    let albedo_lin = srgb_to_linear(tex.rgb) * m.base_color_factor.rgb * in.color.rgb * m.tint.rgb;
    var rgb_lin = albedo_lin * max(m.params.x, 0.0);
    if m.params.y > 0.5 {
        let raw_n = select(-in.normal, in.normal, is_front);
        let n_len2 = dot(raw_n, raw_n);
        let n = select(vec3<f32>(0.0, -1.0, 0.0), raw_n * inverseSqrt(n_len2), n_len2 > 1e-10);
        // Hemisphere ambient in OpenCV space (-Y sky/up, +Y ground/down).
        let hemi_t = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
        let ambient = mix(vec3<f32>(0.24, 0.22, 0.20), vec3<f32>(0.42, 0.46, 0.52), hemi_t);
        // Two directional lights (key + fill).
        let key = max(dot(n, normalize(vec3<f32>(0.35, -0.75, -0.55))), 0.0);
        let fill = max(dot(n, normalize(vec3<f32>(-0.5, -0.2, 0.8))), 0.0);
        var lighting = ambient + vec3<f32>(0.68, 0.66, 0.62) * key + vec3<f32>(0.22, 0.24, 0.28) * fill;
        // Up to 4 dynamic point lights from effects.lights with smooth inverse-square falloff.
        let pt_count = min(u32(m.params.w + 0.5), 4u);
        for (var i = 0u; i < pt_count; i = i + 1u) {
            let lp = m.point_lights_pos[i];
            let lc = m.point_lights_col[i];
            let to_light = lp.xyz - in.world_pos;
            let dist2 = dot(to_light, to_light);
            let eff_r = max(lp.w * 2.0, 0.5);
            let inv_r2 = 1.0 / (eff_r * eff_r);
            let dist = sqrt(max(dist2, 1e-6));
            let ndl = max(dot(n, to_light / dist), 0.0);
            let atten = 1.0 / (1.0 + dist2 * inv_r2);
            lighting += lc.rgb * (lc.w * atten * ndl);
        }
        rgb_lin *= lighting;
        if m.shading_flags.w > 0.0 {
            rgb_lin += m.tint.rgb * m.shading_flags.w;
        }
    }
    let clamped = clamp(rgb_lin, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(linear_to_srgb(clamped), clamped, m.shading_flags.y > 0.5);
    let out_alpha = select(1.0, clamp(alpha, 0.0, 1.0), m.shading_flags.z > 0.5);
    return vec4<f32>(out_rgb, out_alpha);
}

struct WireInput {
    @location(0) pos: vec3<f32>,
};

struct WireOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_wire_mesh(in: WireInput) -> WireOut {
    var out: WireOut;
    out.clip_pos = m.view_proj * m.model * vec4<f32>(in.pos, 1.0);
    return out;
}

@fragment
fn fs_wire_mesh(_in: WireOut) -> @location(0) vec4<f32> {
    let wire_srgb = vec3<f32>(0.95, 0.97, 1.0);
    let rgb = select(wire_srgb, srgb_to_linear(wire_srgb), m.shading_flags.y > 0.5);
    return vec4<f32>(rgb, 0.65);
}

struct LineInput {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

struct LineUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>, // xyz=camera pos, w=target_is_srgb
};

@group(0) @binding(0) var<uniform> lu: LineUniforms;

@vertex
fn vs_line(in: LineInput) -> LineOut {
    var out: LineOut;
    out.clip_pos = lu.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    let rgb = select(in.color.rgb, srgb_to_linear(in.color.rgb), lu.camera_pos.w > 0.5);
    return vec4<f32>(rgb, in.color.a);
}

struct FxInput {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color_opacity: vec4<f32>,
    @location(3) params: vec4<f32>, // x=effect_type (0=halo,1=cone,2=blade), y=kind_mode/core, z=phase, w=factor
    @location(4) normal: vec3<f32>,
};

struct FxOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_opacity: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) world_pos: vec3<f32>,
    @location(4) normal: vec3<f32>,
};

@vertex
fn vs_fx(in: FxInput) -> FxOut {
    var out: FxOut;
    out.clip_pos = lu.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.color_opacity = in.color_opacity;
    out.params = in.params;
    out.world_pos = in.pos;
    out.normal = in.normal;
    return out;
}

@fragment
fn fs_fx(in: FxOut) -> @location(0) vec4<f32> {
    let eff_type = in.params.x;
    let mode_or_core = in.params.y;
    let u_phase = in.params.z;
    let u_factor = in.params.w;
    let u_color = in.color_opacity.rgb;
    let u_opacity = in.color_opacity.a;

    if eff_type < 0.5 {
        // Halo / starburst billboard matching lightFx.js HALO_FRAG.
        let p = (in.uv - vec2<f32>(0.5, 0.5)) * 2.0;
        let r = length(p);
        if r >= 1.0 {
            discard;
        }
        let edge_mask = 1.0 - smoothstep(0.72, 1.0, r);
        let ang = atan2(p.y, p.x);
        var col = u_color;
        var intensity = 0.0;
        let kind_mode = i32(mode_or_core + 0.5);
        if kind_mode == 1 {
            // Headlight: hot white core + 6-point starburst + anamorphic streak
            let core = exp(-r * 7.5) * 1.45;
            let halo = exp(-r * 2.35) * 0.72;
            let breath = 0.85 + 0.30 * sin(u_phase);
            let ray6 = pow(max(0.0, abs(cos(ang * 3.0 + sin(u_phase) * 0.14))), 16.0);
            let ray_fine = pow(max(0.0, abs(cos(ang * 6.0 - sin(u_phase) * 0.18))), 26.0);
            let ray_len = exp(-r * (2.6 - 0.55 * sin(u_phase))) * (1.0 - smoothstep(0.0, 0.08, r) * 0.2);
            let sparkle = 0.65 + 0.35 * sin(u_phase * 2.0 + ang * 3.0);
            let star = (ray6 * 0.95 + ray_fine * 0.45) * ray_len * breath * sparkle;
            let streak = exp(-abs(p.y) * 19.0) * exp(-abs(p.x) * 2.0) * (0.95 + 0.25 * sin(u_phase));
            let ring = exp(-pow((r - 0.38) * 10.0, 2.0)) * 0.16 * (0.75 + 0.25 * cos(u_phase));
            intensity = core + halo + star + streak + ring;
            col = mix(u_color, vec3<f32>(1.0, 0.99, 0.96), clamp(core * 0.75 + star * 0.55, 0.0, 0.9));
        } else if kind_mode == 2 {
            // Lantern: saturated warm ember core + wide aura + flame flicker
            let core = exp(-r * 4.2) * 1.35;
            let aura = exp(-r * 1.85) * 0.92;
            let flame = 0.9 + 0.14 * sin(ang * 2.0 + u_phase) * smoothstep(0.05, 0.6, r);
            let peak_warm = smoothstep(0.85, 1.55, u_factor);
            let ember_col = mix(u_color, vec3<f32>(1.0, 0.68, 0.28), 0.28 + 0.38 * peak_warm);
            col = mix(ember_col, vec3<f32>(1.0, 0.92, 0.68), clamp(core * 0.45, 0.0, 0.65));
            intensity = (core + aura) * flame;
        } else if kind_mode == 3 {
            // Taillight: vivid crimson core + red bloom + horizontal streak
            let core = exp(-r * 5.8) * 1.35;
            let aura = exp(-r * 2.2) * 0.80;
            let streak = exp(-abs(p.y) * 12.0) * exp(-abs(p.x) * 2.6) * 0.85;
            intensity = core + aura + streak;
            col = mix(u_color, vec3<f32>(1.0, 0.42, 0.30), clamp(core * 0.38, 0.0, 0.55));
        } else {
            // Streetlight / Traffic: bright lamp core + 4-point twinkle
            let core = exp(-r * 5.5) * 1.30;
            let aura = exp(-r * 2.1) * 0.78;
            let twinkle = pow(max(0.0, abs(cos(ang * 2.0))), 18.0) * exp(-r * 3.0) * (0.55 + 0.35 * sin(u_phase * 2.0));
            intensity = core + aura + twinkle;
            col = mix(u_color, vec3<f32>(1.0, 1.0, 1.0), clamp(core * 0.42, 0.0, 0.55));
        }
        let energy = intensity * edge_mask * u_opacity;
        // Linearize base sRGB color before scaling so HDR bloom energy > 1.0 is not clamped.
        let col_out = select(col, srgb_to_linear(col), lu.camera_pos.w > 0.5);
        return vec4<f32>(col_out * energy, clamp(energy, 0.0, 1.0));
    }

    if eff_type < 1.5 {
        // Volumetric beam cone matching lightFx.js BEAM_CONE_FRAG (uv.y = 0 apex, 1 base).
        let along = clamp(in.uv.y, 0.0, 1.0);
        let apex_ramp = smoothstep(0.0, 0.06, along);
        let len_pow = select(1.55, 1.35, mode_or_core > 0.5);
        let len_fade = pow(max(0.0, 1.0 - along), len_pow);
        let ang = in.uv.x * 6.2831853;
        let s1 = 0.5 + 0.5 * sin(ang * 5.0 + u_phase);
        let s2 = 0.5 + 0.5 * sin(ang * 9.0 - u_phase + along * 2.4);
        let s3 = 0.5 + 0.5 * cos(ang * 13.0 + 2.0 * u_phase);
        let shafts = pow(0.45 * s1 + 0.35 * s2 + 0.20 * s3, 1.65);
        let shaft_mask = mix(0.38, 1.0, shafts);
        let flow = 0.72 + 0.28 * sin(along * 12.56637 - u_phase * 2.0);
        let dust = 0.85 + 0.15 * cos(along * 25.13274 - u_phase * 3.0 + ang * 4.0);
        let to_cam = lu.camera_pos.xyz - in.world_pos;
        let to_cam_len2 = dot(to_cam, to_cam);
        let n_len2 = dot(in.normal, in.normal);
        let ndotv = select(
            1.0,
            abs(dot(in.normal * inverseSqrt(n_len2), to_cam * inverseSqrt(to_cam_len2))),
            n_len2 > 1e-10 && to_cam_len2 > 1e-10,
        );
        let edge = mix(0.32, 1.0, pow(clamp(ndotv, 0.0, 1.0), 1.15));
        let alpha = apex_ramp * len_fade * shaft_mask * flow * dust * edge * u_opacity;
        let col = mix(u_color, vec3<f32>(1.0, 0.99, 0.95), mode_or_core * 0.45 * (1.0 - along * 0.6));
        let col_out = select(col, srgb_to_linear(col), lu.camera_pos.w > 0.5);
        return vec4<f32>(col_out * alpha, clamp(alpha, 0.0, 1.0));
    }

    // Crossed tapered ray blades matching lightFx.js BEAM_BLADE_FRAG.
    let along = clamp(in.uv.y, 0.0, 1.0);
    let across = (in.uv.x - 0.5) * 2.0;
    let side_fade = pow(max(0.0, 1.0 - abs(across)), 1.35);
    let apex_ramp = smoothstep(0.0, 0.05, along);
    let len_fade = pow(max(0.0, 1.0 - along), 1.28);
    let r1 = pow(max(0.0, 0.5 + 0.5 * sin(across * 10.5 + u_phase)), 3.0);
    let r2 = pow(max(0.0, 0.5 + 0.5 * cos(across * 16.5 - u_phase + along * 1.8)), 3.2);
    let r3 = exp(-abs(across) * 3.6);
    let rays = clamp(r3 * 0.72 + r1 * 0.55 + r2 * 0.42, 0.0, 1.35);
    let stream = 0.62 + 0.38 * sin(along * 12.56637 - u_phase * 2.0 + across * 2.2);
    let alpha = side_fade * apex_ramp * len_fade * rays * stream * u_opacity;
    let col = mix(u_color, vec3<f32>(1.0, 0.99, 0.96), clamp(r3 * 0.55 * (1.0 - along * 0.5), 0.0, 0.65));
    let col_out = select(col, srgb_to_linear(col), lu.camera_pos.w > 0.5);
    return vec4<f32>(col_out * alpha, clamp(alpha, 0.0, 1.0));
}

struct MistUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    params: vec4<f32>, // x=phase, y=density, z=layer_seed, w=target_is_srgb
    color: vec4<f32>,  // rgb=color_rgb (sRGB), a=1.0
};

@group(0) @binding(0) var<uniform> mist: MistUniforms;

struct MistInput {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct MistOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn mist_hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);
}

fn mist_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(mist_hash(i + vec2<f32>(0.0, 0.0)), mist_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(mist_hash(i + vec2<f32>(0.0, 1.0)), mist_hash(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y,
    );
}

fn mist_fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    for (var i = 0; i < 4; i = i + 1) {
        v += a * mist_noise(p);
        p *= 2.03;
        a *= 0.5;
    }
    return v;
}

@vertex
fn vs_mist(in: MistInput) -> MistOut {
    var out: MistOut;
    out.clip_pos = mist.view_proj * mist.model * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_mist(in: MistOut) -> @location(0) vec4<f32> {
    // Periodic circular drift matching waterFx.js so looping MP4 exports have zero seam.
    let phase = mist.params.x;
    let density = mist.params.y;
    let layer_seed = mist.params.z;
    let target_is_srgb = mist.params.w;
    let drift = vec2<f32>(cos(phase), sin(phase) * 0.25) * 0.65;
    let uv = in.uv * vec2<f32>(4.0, 1.8) + drift + vec2<f32>(layer_seed * 3.1, layer_seed * 1.7);
    let n = mist_fbm(uv);
    let v_fade = smoothstep(0.0, 0.35, in.uv.y) * (1.0 - smoothstep(0.25, 1.0, in.uv.y));
    let h_fade = smoothstep(0.0, 0.15, in.uv.x) * (1.0 - smoothstep(0.85, 1.0, in.uv.x));
    let alpha = clamp(smoothstep(0.28, 0.85, n) * v_fade * h_fade * density, 0.0, 0.65);
    let mist_srgb = clamp(mist.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(mist_srgb, srgb_to_linear(mist_srgb), target_is_srgb > 0.5);
    return vec4<f32>(out_rgb, alpha);
}
