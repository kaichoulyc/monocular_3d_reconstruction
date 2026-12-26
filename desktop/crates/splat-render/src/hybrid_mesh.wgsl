struct MeshUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    params: vec4<f32>, // x=brightness, y=lit_mode (0=unlit,1=lit), z=alpha, w=0
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> m: MeshUniforms;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_samp: sampler;

struct MeshInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_mesh(in: MeshInput) -> MeshOut {
    var out: MeshOut;
    let world = m.model * vec4<f32>(in.pos, 1.0);
    out.clip_pos = m.view_proj * world;
    out.normal = (m.model * vec4<f32>(in.normal, 0.0)).xyz;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
    let tex = textureSample(albedo_tex, albedo_samp, in.uv);
    var rgb = tex.rgb * m.tint.rgb * m.params.x;
    if m.params.y > 0.5 {
        let n = normalize(in.normal);
        let key = max(dot(n, normalize(vec3<f32>(0.35, -0.75, -0.55))), 0.0);
        let fill = max(dot(n, normalize(vec3<f32>(-0.5, -0.2, 0.8))), 0.0);
        rgb *= (0.48 + 0.62 * key + 0.24 * fill);
    }
    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), m.params.z * tex.a);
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
    return in.color;
}

struct FxInput {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color_opacity: vec4<f32>,
    @location(3) params: vec4<f32>, // x=effect_type (0=halo,1=cone,2=blade), y=kind_mode/core, z=phase, w=factor
};

struct FxOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_opacity: vec4<f32>,
    @location(2) params: vec4<f32>,
};

@vertex
fn vs_fx(in: FxInput) -> FxOut {
    var out: FxOut;
    out.clip_pos = lu.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.color_opacity = in.color_opacity;
    out.params = in.params;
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
        return vec4<f32>(col * energy, clamp(energy, 0.0, 1.0));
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
        let alpha = apex_ramp * len_fade * shaft_mask * flow * dust * u_opacity;
        let col = mix(u_color, vec3<f32>(1.0, 0.99, 0.95), mode_or_core * 0.45 * (1.0 - along * 0.6));
        return vec4<f32>(col * alpha, clamp(alpha, 0.0, 1.0));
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
    return vec4<f32>(col * alpha, clamp(alpha, 0.0, 1.0));
}
