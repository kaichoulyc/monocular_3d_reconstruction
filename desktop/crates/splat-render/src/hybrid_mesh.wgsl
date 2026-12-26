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
