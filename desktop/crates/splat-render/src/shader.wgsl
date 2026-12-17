struct Uniforms {
    world_to_camera_c0: vec4<f32>,
    world_to_camera_c1: vec4<f32>,
    world_to_camera_c2: vec4<f32>,
    ndc_to_camera_and_focus: vec4<f32>,
    frame_and_pan: vec4<f32>,
    focal_and_pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct SplatInput {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) center: vec3<f32>,
    @location(1) scale: vec3<f32>,
    @location(2) rgba: vec4<f32>,
    @location(3) encoded_q: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: SplatInput) -> VertexOutput {
    var out: VertexOutput;
    let world_to_camera = mat3x3<f32>(
        u.world_to_camera_c0.xyz,
        u.world_to_camera_c1.xyz,
        u.world_to_camera_c2.xyz,
    );
    let ndc_to_camera = u.ndc_to_camera_and_focus.xyz;
    let focus_depth = u.ndc_to_camera_and_focus.w;
    let frame = u.frame_and_pan.xy;
    let pan = u.frame_and_pan.zw;
    let focal = u.focal_and_pad.x;

    let focus = vec3<f32>(0.0, 0.0, focus_depth);
    let point = world_to_camera * (in.center * ndc_to_camera - focus) + focus;
    if point.z < 0.0001 {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.local = vec2<f32>(0.0, 0.0);
        out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return out;
    }

    // The packed quaternion is ordered w, x, y, z.
    var q = (in.encoded_q * 255.0 - 128.0) / 127.0;
    if dot(q, q) < 0.0001 {
        q = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    } else {
        q = normalize(q);
    }
    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        vec3<f32>(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        vec3<f32>(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    );

    let projection = focal / point.z;
    let dx = vec3<f32>(projection, 0.0, -projection * point.x / point.z);
    let dy = vec3<f32>(0.0, projection, -projection * point.y / point.z);
    let px = ((dx * world_to_camera) * ndc_to_camera) * rotation * in.scale;
    let py = ((dy * world_to_camera) * ndc_to_camera) * rotation * in.scale;

    let a = dot(px, px) + 0.1;
    let b = dot(px, py);
    let d = dot(py, py) + 0.1;
    let half_trace = 0.5 * (a + d);
    let radius = length(vec2<f32>(0.5 * (a - d), b));
    let major = half_trace + radius;
    let minor = max(0.1, half_trace - radius);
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
    let local = corner * 2.8;
    let ellipse = axis * local.x * min(sqrt(major), 768.0)
        + vec2<f32>(-axis.y, axis.x) * local.y * min(sqrt(minor), 768.0);
    let pixel = point.xy * projection + pan + ellipse;

    out.clip_position = vec4<f32>(pixel / frame * vec2<f32>(2.0, -2.0), 0.0, 1.0);
    out.local = local;
    out.color = in.rgba;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let alpha = in.color.a * exp(-0.5 * dot(in.local, in.local));
    if alpha < 0.006 {
        discard;
    }
    return vec4<f32>(in.color.rgb * alpha, alpha);
}
