struct Uniforms {
    world_to_camera_c0: vec4<f32>,
    world_to_camera_c1: vec4<f32>,
    world_to_camera_c2: vec4<f32>,
    camera_pos_and_focal: vec4<f32>,
    frame_and_pan: vec4<f32>,
    params: vec4<f32>,    // x=ewa_filter, y=use_mip_comp, z=near_plane, w=sh_degree
    sh_scales: vec4<f32>, // xyz=scales for bands 1..3, w=time_rad
    fx_params: vec4<f32>, // x=water_amp, y=water_speed, z=light_boost, w=light_count
    depth_proj: vec4<f32>, // x=far/(far-near), y=-(far*near)/(far-near), z=use_proj_z, w=target_is_srgb
};

struct DynLight {
    pos_and_radius: vec4<f32>,   // xyz=position_cv, w=radius_m
    color_and_energy: vec4<f32>, // rgb=color, w=energy
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> pos_alpha_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> geom_buf: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> sh0_buf: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sh1_buf: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> sh2_buf: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> lights_buf: array<DynLight>;
@group(0) @binding(7) var<storage, read> layer_flags_buf: array<u32>;

struct SplatInstance {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) sort_index: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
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

fn cull_vertex() -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0, 0.0);
    out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}

fn eval_sh_rest(idx: u32, sh_deg: u32, dir: vec3<f32>) -> vec3<f32> {
    if sh_deg == 0u {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let sh_x = dir.x;
    let sh_y = dir.y;
    let sh_z = dir.z;
    let s0 = sh0_buf[idx];
    let a0 = unpack_snorm4x8u(s0.x);
    let a1 = unpack_snorm4x8u(s0.y);
    let a2 = unpack_snorm4x8u(s0.z);
    let a3 = unpack_snorm4x8u(s0.w);
    let c0 = vec3<f32>(a0.x, a0.y, a0.z);
    let c1 = vec3<f32>(a0.w, a1.x, a1.y);
    let c2 = vec3<f32>(a1.z, a1.w, a2.x);
    var delta = u.sh_scales.x * (
        -0.4886025119029199 * sh_y * c0
        + 0.4886025119029199 * sh_z * c1
        - 0.4886025119029199 * sh_x * c2
    );
    if sh_deg >= 2u {
        let s1 = sh1_buf[idx];
        let b0 = unpack_snorm4x8u(s1.x);
        let b1 = unpack_snorm4x8u(s1.y);
        let c3 = vec3<f32>(a2.y, a2.z, a2.w);
        let c4 = vec3<f32>(a3.x, a3.y, a3.z);
        let c5 = vec3<f32>(a3.w, b0.x, b0.y);
        let c6 = vec3<f32>(b0.z, b0.w, b1.x);
        let c7 = vec3<f32>(b1.y, b1.z, b1.w);
        let xx = sh_x * sh_x;
        let yy = sh_y * sh_y;
        let zz = sh_z * sh_z;
        let xy = sh_x * sh_y;
        let yz = sh_y * sh_z;
        let xz = sh_x * sh_z;
        delta += u.sh_scales.y * (
            1.0925484305920792 * xy * c3
            - 1.0925484305920792 * yz * c4
            + 0.31539156525252005 * (2.0 * zz - xx - yy) * c5
            - 1.0925484305920792 * xz * c6
            + 0.5462742152960396 * (xx - yy) * c7
        );
        if sh_deg >= 3u {
            let s2 = sh2_buf[idx];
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
            delta += u.sh_scales.z * (
                -0.5900435899266435 * sh_y * (3.0 * xx - yy) * c8
                + 2.890611442640554 * xy * sh_z * c9
                - 0.4570457994644658 * sh_y * (4.0 * zz - xx - yy) * c10
                + 0.3731763325901154 * sh_z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * c11
                - 0.4570457994644658 * sh_x * (4.0 * zz - xx - yy) * c12
                + 1.445305721320277 * sh_z * (xx - yy) * c13
                - 0.5900435899266435 * sh_x * (xx - 3.0 * yy) * c14
            );
        }
    }
    return delta;
}

@vertex
fn vs_main(in: SplatInstance) -> VertexOutput {
    let idx = in.sort_index;
    let layer_flag = layer_flags_buf[min(idx, arrayLength(&layer_flags_buf) - 1u)];
    _ = layer_flag;
    let pos_alpha = pos_alpha_buf[idx];
    var world_pos = pos_alpha.xyz;

    // Optional subtle periodic water wave offset when active in Hybrid 3D.
    if u.fx_params.x > 0.001 && world_pos.y > 0.0 {
        let phase = u.sh_scales.w * u.fx_params.y;
        world_pos.y += sin(world_pos.x * 1.4 + world_pos.z * 0.9 + phase) * (u.fx_params.x * 0.025);
    }

    let world_to_camera = mat3x3<f32>(
        u.world_to_camera_c0.xyz,
        u.world_to_camera_c1.xyz,
        u.world_to_camera_c2.xyz,
    );
    let camera_pos = u.camera_pos_and_focal.xyz;
    let focal = u.camera_pos_and_focal.w;
    let frame = u.frame_and_pan.xy;
    let pan = u.frame_and_pan.zw;
    let ewa_filter = u.params.x;
    let use_mip_comp = u.params.y;
    let near_plane = u.params.z;
    let sh_deg = u32(u.params.w + 0.5);

    let p_cam = world_to_camera * (world_pos - camera_pos);
    if p_cam.z < near_plane {
        return cull_vertex();
    }

    let geom = geom_buf[idx];
    let ls01 = unpack2x16float(geom.x);
    let ls2r = unpack2x16float(geom.y);
    let dcgb = unpack2x16float(geom.z);
    let scale = exp(vec3<f32>(ls01.x, ls01.y, ls2r.x));
    let q = decode_quat(geom.w);
    let w = q.x;
    let qx = q.y;
    let qy = q.z;
    let qz = q.w;
    let rotation = mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + w * qz), 2.0 * (qx * qz - w * qy)),
        vec3<f32>(2.0 * (qx * qy - w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + w * qx)),
        vec3<f32>(2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)),
    );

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
    let comp = select(1.0, sqrt(clamp(det_orig / det_blur, 0.0, 1.0)), use_mip_comp > 0.5);

    let eff_alpha = pos_alpha.w * comp;
    if eff_alpha < (1.0 / 255.0) {
        return cull_vertex();
    }

    let half_trace = 0.5 * (a + d);
    let radius = length(vec2<f32>(0.5 * (a - d), b));
    let major = half_trace + radius;
    let minor = max(ewa_filter, half_trace - radius);
    let max_sigma = min(3.33, sqrt(2.0 * log(eff_alpha * 255.0)));
    let rx = min(sqrt(major) * max_sigma, 1024.0);
    let ry = min(sqrt(minor) * max_sigma, 1024.0);

    let center_px = p_cam.xy * proj + pan;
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

    var rgb = vec3<f32>(ls2r.y, dcgb.x, dcgb.y);
    if sh_deg > 0u {
        let dir = normalize(world_pos - camera_pos);
        rgb += eval_sh_rest(idx, sh_deg, dir);
    }

    // Dynamic light emissive glow modulation matching splatEffectsDyno.js (dual-lobe highlight-preserving bounce).
    let light_count = u32(u.fx_params.w + 0.5);
    if light_count > 0u {
        let n_lights = min(light_count, 64u);
        var fx_add = vec3<f32>(0.0, 0.0, 0.0);
        for (var li = 0u; li < n_lights; li = li + 1u) {
            let l = lights_buf[li];
            let r = max(l.pos_and_radius.w, 0.01);
            let r2 = r * r;
            let dvec = world_pos - l.pos_and_radius.xyz;
            let d2 = dot(dvec, dvec);
            if d2 < r2 * 12.25 && l.color_and_energy.w > 0.001 {
                let inv_r2 = 1.0 / r2;
                let att_core = exp(-1.1 * d2 * inv_r2);
                let att_bounce = 0.42 * exp(-0.22 * d2 * inv_r2);
                fx_add += l.color_and_energy.rgb * (l.color_and_energy.w * (att_core + att_bounce));
            }
        }
        rgb += fx_add * (0.45 + 0.55 * (vec3<f32>(1.0) - clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0))));
    }

    let z_ndc = select(
        0.0,
        clamp((u.depth_proj.x * p_cam.z + u.depth_proj.y) / max(p_cam.z, near_plane), 0.0, 1.0),
        u.depth_proj.z > 0.5,
    );
    var out: VertexOutput;
    out.clip_position = vec4<f32>(pixel / frame * vec2<f32>(2.0, -2.0), z_ndc, 1.0);
    out.local = local;
    out.color = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), eff_alpha);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let r2 = dot(in.local, in.local);
    if r2 > 11.1 {
        discard;
    }
    let alpha = min(0.99, in.color.a * exp(-0.5 * r2));
    if alpha < (1.0 / 255.0) {
        discard;
    }
    let rgb = select(in.color.rgb, srgb_to_linear(in.color.rgb), u.depth_proj.w > 0.5);
    return vec4<f32>(rgb * alpha, alpha);
}
