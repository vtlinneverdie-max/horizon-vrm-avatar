fn world_drawn(world: &mut WorldDrawn<'_>) {
    if world.size[0] == 0 || world.size[1] == 0 {
        return;
    }

    struct GpuMesh {
        vertex_buffer: wgpu::Buffer,
        index_buffer: wgpu::Buffer,
        index_count: u32,
        material_index: usize,
        bounds_center: [f32; 3],
    }

    struct GpuMaterial {
        bind_group: wgpu::BindGroup,
        alpha_mode: u32,
        double_sided: bool,
        render_queue: i32,
        outline_enabled: bool,
        surface_kind: u32,
    }

    struct OffscreenTargets {
        size: [u32; 2],
        bloom_size: [u32; 2],
        _msaa_color: wgpu::Texture,
        msaa_color_view: wgpu::TextureView,
        _resolve_color: wgpu::Texture,
        _resolve_color_view: wgpu::TextureView,
        _msaa_depth: wgpu::Texture,
        msaa_depth_view: wgpu::TextureView,
        _hair_depth: wgpu::Texture,
        hair_depth_view: wgpu::TextureView,
        _avatar_depth: wgpu::Texture,
        avatar_depth_view: wgpu::TextureView,
        _bloom_a: wgpu::Texture,
        bloom_a_view: wgpu::TextureView,
        _bloom_b: wgpu::Texture,
        bloom_b_view: wgpu::TextureView,
        bloom_h_bg: wgpu::BindGroup,
        bloom_v_bg: wgpu::BindGroup,
        composite_bg: wgpu::BindGroup,
    }

    struct GpuAvatarRenderer {
        shader: wgpu::ShaderModule,
        composite_shader: wgpu::ShaderModule,
        frame_bgl: wgpu::BindGroupLayout,
        prepass_frame_bgl: wgpu::BindGroupLayout,
        mat_bgl: wgpu::BindGroupLayout,
        bloom_bgl: wgpu::BindGroupLayout,
        composite_bgl: wgpu::BindGroupLayout,
        pipeline_layout: wgpu::PipelineLayout,
        prepass_opaque_pipeline_layout: wgpu::PipelineLayout,
        prepass_mask_pipeline_layout: wgpu::PipelineLayout,
        shadow_pipeline_layout: wgpu::PipelineLayout,
        composite_pipeline_layout: wgpu::PipelineLayout,
        sampler: wgpu::Sampler,
        matcap_sampler: wgpu::Sampler,
        fallback_white_srgb: wgpu::TextureView,
        fallback_black_srgb: wgpu::TextureView,
        fallback_flat_normal: wgpu::TextureView,
        fallback_white_linear: wgpu::TextureView,
        frame_uniform_buf: wgpu::Buffer,
        post_uniform_buf: wgpu::Buffer,
        joint_buf: wgpu::Buffer,
        pipelines: ::std::collections::HashMap<(u32, bool), wgpu::RenderPipeline>,
        hair_depth_pipelines: ::std::collections::HashMap<(bool, bool), wgpu::RenderPipeline>,
        avatar_depth_pipelines: ::std::collections::HashMap<(bool, bool), wgpu::RenderPipeline>,
        outline_pipeline: ::core::option::Option<wgpu::RenderPipeline>,
        contact_shadow_pipeline: ::core::option::Option<wgpu::RenderPipeline>,
        bloom_h_pipeline: wgpu::RenderPipeline,
        bloom_v_pipeline: wgpu::RenderPipeline,
        composite_pipelines: ::std::collections::HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
        offscreen: ::core::option::Option<OffscreenTargets>,
        meshes: ::std::vec::Vec<GpuMesh>,
        materials: ::std::vec::Vec<GpuMaterial>,
        opaque_order: ::std::vec::Vec<usize>,
        mask_order: ::std::vec::Vec<usize>,
        blend_order: ::std::vec::Vec<usize>,
        hair_opaque_order: ::std::vec::Vec<usize>,
        hair_mask_order: ::std::vec::Vec<usize>,
        uploaded_revision: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PostUniform {
        texel_size: [f32; 2], // 1.0 / bloom_w, 1.0 / bloom_h
        apply_tonemap: f32,   // 1.0 for SDR, 0.0 for HDR (Rgba16Float)
        bloom_strength: f32,  // 0.24
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FrameUniform {
        view_proj: [[f32; 4]; 4],
        inv_view_proj: [[f32; 4]; 4],
        model_offset_scale: [f32; 4], // xyz = player - camera, w = scale
        sun_dir_light: [f32; 4],      // xyz = world key light dir (y >= 0.22), w = sky_light_factor (0..1)
        ambient_rgb: [f32; 4],        // xyz = linear ambient_light_color, w = hurt flash intensity 0..1
        depth_params: [f32; 4],       // xy = depth_size / size, zw = depth_size - 1; z < 0 disables test
        viewport_shadow: [f32; 4],    // xy = viewport size, z = contact_shadow_strength, w = shadow radius
        sky_light_tint: [f32; 4],     // rgb = linear sky_light_color, w = sky_l * sky_light_factor (0..1)
        block_light_info: [f32; 4],   // rgb = block_light_tint (warm orange default), w = blk_l (0..1)
        sunrise_nv: [f32; 4],         // rgb = linear sunrise_color, w = sunrise_color[3] (strength)
        fog_color_water: [f32; 4],    // rgb = linear fog/water_fog color, w = underwater (1.0 or 0.0)
        fog_params: [f32; 4],         // x = env_start, y = env_end, z = rd_end, w = night_vision (0..1)
        head_forward_pad: [f32; 4],   // xyz = unified world-space head forward unit axis
        head_right_pad: [f32; 4],     // xyz = unified world-space head right unit axis
        foot_l_rel: [f32; 4],         // xyz = left foot position relative to camera
        foot_r_rel: [f32; 4],         // xyz = right foot position relative to camera
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MaterialUniform {
        base_color: [f32; 4],
        shade_color: [f32; 4],
        emission_color: [f32; 4], // rgb = emission factor, w = normal_scale
        rim_color: [f32; 4],      // rgb = rim color, w = rim_fresnel_power
        outline_color: [f32; 4],  // rgb = outline color, w = outline_width
        matcap_color: [f32; 4],   // rgb = matcap factor, w = rim_lift
        params0: [f32; 4],        // x = alpha_cutoff, y = alpha_mode, z = shading_shift, w = shading_toony
        params1: [f32; 4],        // x = rim_lighting_mix, y = outline_width_mode, z = outline_color_mode, w = outline_lighting_mix
        extra_params: [f32; 4],   // x = surface_kind (0..4), y = metallic (reserved), z = roughness (reserved), w = ao
    }

    fn as_bytes<T>(value: &T) -> &[u8] {
        // Plain-old-data repr(C) uniform structs only (all f32 arrays).
        unsafe {
            ::core::slice::from_raw_parts(
                (value as *const T) as *const u8,
                ::core::mem::size_of::<T>(),
            )
        }
    }

    fn slice_as_bytes<T>(values: &[T]) -> &[u8] {
        unsafe {
            ::core::slice::from_raw_parts(
                values.as_ptr() as *const u8,
                values.len() * ::core::mem::size_of::<T>(),
            )
        }
    }

    fn make_buffer(
        device: &wgpu::Device,
        label: &str,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let size = data.len().max(16) as u64;
        let aligned = (size + 3) & !3;
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn calc_mip_levels(w: u32, h: u32) -> u32 {
        (32 - w.max(h).leading_zeros()).max(1)
    }

    fn srgb_to_linear_f32(c: f32) -> f32 {
        let s = c.clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }

    fn build_srgb_lut() -> [f32; 256] {
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    }

    fn linear_to_srgb_u8(c: f32) -> u8 {
        let x = c.clamp(0.0, 1.0);
        let s = if x <= 0.0031308 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    }

    fn downsample_rgba_srgb(
        src: &[u8],
        sw: u32,
        sh: u32,
        lut: &[f32; 256],
    ) -> (u32, u32, ::std::vec::Vec<u8>) {
        let nw = (sw / 2).max(1);
        let nh = (sh / 2).max(1);
        let mut dst = ::std::vec::Vec::with_capacity((nw as usize) * (nh as usize) * 4);
        let sw_u = sw as usize;
        for y in 0..nh {
            let sy0 = (y * 2).min(sh - 1) as usize;
            let sy1 = (y * 2 + 1).min(sh - 1) as usize;
            for x in 0..nw {
                let sx0 = (x * 2).min(sw - 1) as usize;
                let sx1 = (x * 2 + 1).min(sw - 1) as usize;
                let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
                let mut a_sum = 0.0f32;
                let mut rw = 0.0f32;
                let mut gw = 0.0f32;
                let mut bw = 0.0f32;
                let mut ru = 0.0f32;
                let mut gu = 0.0f32;
                let mut bu = 0.0f32;
                for (px, py) in coords {
                    let i = (py * sw_u + px) * 4;
                    let r = lut[src[i] as usize];
                    let g = lut[src[i + 1] as usize];
                    let b = lut[src[i + 2] as usize];
                    let a = src[i + 3] as f32 / 255.0;
                    a_sum += a;
                    rw += r * a;
                    gw += g * a;
                    bw += b * a;
                    ru += r;
                    gu += g;
                    bu += b;
                }
                let (r_out, g_out, b_out) = if a_sum > 1e-4 {
                    (rw / a_sum, gw / a_sum, bw / a_sum)
                } else {
                    (ru * 0.25, gu * 0.25, bu * 0.25)
                };
                let a_avg = a_sum * 0.25;
                dst.push(linear_to_srgb_u8(r_out));
                dst.push(linear_to_srgb_u8(g_out));
                dst.push(linear_to_srgb_u8(b_out));
                dst.push((a_avg * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            }
        }
        (nw, nh, dst)
    }

    fn downsample_rgba_linear(
        src: &[u8],
        sw: u32,
        sh: u32,
    ) -> (u32, u32, ::std::vec::Vec<u8>) {
        let nw = (sw / 2).max(1);
        let nh = (sh / 2).max(1);
        let mut dst = ::std::vec::Vec::with_capacity((nw as usize) * (nh as usize) * 4);
        let sw_u = sw as usize;
        for y in 0..nh {
            let sy0 = (y * 2).min(sh - 1) as usize;
            let sy1 = (y * 2 + 1).min(sh - 1) as usize;
            for x in 0..nw {
                let sx0 = (x * 2).min(sw - 1) as usize;
                let sx1 = (x * 2 + 1).min(sw - 1) as usize;
                let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut a_sum = 0u32;
                for (px, py) in coords {
                    let i = (py * sw_u + px) * 4;
                    r_sum += src[i] as u32;
                    g_sum += src[i + 1] as u32;
                    b_sum += src[i + 2] as u32;
                    a_sum += src[i + 3] as u32;
                }
                dst.push(((r_sum + 2) / 4) as u8);
                dst.push(((g_sum + 2) / 4) as u8);
                dst.push(((b_sum + 2) / 4) as u8);
                dst.push(((a_sum + 2) / 4) as u8);
            }
        }
        (nw, nh, dst)
    }

    fn create_1x1_texture_view(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        rgba: [u8; 4],
        is_srgb: bool,
    ) -> wgpu::TextureView {
        let format = if is_srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn upload_texture_view(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        rgba: &[u8],
        is_srgb: bool,
        srgb_lut: &[f32; 256],
    ) -> wgpu::TextureView {
        let w = w.max(1);
        let h = h.max(1);
        let mip_levels = calc_mip_levels(w, h);
        let format = if is_srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if is_srgb { "vrm_tex_srgb" } else { "vrm_tex_lin" }),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let mut cur_w = w;
        let mut cur_h = h;
        let mut cur_rgba = rgba.to_vec();
        for mip in 0..mip_levels {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &cur_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cur_w * 4),
                    rows_per_image: Some(cur_h),
                },
                wgpu::Extent3d {
                    width: cur_w,
                    height: cur_h,
                    depth_or_array_layers: 1,
                },
            );
            if mip + 1 < mip_levels {
                let (nw, nh, next) = if is_srgb {
                    downsample_rgba_srgb(&cur_rgba, cur_w, cur_h, srgb_lut)
                } else {
                    downsample_rgba_linear(&cur_rgba, cur_w, cur_h)
                };
                cur_w = nw;
                cur_h = nh;
                cur_rgba = next;
            }
        }
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    const WGSL: &str = r#"
struct FrameUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    model_offset_scale: vec4<f32>,
    sun_dir_light: vec4<f32>,
    ambient_rgb: vec4<f32>,
    depth_params: vec4<f32>,
    viewport_shadow: vec4<f32>,
    sky_light_tint: vec4<f32>,
    block_light_info: vec4<f32>,
    sunrise_nv: vec4<f32>,
    fog_color_water: vec4<f32>,
    fog_params: vec4<f32>,
    head_forward_pad: vec4<f32>,
    head_right_pad: vec4<f32>,
    foot_l_rel: vec4<f32>,
    foot_r_rel: vec4<f32>,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    emission_color: vec4<f32>, // rgb = emission factor, w = normal_scale
    rim_color: vec4<f32>,      // rgb = rim color, w = rim_fresnel_power
    outline_color: vec4<f32>,  // rgb = outline color, w = outline_width
    matcap_color: vec4<f32>,   // rgb = matcap factor, w = rim_lift
    params0: vec4<f32>,        // x = alpha_cutoff, y = alpha_mode, z = shading_shift, w = shading_toony
    params1: vec4<f32>,        // x = rim_lighting_mix, y = outline_width_mode, z = outline_color_mode, w = outline_lighting_mix
    extra_params: vec4<f32>,   // x = surface_kind (0..4), y = metallic, z = roughness, w = ao
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var<storage, read> joints: array<mat4x4<f32>>;
@group(0) @binding(2) var world_depth: texture_depth_2d;
@group(0) @binding(3) var hair_depth: texture_depth_2d;
@group(0) @binding(4) var avatar_depth: texture_depth_2d;

@group(1) @binding(0) var<uniform> mat: MaterialUniform;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var shade_tex: texture_2d<f32>;
@group(1) @binding(3) var bump_tex: texture_2d<f32>;
@group(1) @binding(4) var matcap_tex: texture_2d<f32>;
@group(1) @binding(5) var emission_tex: texture_2d<f32>;
@group(1) @binding(6) var rim_tex: texture_2d<f32>;
@group(1) @binding(7) var outline_width_tex: texture_2d<f32>;
@group(1) @binding(8) var tex_smp: sampler;
@group(1) @binding(9) var matcap_smp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
    @location(5) tangent: vec4<f32>,
    @location(6) smooth_normal_face: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) rel_pos: vec3<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) face_factor: f32,
};

struct OutlineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) width_mask: f32,
    @location(2) rel_pos: vec3<f32>,
    @location(3) face_factor: f32,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

struct HairDepthVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct MaskFsOut {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
};

fn compute_skin(j: vec4<u32>, w: vec4<f32>) -> mat4x4<f32> {
    return
        joints[j.x] * w.x +
        joints[j.y] * w.y +
        joints[j.z] * w.z +
        joints[j.w] * w.w;
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let skin = compute_skin(v.joints, v.weights);
    let skinned_pos = (skin * vec4<f32>(v.pos, 1.0)).xyz;
    let skinned_nrm = (skin * vec4<f32>(v.normal, 0.0)).xyz;
    let skinned_tan = (skin * vec4<f32>(v.tangent.xyz, 0.0)).xyz;
    let rel_pos = skinned_pos * frame.model_offset_scale.w + frame.model_offset_scale.xyz;

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel_pos, 1.0);
    out.normal = normalize(skinned_nrm + vec3<f32>(0.0, 1e-5, 0.0));
    out.uv = v.uv;
    out.rel_pos = rel_pos;
    let t_len = length(skinned_tan);
    let t_norm = select(vec3<f32>(1.0, 0.0, 0.0), skinned_tan / max(t_len, 1e-5), t_len > 1e-5);
    out.tangent = vec4<f32>(t_norm, v.tangent.w);
    out.face_factor = v.smooth_normal_face.w;
    return out;
}

@vertex
fn vs_outline(v: VsIn) -> OutlineVsOut {
    let skin = compute_skin(v.joints, v.weights);
    let skinned_pos = (skin * vec4<f32>(v.pos, 1.0)).xyz;
    let skinned_snrm = (skin * vec4<f32>(v.smooth_normal_face.xyz, 0.0)).xyz;
    let sn_len = length(skinned_snrm);
    let n_smooth = select(vec3<f32>(0.0, 1.0, 0.0), skinned_snrm / max(sn_len, 1e-5), sn_len > 1e-5);

    let rel_pos = skinned_pos * frame.model_offset_scale.w + frame.model_offset_scale.xyz;
    let dist = length(rel_pos);
    let width_mask = textureSampleLevel(outline_width_tex, tex_smp, v.uv, 0.0).g;
    let face_w = v.smooth_normal_face.w;

    let base_w = mat.outline_color.w;
    var mat_scale = 0.0;
    if (mat.params1.y > 1.5) {
        // ScreenCoordinates: normalized proportion without over-inflation
        mat_scale = clamp(base_w / 0.0030, 0.65, 1.25);
    } else if (mat.params1.y > 0.5) {
        // WorldCoordinates: normalized proportion without over-inflation
        mat_scale = clamp(base_w / 0.0015, 0.65, 1.25);
    }

    // Distance-compensated target pixel width:
    // near (<2.5m): ~0.95..1.25px, mid (2.5..10m): ~1.25..1.32px continuous, far (>14m): fade to 0.5px
    let near_to_mid = mix(0.95, 1.30, smoothstep(0.8, 3.0, dist));
    let dist_px = mix(near_to_mid, 0.50, smoothstep(10.5, 18.0, dist));
    let face_scale = mix(1.0, 0.42, smoothstep(0.35, 0.45, face_w));
    let px_width = dist_px * mat_scale * width_mask * face_scale;

    // FOV-compensated Clip Space extrusion
    let clip_base = frame.view_proj * vec4<f32>(rel_pos, 1.0);
    let clip_n = (frame.view_proj * vec4<f32>(n_smooth, 0.0)).xy;
    let clip_n_len = length(clip_n);
    let clip_n_dir = select(vec2<f32>(0.0, 0.0), clip_n / max(clip_n_len, 1e-5), clip_n_len > 1e-5);
    let vp_size = max(frame.viewport_shadow.xy, vec2<f32>(1.0, 1.0));
    let clip_off = clip_n_dir * (px_width * 2.0 / vp_size) * clip_base.w;
    // Slight Reverse-Z depth push-back avoids Z-fighting on thin hair/cloth cards
    let clip = vec4<f32>(
        clip_base.x + clip_off.x,
        clip_base.y + clip_off.y,
        clip_base.z - 0.00004 * clip_base.w,
        clip_base.w,
    );

    var out: OutlineVsOut;
    out.clip_pos = clip;
    out.uv = v.uv;
    out.width_mask = width_mask;
    out.rel_pos = rel_pos;
    out.face_factor = face_w;
    return out;
}

@vertex
fn vs_contact_shadow(@builtin(vertex_index) vid: u32) -> ShadowVsOut {
    // 36 vertices forming an outward-wound CCW cube around the avatar's feet.
    var cube_pos = array<vec3<f32>, 36>(
        // +Z
        vec3<f32>(-1.0, 0.0,  1.0), vec3<f32>( 1.0, 0.0,  1.0), vec3<f32>( 1.0, 1.0,  1.0),
        vec3<f32>(-1.0, 0.0,  1.0), vec3<f32>( 1.0, 1.0,  1.0), vec3<f32>(-1.0, 1.0,  1.0),
        // -Z
        vec3<f32>( 1.0, 0.0, -1.0), vec3<f32>(-1.0, 0.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0),
        vec3<f32>( 1.0, 0.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>( 1.0, 1.0, -1.0),
        // +X
        vec3<f32>( 1.0, 0.0,  1.0), vec3<f32>( 1.0, 0.0, -1.0), vec3<f32>( 1.0, 1.0, -1.0),
        vec3<f32>( 1.0, 0.0,  1.0), vec3<f32>( 1.0, 1.0, -1.0), vec3<f32>( 1.0, 1.0,  1.0),
        // -X
        vec3<f32>(-1.0, 0.0, -1.0), vec3<f32>(-1.0, 0.0,  1.0), vec3<f32>(-1.0, 1.0,  1.0),
        vec3<f32>(-1.0, 0.0, -1.0), vec3<f32>(-1.0, 1.0,  1.0), vec3<f32>(-1.0, 1.0, -1.0),
        // +Y
        vec3<f32>(-1.0, 1.0,  1.0), vec3<f32>( 1.0, 1.0,  1.0), vec3<f32>( 1.0, 1.0, -1.0),
        vec3<f32>(-1.0, 1.0,  1.0), vec3<f32>( 1.0, 1.0, -1.0), vec3<f32>(-1.0, 1.0, -1.0),
        // -Y
        vec3<f32>(-1.0, 0.0, -1.0), vec3<f32>( 1.0, 0.0, -1.0), vec3<f32>( 1.0, 0.0,  1.0),
        vec3<f32>(-1.0, 0.0, -1.0), vec3<f32>( 1.0, 0.0,  1.0), vec3<f32>(-1.0, 0.0,  1.0)
    );
    let r = max(frame.viewport_shadow.w, 0.12);
    let p = cube_pos[vid];
    let box_r = r * 1.45;
    let local = vec3<f32>(p.x * box_r, mix(-0.55, 0.25, p.y), p.z * box_r);
    let rel_pos = frame.model_offset_scale.xyz + local;
    var out: ShadowVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel_pos, 1.0);
    return out;
}

@vertex
fn vs_hair_depth_opaque(v: VsIn) -> @builtin(position) vec4<f32> {
    let skin = compute_skin(v.joints, v.weights);
    let skinned_pos = (skin * vec4<f32>(v.pos, 1.0)).xyz;
    let rel_pos = skinned_pos * frame.model_offset_scale.w + frame.model_offset_scale.xyz;
    return frame.view_proj * vec4<f32>(rel_pos, 1.0);
}

@vertex
fn vs_hair_depth_mask(v: VsIn) -> HairDepthVsOut {
    let skin = compute_skin(v.joints, v.weights);
    let skinned_pos = (skin * vec4<f32>(v.pos, 1.0)).xyz;
    let rel_pos = skinned_pos * frame.model_offset_scale.w + frame.model_offset_scale.xyz;
    var out: HairDepthVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel_pos, 1.0);
    out.uv = v.uv;
    return out;
}

fn is_world_occluded(clip_pos: vec4<f32>) -> bool {
    if (frame.depth_params.z < 0.0) {
        return false;
    }
    let max_coord = frame.depth_params.zw;
    let coord = clamp(floor(clip_pos.xy * frame.depth_params.xy), vec2<f32>(0.0), max_coord);
    let world_z = textureLoad(world_depth, vec2<i32>(coord), 0);
    return clip_pos.z < world_z;
}

@fragment
fn fs_hair_depth(in: HairDepthVsOut) {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let col_a = base.a * mat.base_color.a;
    let cutoff = select(mat.params0.x, max(mat.params0.x, 0.35), mat.params0.y > 1.5);
    if (col_a < cutoff) {
        discard;
    }
}

@fragment
fn fs_avatar_depth_opaque(@builtin(position) clip_pos: vec4<f32>) {
    if (is_world_occluded(clip_pos)) {
        discard;
    }
}

@fragment
fn fs_avatar_depth_mask(in: HairDepthVsOut) {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let col_a = base.a * mat.base_color.a;
    if (is_world_occluded(in.clip_pos) || col_a < mat.params0.x) {
        discard;
    }
}

fn apply_bump_normal(
    normal_in: vec3<f32>,
    tangent_in: vec4<f32>,
    nmap_sample: vec3<f32>,
    face_factor: f32,
    is_front: bool,
) -> vec3<f32> {
    let n_sign = select(-1.0, 1.0, is_front);
    let n_geom = normalize(normal_in) * n_sign;
    let t_proj = tangent_in.xyz - n_geom * dot(n_geom, tangent_in.xyz);
    let t_len = length(t_proj);
    if (t_len < 1e-4) {
        return n_geom;
    }
    let t = t_proj / t_len;
    let b = cross(n_geom, t) * tangent_in.w;
    let nmap = nmap_sample * 2.0 - vec3<f32>(1.0);
    let bs = mat.emission_color.w * (1.0 - 0.75 * face_factor);
    let perturbed = t * (nmap.x * bs) + b * (nmap.y * bs) + n_geom * max(nmap.z, 0.01);
    let p_len = length(perturbed);
    return select(n_geom, perturbed / max(p_len, 1e-5), p_len > 1e-5);
}

fn apply_world_fog(color: vec3<f32>, rel_pos: vec3<f32>) -> vec3<f32> {
    let dist = length(rel_pos);
    let fog_col = frame.fog_color_water.rgb;
    let underwater = frame.fog_color_water.w;
    let env_start = frame.fog_params.x;
    let env_end = frame.fog_params.y;
    let rd_end = frame.fog_params.z;

    var res = color;
    if (underwater > 0.5) {
        let water_tint = mix(
            vec3<f32>(0.24, 0.62, 0.72),
            max(fog_col, vec3<f32>(0.04, 0.16, 0.24)),
            0.55,
        );
        res = res * mix(vec3<f32>(1.0), water_tint * 1.15, 0.32);
        let w_start = select(0.5, min(env_start, 2.0), env_end > env_start);
        let w_end = select(18.0, min(env_end, 24.0), env_end > env_start);
        let water_fog_t = smoothstep(w_start, max(w_end, w_start + 0.1), dist) * 0.85;
        res = mix(res, fog_col, clamp(water_fog_t, 0.0, 0.88));
    } else {
        var f_start = env_start;
        var f_end = env_end;
        if (f_end <= f_start && rd_end > 1.0) {
            f_start = rd_end * 0.75;
            f_end = rd_end;
        }
        if (f_end > f_start) {
            let fog_t = smoothstep(f_start, f_end, dist);
            res = mix(res, fog_col, fog_t);
        }
    }
    return res;
}

fn sample_hair_shadow_tap(
    sample_px: vec2<f32>,
    vp_size: vec2<f32>,
    face_z: f32,
    cam_dist: f32,
) -> f32 {
    let max_px = max(vp_size - vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0));
    let coord = clamp(floor(sample_px), vec2<f32>(0.0), max_px);
    let hair_z = textureLoad(hair_depth, vec2<i32>(coord), 0);
    // Reverse-Z: hair_z must be written (> 0) and strictly closer than face pixel
    if (hair_z <= face_z + 0.00005) {
        return 0.0;
    }
    let ndc_x = ((coord.x + 0.5) / max(vp_size.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((coord.y + 0.5) / max(vp_size.y, 1.0)) * 2.0;
    let hair_rel4 = frame.inv_view_proj * vec4<f32>(ndc_x, ndc_y, hair_z, 1.0);
    if (abs(hair_rel4.w) < 1e-6) {
        return 0.0;
    }
    let hair_rel = hair_rel4.xyz / hair_rel4.w;
    let depth_diff = cam_dist - length(hair_rel);
    if (depth_diff <= 0.001 || depth_diff >= 0.28) {
        return 0.0;
    }
    return smoothstep(0.28, 0.14, depth_diff);
}

fn compute_hair_cast_shadow(
    clip_pos: vec4<f32>,
    rel_pos: vec3<f32>,
    l: vec3<f32>,
    l_fwd: f32,
    face_factor: f32,
) -> f32 {
    let vp_size = frame.viewport_shadow.xy;
    if (vp_size.x < 1.0 || vp_size.y < 1.0) {
        return 0.0;
    }
    let front_mod = smoothstep(-0.2, 0.3, l_fwd);
    if (front_mod <= 0.001) {
        return 0.0;
    }
    let p_lit_clip = frame.view_proj * vec4<f32>(rel_pos + l * 0.04, 1.0);
    let lit_ndc = p_lit_clip.xy / max(abs(p_lit_clip.w), 1e-4);
    let lit_px = vec2<f32>(
        (lit_ndc.x * 0.5 + 0.5) * vp_size.x,
        (0.5 - lit_ndc.y * 0.5) * vp_size.y,
    );
    let raw_dir = lit_px - clip_pos.xy;
    let dir_len = length(raw_dir);
    let light_screen_dir = select(
        vec2<f32>(0.0, -1.0),
        raw_dir / max(dir_len, 1e-4),
        dir_len > 1e-3,
    );
    let cam_dist = length(rel_pos);
    let offset_px = clamp(12.0 / max(cam_dist, 0.8), 2.0, 14.0);
    let weighted_offset = light_screen_dir * vec2<f32>(0.85, 1.05) * offset_px;
    let perp = vec2<f32>(-light_screen_dir.y, light_screen_dir.x) * (offset_px * 0.14);

    let h0 = sample_hair_shadow_tap(clip_pos.xy + weighted_offset * 0.72, vp_size, clip_pos.z, cam_dist);
    let h1 = sample_hair_shadow_tap(clip_pos.xy + weighted_offset + perp, vp_size, clip_pos.z, cam_dist);
    let h2 = sample_hair_shadow_tap(clip_pos.xy + weighted_offset - perp, vp_size, clip_pos.z, cam_dist);
    let hit = clamp(h0 * 0.40 + h1 * 0.30 + h2 * 0.30, 0.0, 1.0);
    return hit * front_mod * smoothstep(0.5, 0.85, face_factor);
}

fn shade_mtoon_full(
    base_rgb: vec3<f32>,
    shade_rgb: vec3<f32>,
    rim_tex_rgb: vec3<f32>,
    emission_tex_rgb: vec3<f32>,
    nmap_sample: vec3<f32>,
    normal_in: vec3<f32>,
    tangent_in: vec4<f32>,
    rel_pos: vec3<f32>,
    clip_pos: vec4<f32>,
    face_factor: f32,
    is_front: bool,
    enable_hair_shadow: bool,
) -> vec3<f32> {
    let n = apply_bump_normal(normal_in, tangent_in, nmap_sample, face_factor, is_front);
    let v = normalize(-rel_pos + vec3<f32>(0.0, 0.0, 1e-5));

    let day_t = clamp(frame.sun_dir_light.w, 0.0, 1.0);
    let sky_l = clamp(frame.sky_light_tint.w, 0.0, 1.0);
    let blk_l = clamp(frame.block_light_info.w, 0.0, 1.0);
    let nv = clamp(frame.fog_params.w, 0.0, 1.0);

    // True world sun/moon key direction with minimal camera-assisted stabilization
    let sun_l = normalize(frame.sun_dir_light.xyz + vec3<f32>(0.0, 1e-4, 0.0));
    let cam_key = normalize(v + vec3<f32>(0.15, 0.45, 0.0));
    let l = normalize(mix(sun_l, cam_key, mix(0.16, 0.05, day_t)));
    let ndotl = dot(n, l);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    // Unified world-space head horizontal projection for clean anime face directional shading
    let head_fwd = normalize(frame.head_forward_pad.xyz + vec3<f32>(0.0, 0.0, 1e-5));
    let head_right = normalize(frame.head_right_pad.xyz + vec3<f32>(1e-5, 0.0, 0.0));
    let l_fwd = dot(l, head_fwd);
    let l_right = dot(l, head_right);

    // Per-material semantic surface classification
    let surf_kind = mat.extra_params.x;
    let is_eye = abs(surf_kind - 3.0) < 0.5;
    let is_hair = abs(surf_kind - 2.0) < 0.5;
    let is_metal = abs(surf_kind - 4.0) < 0.5;
    let is_skin = !is_eye && !is_hair && !is_metal && ((abs(surf_kind - 1.0) < 0.5) || (face_factor > 0.3));

    // Per-material canonical MToon linearstep cel ramp
    let half_w = max(1.0 - mat.params0.w, 0.04);
    let eff_half_w = max(half_w, 0.14 * face_factor);
    var cel = clamp((ndotl + mat.params0.z + eff_half_w) / (2.0 * eff_half_w), 0.0, 1.0);
    if (face_factor > 0.5 && !is_eye) {
        // Clean head-directional anime face shadow: luminous under front light, crisp cheek terminator under side light, uniform warm shade under backlight
        let n_fwd = dot(n, head_fwd);
        let n_right = dot(n, head_right);
        let head_horiz_dot = n_fwd * l_fwd + n_right * l_right;
        let dir_signal = head_horiz_dot * 0.76 + l_fwd * 0.34;
        let head_cel = smoothstep(-0.22, 0.30, dir_signal);
        let face_blend = smoothstep(0.5, 0.85, face_factor);
        let clean_face_cel = mix(cel, head_cel, 0.72);
        let front_lift = smoothstep(0.20, 0.70, l_fwd) * 0.14;
        cel = mix(cel, clamp(clean_face_cel + front_lift, 0.0, 1.0), face_blend);
    }
    if (is_eye) {
        // Keep sclera & iris clear and luminous under mild backlight
        cel = max(cel, 0.45);
    }

    // Respect original material shade_color hue (floor 0.28 prevents crushed black without whitewashing)
    let lit_albedo = base_rgb * mat.base_color.rgb;
    let raw_shade = max(mat.shade_color.rgb, vec3<f32>(0.28));
    let shade_albedo = shade_rgb * raw_shade;

    // Normalized sky & ambient chromaticity (preserves real biome/dimension/time tint without double-darkening)
    let raw_sky_col = frame.sky_light_tint.rgb;
    let raw_sky_max = max(max(raw_sky_col.r, raw_sky_col.g), raw_sky_col.b);
    let sky_hue = select(vec3<f32>(1.0), raw_sky_col / max(raw_sky_max, 1e-4), raw_sky_max > 1e-3);

    let amb_raw = frame.ambient_rgb.rgb;
    let amb_max = max(max(amb_raw.r, amb_raw.g), amb_raw.b);
    let amb_hue = select(vec3<f32>(0.88, 0.92, 1.0), amb_raw / max(amb_max, 1e-4), amb_max > 1e-3);

    // Sky color temperature: crisp moonlight at night -> warm-neutral sun by day -> golden-orange at sunrise/sunset
    let day_sky_col = mix(vec3<f32>(1.0, 0.99, 0.96), sky_hue, 0.35);
    var sky_dir_col = mix(vec3<f32>(0.78, 0.86, 1.0), day_sky_col, smoothstep(0.15, 0.75, day_t));
    let sunrise_str = clamp(frame.sunrise_nv.w, 0.0, 1.0) * smoothstep(0.05, 0.35, sky_l);
    let sunrise_tint = mix(vec3<f32>(1.0, 0.62, 0.34), max(frame.sunrise_nv.rgb, vec3<f32>(0.0)), 0.60);
    sky_dir_col = mix(sky_dir_col, sunrise_tint, sunrise_str * 0.55);

    // Layered world brightness: night/cave floor 0.52 (0.88 w/ night vision), daytime cap ~0.98
    let sky_contrib = max(sky_l, 0.08);
    let min_floor = mix(0.52, 0.88, nv);
    let sky_scale = mix(min_floor, 0.98, clamp((sky_contrib - 0.08) / 0.92, 0.0, 1.0));

    // Hemisphere ambient (sky hemisphere + warm ground bounce + gentle character fill)
    let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let sky_hemi = mix(sky_dir_col, amb_hue, 0.45);
    let ground_bounce = mix(vec3<f32>(0.68, 0.62, 0.64), vec3<f32>(0.84, 0.74, 0.66), day_t);
    let hemi = mix(ground_bounce, sky_hemi, hemi_t);

    let char_fill = 0.16 * (0.55 + 0.45 * ndotv);
    let lit_light = sky_dir_col * 0.96 + vec3<f32>(char_fill * 0.30);
    var shadow_light = hemi * 0.96 + vec3<f32>(char_fill);
    // Gentle backlit face lift so face stays luminous without turning grey
    shadow_light = mix(shadow_light, max(shadow_light, vec3<f32>(0.84, 0.80, 0.82)), 0.32 * face_factor);
    if (is_eye) {
        shadow_light = max(shadow_light, vec3<f32>(0.88, 0.89, 0.92));
    }

    let sky_diffuse = mix(
        shade_albedo * min(shadow_light, vec3<f32>(0.98)),
        lit_albedo * min(lit_light, vec3<f32>(1.02)),
        cel,
    ) * sky_scale;

    // Omnidirectional warm torch / block light
    let block_contrib = blk_l * blk_l;
    let block_rgb = frame.block_light_info.rgb;
    let torch_albedo = mix(shade_albedo, lit_albedo, 0.65 + 0.25 * ndotv);
    let torch_diffuse = torch_albedo * block_rgb * block_contrib * mix(0.64, 0.18, sky_l);

    var diffuse = min(
        sky_diffuse + torch_diffuse,
        max(lit_albedo, vec3<f32>(0.01)) * 1.08 + vec3<f32>(0.05),
    );
    let env_lum = clamp(sky_scale + block_contrib * 0.45, 0.25, 1.0);

    // Screen-space Hair Cast Shadow on Face (clean warm translucent bangs shadow)
    if (enable_hair_shadow && face_factor > 0.5 && !is_eye) {
        let hair_shadow = compute_hair_cast_shadow(clip_pos, rel_pos, l, l_fwd, face_factor);
        if (hair_shadow > 0.001) {
            let hair_shadow_col = shade_albedo
                * min(shadow_light, vec3<f32>(0.96))
                * sky_scale
                * vec3<f32>(1.05, 0.94, 0.89)
                + torch_diffuse * 0.72;
            diffuse = mix(diffuse, hair_shadow_col, hair_shadow * 0.55);
        }
    }

    // Shadow border SSS / chromatic terminator tint (scaled by env brightness so dark areas never glow)
    let sss_band = exp(-pow((cel - 0.48) * 5.0, 2.0)) * (1.0 - abs(cel * 2.0 - 1.0) * 0.25);
    let env_light_str = clamp(sky_scale + block_contrib * 0.45, 0.0, 1.02);
    if (is_skin) {
        let sss_col = lit_albedo * vec3<f32>(1.05, 0.52, 0.38) * sky_dir_col * env_light_str;
        diffuse = mix(diffuse, sss_col, sss_band * 0.28);
    } else if (is_hair) {
        let luma = dot(lit_albedo, vec3<f32>(0.299, 0.587, 0.114));
        let sat_hair = max(mix(vec3<f32>(luma), lit_albedo, 1.45), vec3<f32>(0.0))
            * vec3<f32>(1.06, 0.94, 0.88)
            * sky_dir_col
            * env_light_str;
        diffuse = mix(diffuse, sat_hair, sss_band * 0.14);
    } else if (!is_eye && !is_metal) {
        let luma = dot(lit_albedo, vec3<f32>(0.299, 0.587, 0.114));
        let sat_cloth = max(mix(vec3<f32>(luma), lit_albedo, 1.40), vec3<f32>(0.0))
            * sky_dir_col
            * env_light_str;
        diffuse = mix(diffuse, sat_cloth, sss_band * 0.10);
    }

    // Per-material stylized specular: Hair Kajiya-Kay Angel Ring, Eye catchlight, Metal hard-edge highlight
    let h = normalize(l + v + vec3<f32>(0.0, 1e-5, 0.0));
    let ndoth = clamp(dot(n, h), 0.0, 1.0);
    var spec_total = vec3<f32>(0.0);
    if (is_hair) {
        let up_ref = vec3<f32>(0.0, 1.0, 0.0);
        let up_proj = up_ref - n * dot(up_ref, n);
        let up_len = length(up_proj);
        let hair_dir = select(
            normalize(vec3<f32>(0.0, 0.0, 1.0) - n * n.z + vec3<f32>(1e-5, 0.0, 0.0)),
            up_proj / max(up_len, 1e-5),
            up_len > 1e-3,
        );
        let t_shift = normalize(hair_dir + n * 0.22);
        let dot_th = dot(t_shift, h);
        let sin_th = sqrt(max(1.0 - dot_th * dot_th, 0.0));
        let crown_fade = 1.0 - smoothstep(0.88, 0.98, abs(n.y));
        let lit_mask = smoothstep(-0.15, 0.45, ndotl);
        let ring_primary = smoothstep(0.935, 0.965, pow(sin_th, 28.0)) * lit_mask;
        let ring_secondary = pow(sin_th, 9.0) * 0.18 * (0.35 + 0.65 * lit_mask);
        let primary_col = mix(lit_albedo * 1.35 + vec3<f32>(0.22), vec3<f32>(1.0, 0.98, 0.95), 0.45) * sky_dir_col;
        let secondary_col = (lit_albedo * 1.2 + vec3<f32>(0.08)) * sky_dir_col;
        let hair_spec_scale = env_lum * mix(0.42, 0.92, day_t) * crown_fade;
        spec_total = (primary_col * ring_primary * 0.42 + secondary_col * ring_secondary) * hair_spec_scale;
    } else if (is_eye) {
        let eye_spec = smoothstep(0.985, 0.995, ndoth) * 0.35;
        spec_total = vec3<f32>(1.0, 0.99, 0.98) * eye_spec * env_lum;
    } else if (is_metal) {
        let metal_spec = smoothstep(0.88, 0.93, ndoth) * 0.45;
        let metal_col = mix(vec3<f32>(1.0, 0.98, 0.94), lit_albedo * 1.35 + vec3<f32>(0.15), 0.45) * sky_dir_col;
        spec_total = metal_col * metal_spec * env_lum;
    }

    // MatCap (_SphereAdd)
    let cam_up_raw = vec3<f32>(frame.view_proj[0][1], frame.view_proj[1][1], frame.view_proj[2][1]);
    let cam_up_len = length(cam_up_raw);
    let cam_up = select(vec3<f32>(0.0, 1.0, 0.0), cam_up_raw / max(cam_up_len, 1e-5), cam_up_len > 1e-5);
    let up_proj = cam_up - v * dot(v, cam_up);
    let up_proj_len = length(up_proj);
    let view_up = select(vec3<f32>(0.0, 1.0, 0.0), up_proj / max(up_proj_len, 1e-5), up_proj_len > 1e-4);
    let view_right = normalize(cross(view_up, v) + vec3<f32>(1e-5, 0.0, 0.0));
    let matcap_uv = vec2<f32>(
        dot(view_right, n) * 0.495 + 0.5,
        0.5 - dot(view_up, n) * 0.495,
    );
    let matcap_sample = textureSample(matcap_tex, matcap_smp, matcap_uv).rgb;
    let matcap = matcap_sample * mat.matcap_color.rgb * mix(0.22, 0.95, env_lum);

    // Material MToon parametric rim light
    let mtoon_fresnel = pow(
        clamp(1.0 - ndotv + mat.matcap_color.w, 0.0, 1.0),
        clamp(mat.rim_color.w, 0.5, 100.0),
    );
    let rim_env_light = lit_light * sky_scale + block_rgb * block_contrib * 0.50;
    let mtoon_rim = mtoon_fresnel
        * mat.rim_color.rgb
        * rim_tex_rgb
        * mix(vec3<f32>(1.0), rim_env_light, mat.params1.x);

    // Stylized anime rim light: Screen-Space Depth-Based equal-width silhouette rim + minimal Fresnel fill
    let vp_size = frame.viewport_shadow.xy;
    var ss_rim = vec3<f32>(0.0);
    if (vp_size.x >= 1.0 && vp_size.y >= 1.0) {
        let n_view_raw = vec2<f32>(dot(view_right, n), -dot(view_up, n));
        let n_view_len = length(n_view_raw);
        let n_view_xy = select(
            vec2<f32>(0.0, -1.0),
            n_view_raw / max(n_view_len, 1e-4),
            n_view_len > 1e-3,
        );
        let rim_px = clamp(4.2 / max(length(rel_pos) * 0.45, 0.7), 1.4, 3.8);
        let viewport_max = max(vp_size - vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 0.0));
        let sample_coord = clamp(floor(clip_pos.xy + n_view_xy * rim_px), vec2<f32>(0.0), viewport_max);
        let neighbor_z = textureLoad(avatar_depth, vec2<i32>(sample_coord), 0);
        let depth_edge_threshold = max(clip_pos.z * 0.065, 0.00008);
        var edge_hit = 0.0;
        if (neighbor_z <= 1e-6) {
            edge_hit = 1.0;
        } else {
            let z_diff = clip_pos.z - neighbor_z;
            if (z_diff > depth_edge_threshold) {
                edge_hit = smoothstep(depth_edge_threshold, depth_edge_threshold * 2.2, z_diff);
            }
        }
        let rim_light_dir = smoothstep(-0.35, 0.55, ndotl * 0.75 + n.y * 0.25);
        let rim_mask = smoothstep(0.0, 1.0, edge_hit) * rim_light_dir * smoothstep(0.10, 0.32, n_view_len);
        let ss_rim_col = mix(sky_dir_col, vec3<f32>(1.0, 0.97, 0.92), 0.55);
        ss_rim = ss_rim_col
            * rim_mask
            * 0.36
            * env_lum
            * mix(0.28, 1.0, day_t)
            * mix(1.0, 0.45, face_factor);
    }

    // Minimal Fresnel fill (reduced from 0.20 to 0.05 to eliminate glossy plastic sheen on flat torso/legs)
    let anime_fresnel = pow(clamp(1.0 - ndotv, 0.0, 1.0), 3.6);
    let rim_dir = smoothstep(-0.25, 0.75, ndotl) * 0.65 + smoothstep(-0.10, 0.85, n.y) * 0.35;
    let anime_rim_col = mix(sky_dir_col, vec3<f32>(1.0, 0.96, 0.91), 0.35);
    let anime_rim = anime_fresnel
        * rim_dir
        * anime_rim_col
        * 0.05
        * env_lum
        * mix(0.35, 1.0, day_t)
        * mix(1.0, 0.50, face_factor);

    // Emission (_EmissionMap) — unattenuated by world light
    let emission = emission_tex_rgb * mat.emission_color.rgb;

    var lit_total = diffuse + spec_total + matcap + mtoon_rim + ss_rim + anime_rim + emission;
    lit_total = apply_world_fog(lit_total, rel_pos);
    let hurt = clamp(frame.ambient_rgb.w, 0.0, 0.85);
    return mix(lit_total, vec3<f32>(0.92, 0.08, 0.08), hurt);
}

@fragment
fn fs_opaque(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let shade = textureSample(shade_tex, tex_smp, in.uv);
    let nmap = textureSample(bump_tex, tex_smp, in.uv).xyz;
    let rim_t = textureSample(rim_tex, tex_smp, in.uv).rgb;
    let emiss_t = textureSample(emission_tex, tex_smp, in.uv).rgb;
    let lit = shade_mtoon_full(
        base.rgb,
        shade.rgb,
        rim_t,
        emiss_t,
        nmap,
        in.normal,
        in.tangent,
        in.rel_pos,
        in.clip_pos,
        in.face_factor,
        is_front,
        true,
    );
    if (is_world_occluded(in.clip_pos)) {
        discard;
    }
    return vec4<f32>(lit, 1.0);
}

@fragment
fn fs_mask(in: VsOut, @builtin(front_facing) is_front: bool) -> MaskFsOut {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let shade = textureSample(shade_tex, tex_smp, in.uv);
    let nmap = textureSample(bump_tex, tex_smp, in.uv).xyz;
    let rim_t = textureSample(rim_tex, tex_smp, in.uv).rgb;
    let emiss_t = textureSample(emission_tex, tex_smp, in.uv).rgb;
    let lit = shade_mtoon_full(
        base.rgb,
        shade.rgb,
        rim_t,
        emiss_t,
        nmap,
        in.normal,
        in.tangent,
        in.rel_pos,
        in.clip_pos,
        in.face_factor,
        is_front,
        true,
    );
    let col_a = base.a * mat.base_color.a;
    let fw = max(fwidth(col_a), 0.06);
    if (is_world_occluded(in.clip_pos) || col_a <= 1e-4) {
        discard;
    }
    let aa_alpha = clamp((col_a - mat.params0.x) / fw + 0.5, 0.0, 1.0);
    let count = u32(clamp(floor(aa_alpha * 4.0 + 0.5), 0.0, 4.0));
    if (count == 0u) {
        discard;
    }
    let rot = ((u32(in.clip_pos.x) & 1u) + ((u32(in.clip_pos.y) & 1u) << 1u)) & 3u;
    let base_mask = (1u << count) - 1u;
    let mask = ((base_mask << rot) | (base_mask >> (4u - rot))) & 0xFu;

    var out: MaskFsOut;
    out.color = vec4<f32>(lit, 1.0);
    out.mask = mask;
    return out;
}

@fragment
fn fs_blend(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let shade = textureSample(shade_tex, tex_smp, in.uv);
    let nmap = textureSample(bump_tex, tex_smp, in.uv).xyz;
    let rim_t = textureSample(rim_tex, tex_smp, in.uv).rgb;
    let emiss_t = textureSample(emission_tex, tex_smp, in.uv).rgb;
    let lit = shade_mtoon_full(
        base.rgb,
        shade.rgb,
        rim_t,
        emiss_t,
        nmap,
        in.normal,
        in.tangent,
        in.rel_pos,
        in.clip_pos,
        in.face_factor,
        is_front,
        false,
    );
    let col_a = base.a * mat.base_color.a;
    if (is_world_occluded(in.clip_pos) || col_a < (1.0 / 255.0)) {
        discard;
    }
    return vec4<f32>(lit * col_a, col_a);
}

@fragment
fn fs_outline(in: OutlineVsOut) -> @location(0) vec4<f32> {
    let base = textureSample(base_tex, tex_smp, in.uv);
    let col_a = base.a * mat.base_color.a;
    if (in.width_mask < 0.02 || is_world_occluded(in.clip_pos)) {
        discard;
    }
    if (mat.params0.y > 0.5 && col_a < mat.params0.x) {
        discard;
    }
    let day_t = clamp(frame.sun_dir_light.w, 0.0, 1.0);
    let sky_l = clamp(frame.sky_light_tint.w, 0.0, 1.0);
    let blk_l = clamp(frame.block_light_info.w, 0.0, 1.0);
    let nv = clamp(frame.fog_params.w, 0.0, 1.0);
    let sky_contrib = max(sky_l, 0.08);
    let min_floor = mix(0.52, 0.88, nv);
    let sky_scale = mix(min_floor, 0.98, clamp((sky_contrib - 0.08) / 0.92, 0.0, 1.0));
    var sky_col = mix(vec3<f32>(0.78, 0.86, 1.0), vec3<f32>(1.0, 0.99, 0.96), smoothstep(0.15, 0.75, day_t));
    let sunrise_str = clamp(frame.sunrise_nv.w, 0.0, 1.0) * smoothstep(0.05, 0.35, sky_l);
    let sunrise_tint = mix(vec3<f32>(1.0, 0.62, 0.34), max(frame.sunrise_nv.rgb, vec3<f32>(0.0)), 0.60);
    sky_col = mix(sky_col, sunrise_tint, sunrise_str * 0.55);
    let env_col = min(
        sky_col * sky_scale + frame.block_light_info.rgb * (blk_l * blk_l) * mix(0.64, 0.18, sky_l),
        vec3<f32>(1.02),
    );
    let albedo = base.rgb * mat.base_color.rgb;
    var out_col = mat.outline_color.rgb;
    if (mat.params1.z > 0.5) {
        // MixedLighting mode
        out_col = out_col * mix(vec3<f32>(1.0), albedo, mat.params1.w);
    } else {
        // Soften harsh pure-black fixed outline colors toward darkened surface albedo
        out_col = mix(out_col, max(out_col, albedo * 0.26), 0.55);
    }
    if (in.face_factor > 0.4) {
        // Soften face outline toward warm dark brown / shaded skin ink for delicate close-up linework
        let warm_skin_ink = max(albedo * vec3<f32>(0.58, 0.40, 0.34), vec3<f32>(0.18, 0.10, 0.08));
        out_col = mix(out_col, warm_skin_ink, 0.58 * smoothstep(0.4, 0.75, in.face_factor));
    }
    out_col = out_col * env_col;
    out_col = apply_world_fog(out_col, in.rel_pos);
    let hurt = clamp(frame.ambient_rgb.w, 0.0, 0.85);
    out_col = mix(out_col, vec3<f32>(0.72, 0.06, 0.06), hurt);
    return vec4<f32>(out_col, 1.0);
}

@fragment
fn fs_contact_shadow(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let valid_depth = frame.depth_params.z >= 0.0 && frame.viewport_shadow.z > 0.001;
    let max_coord = max(frame.depth_params.zw, vec2<f32>(0.0));
    let coord = clamp(floor(in.clip_pos.xy * frame.depth_params.xy), vec2<f32>(0.0), max_coord);
    let world_z = textureLoad(world_depth, vec2<i32>(coord), 0);
    let ndc_x = (in.clip_pos.x / max(frame.viewport_shadow.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.clip_pos.y / max(frame.viewport_shadow.y, 1.0)) * 2.0;
    let p_rel4 = frame.inv_view_proj * vec4<f32>(ndc_x, ndc_y, max(world_z, 1e-5), 1.0);
    let safe_w = select(p_rel4.w, 1.0, abs(p_rel4.w) < 1e-6);
    let surf_rel = p_rel4.xyz / safe_w;

    // Screen-space surface normal MUST be evaluated before any non-uniform discard.
    let dpdx_s = dpdx(surf_rel);
    let dpdy_s = dpdy(surf_rel);
    let cross_n = cross(dpdx_s, dpdy_s);
    let n_len = length(cross_n);
    let surf_n = select(vec3<f32>(0.0, 1.0, 0.0), cross_n / max(n_len, 1e-6), n_len > 1e-6);

    if (!valid_depth || world_z <= 1e-6 || abs(p_rel4.w) < 1e-6) {
        discard;
    }

    let r = max(frame.viewport_shadow.w, 0.12);

    // Reject foreground occluders (walls/blocks closer to the camera than the avatar).
    if (length(surf_rel) < length(frame.model_offset_scale.xyz) - r * 1.15) {
        discard;
    }

    // Only project contact shadow onto mostly horizontal floor/step top surfaces, never vertical walls.
    let abs_ny = abs(surf_n.y);
    if (abs_ny <= 0.55) {
        discard;
    }
    let flat_mask = smoothstep(0.55, 0.78, abs_ny);

    // 1. Soft body-center ambient anchor shadow
    let d_c = surf_rel - frame.model_offset_scale.xyz;
    let dist_c_sq = (d_c.x * d_c.x + d_c.z * d_c.z) / (r * r);
    let dist_c = sqrt(dist_c_sq);
    let vert_c = smoothstep(-0.48, -0.03, d_c.y) * (1.0 - smoothstep(0.05, 0.15, d_c.y));
    let s_center = select(
        0.0,
        exp(-dist_c_sq * 2.8) * (1.0 - smoothstep(0.50, 1.0, dist_c)) * vert_c * 0.55,
        dist_c_sq < 1.0,
    );

    // 2. Left & right foot tracking contact ellipses
    let r_f = r * 0.52;
    let inv_rf_sq = 1.0 / (r_f * r_f);

    let d_l = surf_rel - frame.foot_l_rel.xyz;
    let dist_l_sq = (d_l.x * d_l.x + d_l.z * d_l.z) * inv_rf_sq;
    let vert_l = smoothstep(-0.55, -0.04, d_l.y) * (1.0 - smoothstep(0.04, 0.14, d_l.y));
    let s_left = select(
        0.0,
        exp(-dist_l_sq * 2.6) * (1.0 - smoothstep(0.45, 1.0, sqrt(dist_l_sq))) * vert_l,
        dist_l_sq < 1.0,
    );

    let d_r = surf_rel - frame.foot_r_rel.xyz;
    let dist_r_sq = (d_r.x * d_r.x + d_r.z * d_r.z) * inv_rf_sq;
    let vert_r = smoothstep(-0.55, -0.04, d_r.y) * (1.0 - smoothstep(0.04, 0.14, d_r.y));
    let s_right = select(
        0.0,
        exp(-dist_r_sq * 2.6) * (1.0 - smoothstep(0.45, 1.0, sqrt(dist_r_sq))) * vert_r,
        dist_r_sq < 1.0,
    );

    let foot_union = 1.0 - (1.0 - s_left * 0.72) * (1.0 - s_right * 0.72);
    let combined = 1.0 - (1.0 - s_center) * (1.0 - foot_union);
    let shadow_lit = max(frame.sky_light_tint.w, frame.block_light_info.w);
    let light_fade = mix(0.45, 1.0, clamp(shadow_lit, 0.0, 1.0));
    let alpha = clamp(combined * flat_mask * frame.viewport_shadow.z * 0.48 * light_fade, 0.0, 0.56);
    if (alpha <= 0.002) {
        discard;
    }
    let tint = vec3<f32>(0.03, 0.025, 0.06);
    return vec4<f32>(tint * alpha, alpha);
}
"#;

    const BLOOM_WGSL: &str = r#"
struct PostUniform {
    texel_size: vec2<f32>,
    apply_tonemap: f32,
    bloom_strength: f32,
};

@group(0) @binding(0) var<uniform> post_u: PostUniform;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_smp: sampler;

struct PostVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> PostVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = pos[vid];
    var out: PostVsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn extract_bright(c: vec4<f32>) -> vec3<f32> {
    let rgb = max(c.rgb, vec3<f32>(0.0));
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let excess = max(luma - 0.92, 0.0);
    let scale = excess / max(luma, 1e-4);
    return min(rgb * scale, vec3<f32>(3.0));
}

@fragment
fn fs_bloom_extract_h(in: PostVsOut) -> @location(0) vec4<f32> {
    let dx = vec2<f32>(post_u.texel_size.x, 0.0);
    var sum = extract_bright(textureSample(src_tex, linear_smp, in.uv)) * 0.2941176;
    sum = sum + extract_bright(textureSample(src_tex, linear_smp, in.uv + dx * 1.25)) * 0.2352941;
    sum = sum + extract_bright(textureSample(src_tex, linear_smp, in.uv - dx * 1.25)) * 0.2352941;
    sum = sum + extract_bright(textureSample(src_tex, linear_smp, in.uv + dx * 2.5)) * 0.1176471;
    sum = sum + extract_bright(textureSample(src_tex, linear_smp, in.uv - dx * 2.5)) * 0.1176471;
    return vec4<f32>(sum, 1.0);
}

@fragment
fn fs_bloom_v(in: PostVsOut) -> @location(0) vec4<f32> {
    let dy = vec2<f32>(0.0, post_u.texel_size.y);
    var sum = textureSample(src_tex, linear_smp, in.uv).rgb * 0.2941176;
    sum = sum + textureSample(src_tex, linear_smp, in.uv + dy * 1.25).rgb * 0.2352941;
    sum = sum + textureSample(src_tex, linear_smp, in.uv - dy * 1.25).rgb * 0.2352941;
    sum = sum + textureSample(src_tex, linear_smp, in.uv + dy * 2.5).rgb * 0.1176471;
    sum = sum + textureSample(src_tex, linear_smp, in.uv - dy * 2.5).rgb * 0.1176471;
    return vec4<f32>(sum, 1.0);
}
"#;

    const COMPOSITE_WGSL: &str = r#"
struct PostUniform {
    texel_size: vec2<f32>,
    apply_tonemap: f32,
    bloom_strength: f32,
};

@group(0) @binding(0) var resolved_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_smp: sampler;
@group(0) @binding(3) var<uniform> post_u: PostUniform;

struct PostVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vid: u32) -> PostVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = pos[vid];
    var out: PostVsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    return clamp(
        (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

@fragment
fn fs_composite(in: PostVsOut) -> @location(0) vec4<f32> {
    let base = textureLoad(resolved_tex, vec2<i32>(in.clip_pos.xy), 0);
    let bloom = max(textureSample(bloom_tex, bloom_smp, in.uv).rgb, vec3<f32>(0.0)) * post_u.bloom_strength;
    let a = clamp(base.a, 0.0, 1.0);
    var out_rgb = vec3<f32>(0.0);
    if (a > 1e-4) {
        var unpremul = max(base.rgb / a, vec3<f32>(0.0)) + bloom;
        if (post_u.apply_tonemap > 0.5) {
            unpremul = aces_filmic(unpremul);
        }
        out_rgb = unpremul * a;
    }
    let halo = bloom * (1.0 - a);
    let halo_out = select(halo, aces_filmic(halo), post_u.apply_tonemap > 0.5);
    return vec4<f32>(out_rgb + halo_out, a);
}
"#;

    fn create_offscreen_targets(
        device: &wgpu::Device,
        bloom_bgl: &wgpu::BindGroupLayout,
        composite_bgl: &wgpu::BindGroupLayout,
        bloom_sampler: &wgpu::Sampler,
        post_uniform_buf: &wgpu::Buffer,
        size: [u32; 2],
    ) -> OffscreenTargets {
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        };
        let bloom_size = [(size[0] / 4).max(1), (size[1] / 4).max(1)];
        let bloom_extent = wgpu::Extent3d {
            width: bloom_size[0],
            height: bloom_size[1],
            depth_or_array_layers: 1,
        };
        let msaa_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_msaa_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let msaa_color_view = msaa_color.create_view(&wgpu::TextureViewDescriptor::default());

        let resolve_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_resolve_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let resolve_color_view = resolve_color.create_view(&wgpu::TextureViewDescriptor::default());

        let msaa_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_msaa_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 4,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let msaa_depth_view = msaa_depth.create_view(&wgpu::TextureViewDescriptor::default());

        let hair_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_hair_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hair_depth_view = hair_depth.create_view(&wgpu::TextureViewDescriptor::default());

        let avatar_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_avatar_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let avatar_depth_view = avatar_depth.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_a = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_bloom_a"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bloom_a_view = bloom_a.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_b = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm_bloom_b"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let bloom_b_view = bloom_b.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vrm_bloom_h_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&resolve_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(bloom_sampler),
                },
            ],
        });

        let bloom_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vrm_bloom_v_bg"),
            layout: bloom_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(bloom_sampler),
                },
            ],
        });

        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vrm_composite_bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolve_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(bloom_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: post_uniform_buf.as_entire_binding(),
                },
            ],
        });

        OffscreenTargets {
            size,
            bloom_size,
            _msaa_color: msaa_color,
            msaa_color_view,
            _resolve_color: resolve_color,
            _resolve_color_view: resolve_color_view,
            _msaa_depth: msaa_depth,
            msaa_depth_view,
            _hair_depth: hair_depth,
            hair_depth_view,
            _avatar_depth: avatar_depth,
            avatar_depth_view,
            _bloom_a: bloom_a,
            bloom_a_view,
            _bloom_b: bloom_b,
            bloom_b_view,
            bloom_h_bg,
            bloom_v_bg,
            composite_bg,
        }
    }

    fn init_renderer(device: &wgpu::Device, queue: &wgpu::Queue) -> GpuAvatarRenderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vrm_avatar_shader"),
            source: wgpu::ShaderSource::Wgsl(::std::borrow::Cow::Borrowed(WGSL)),
        });

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vrm_bloom_shader"),
            source: wgpu::ShaderSource::Wgsl(::std::borrow::Cow::Borrowed(BLOOM_WGSL)),
        });

        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vrm_composite_shader"),
            source: wgpu::ShaderSource::Wgsl(::std::borrow::Cow::Borrowed(COMPOSITE_WGSL)),
        });

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
            ],
        });

        let prepass_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_prepass_frame_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Depth,
                    },
                    count: None,
                },
            ],
        });

        let tex_entry = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                multisampled: false,
                view_dimension: wgpu::TextureViewDimension::D2,
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
            },
            count: None,
        };

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_mat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex_entry(1, wgpu::ShaderStages::FRAGMENT),        // base_tex
                tex_entry(2, wgpu::ShaderStages::FRAGMENT),        // shade_tex
                tex_entry(3, wgpu::ShaderStages::FRAGMENT),        // bump_tex
                tex_entry(4, wgpu::ShaderStages::FRAGMENT),        // matcap_tex
                tex_entry(5, wgpu::ShaderStages::FRAGMENT),        // emission_tex
                tex_entry(6, wgpu::ShaderStages::FRAGMENT),        // rim_tex
                tex_entry(7, wgpu::ShaderStages::VERTEX_FRAGMENT), // outline_width_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_composite_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vrm_pipeline_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let prepass_opaque_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vrm_prepass_opaque_pipeline_layout"),
                bind_group_layouts: &[Some(&prepass_frame_bgl)],
                immediate_size: 0,
            });

        let prepass_mask_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vrm_prepass_mask_pipeline_layout"),
                bind_group_layouts: &[Some(&prepass_frame_bgl), Some(&mat_bgl)],
                immediate_size: 0,
            });

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vrm_shadow_pipeline_layout"),
                bind_group_layouts: &[Some(&frame_bgl)],
                immediate_size: 0,
            });

        let bloom_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vrm_bloom_pipeline_layout"),
                bind_group_layouts: &[Some(&bloom_bgl)],
                immediate_size: 0,
            });

        let make_bloom_pipe = |label: &str, fs_entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&bloom_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &bloom_shader,
                    entry_point: Some("vs_post"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &bloom_shader,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let bloom_h_pipeline = make_bloom_pipe("vrm_bloom_h_pipeline", "fs_bloom_extract_h");
        let bloom_v_pipeline = make_bloom_pipe("vrm_bloom_v_pipeline", "fs_bloom_v");

        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vrm_composite_pipeline_layout"),
                bind_group_layouts: &[Some(&composite_bgl)],
                immediate_size: 0,
            });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vrm_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let matcap_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vrm_matcap_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 1,
            ..Default::default()
        });

        let fallback_white_srgb =
            create_1x1_texture_view(device, queue, "vrm_fb_white_srgb", [255, 255, 255, 255], true);
        let fallback_black_srgb =
            create_1x1_texture_view(device, queue, "vrm_fb_black_srgb", [0, 0, 0, 255], true);
        let fallback_flat_normal =
            create_1x1_texture_view(device, queue, "vrm_fb_flat_nrm", [128, 128, 255, 255], false);
        let fallback_white_linear =
            create_1x1_texture_view(device, queue, "vrm_fb_white_lin", [255, 255, 255, 255], false);

        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm_frame_uniform"),
            size: ::core::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let post_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm_post_uniform"),
            size: ::core::mem::size_of::<PostUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let joint_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm_joint_palette"),
            size: (horizon_vrm_avatar::vrm::MAX_JOINTS * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        GpuAvatarRenderer {
            shader,
            composite_shader,
            frame_bgl,
            prepass_frame_bgl,
            mat_bgl,
            bloom_bgl,
            composite_bgl,
            pipeline_layout,
            prepass_opaque_pipeline_layout,
            prepass_mask_pipeline_layout,
            shadow_pipeline_layout,
            composite_pipeline_layout,
            sampler,
            matcap_sampler,
            fallback_white_srgb,
            fallback_black_srgb,
            fallback_flat_normal,
            fallback_white_linear,
            frame_uniform_buf,
            post_uniform_buf,
            joint_buf,
            pipelines: ::std::collections::HashMap::new(),
            hair_depth_pipelines: ::std::collections::HashMap::new(),
            avatar_depth_pipelines: ::std::collections::HashMap::new(),
            outline_pipeline: None,
            contact_shadow_pipeline: None,
            bloom_h_pipeline,
            bloom_v_pipeline,
            composite_pipelines: ::std::collections::HashMap::new(),
            offscreen: None,
            meshes: ::std::vec::Vec::new(),
            materials: ::std::vec::Vec::new(),
            opaque_order: ::std::vec::Vec::new(),
            mask_order: ::std::vec::Vec::new(),
            blend_order: ::std::vec::Vec::new(),
            hair_opaque_order: ::std::vec::Vec::new(),
            hair_mask_order: ::std::vec::Vec::new(),
            uploaded_revision: 0,
        }
    }

    fn vertex_attrs() -> [wgpu::VertexAttribute; 7] {
        [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Uint32x4,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 64,
                shader_location: 5,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 80,
                shader_location: 6,
                format: wgpu::VertexFormat::Float32x4,
            },
        ]
    }

    fn ensure_avatar_pipeline(
        renderer: &mut GpuAvatarRenderer,
        device: &wgpu::Device,
        alpha_mode: u32,
        double_sided: bool,
    ) {
        let key = (alpha_mode, double_sided);
        renderer.pipelines.entry(key).or_insert_with(|| {
            let attrs = vertex_attrs();
            let vbl = wgpu::VertexBufferLayout {
                array_stride: 96,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            };
            let (entry_point, blend, depth_write) = match alpha_mode {
                1 => ("fs_mask", wgpu::BlendState::REPLACE, true),
                2 => ("fs_blend", wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING, false),
                _ => ("fs_opaque", wgpu::BlendState::REPLACE, true),
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vrm_avatar_msaa_pipeline"),
                layout: Some(&renderer.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &renderer.shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[Some(vbl)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: if double_sided {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 4,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &renderer.shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
    }

    fn ensure_outline_pipeline(renderer: &mut GpuAvatarRenderer, device: &wgpu::Device) {
        if renderer.outline_pipeline.is_some() {
            return;
        }
        let attrs = vertex_attrs();
        let vbl = wgpu::VertexBufferLayout {
            array_stride: 96,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        };
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vrm_outline_msaa_pipeline"),
            layout: Some(&renderer.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &renderer.shader,
                entry_point: Some("vs_outline"),
                compilation_options: Default::default(),
                buffers: &[Some(vbl)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 4,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &renderer.shader,
                entry_point: Some("fs_outline"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        renderer.outline_pipeline = Some(pipe);
    }

    fn ensure_contact_shadow_pipeline(renderer: &mut GpuAvatarRenderer, device: &wgpu::Device) {
        if renderer.contact_shadow_pipeline.is_some() {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vrm_contact_shadow_pipeline"),
            layout: Some(&renderer.shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &renderer.shader,
                entry_point: Some("vs_contact_shadow"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 4,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &renderer.shader,
                entry_point: Some("fs_contact_shadow"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        renderer.contact_shadow_pipeline = Some(pipe);
    }

    fn ensure_hair_depth_pipeline(
        renderer: &mut GpuAvatarRenderer,
        device: &wgpu::Device,
        use_mask_fs: bool,
        double_sided: bool,
    ) {
        let key = (use_mask_fs, double_sided);
        renderer.hair_depth_pipelines.entry(key).or_insert_with(|| {
            let attrs = vertex_attrs();
            let vbl = wgpu::VertexBufferLayout {
                array_stride: 96,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            };
            let layout = if use_mask_fs {
                &renderer.prepass_mask_pipeline_layout
            } else {
                &renderer.prepass_opaque_pipeline_layout
            };
            let vs_entry = if use_mask_fs {
                "vs_hair_depth_mask"
            } else {
                "vs_hair_depth_opaque"
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vrm_hair_depth_pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &renderer.shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[Some(vbl)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: if double_sided {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: if use_mask_fs {
                    Some(wgpu::FragmentState {
                        module: &renderer.shader,
                        entry_point: Some("fs_hair_depth"),
                        compilation_options: Default::default(),
                        targets: &[],
                    })
                } else {
                    None
                },
                multiview_mask: None,
                cache: None,
            })
        });
    }

    fn ensure_avatar_depth_pipeline(
        renderer: &mut GpuAvatarRenderer,
        device: &wgpu::Device,
        use_mask_fs: bool,
        double_sided: bool,
    ) {
        let key = (use_mask_fs, double_sided);
        renderer.avatar_depth_pipelines.entry(key).or_insert_with(|| {
            let attrs = vertex_attrs();
            let vbl = wgpu::VertexBufferLayout {
                array_stride: 96,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            };
            let layout = if use_mask_fs {
                &renderer.prepass_mask_pipeline_layout
            } else {
                &renderer.prepass_opaque_pipeline_layout
            };
            let vs_entry = if use_mask_fs {
                "vs_hair_depth_mask"
            } else {
                "vs_hair_depth_opaque"
            };
            let fs_entry = if use_mask_fs {
                "fs_avatar_depth_mask"
            } else {
                "fs_avatar_depth_opaque"
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vrm_avatar_depth_pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &renderer.shader,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[Some(vbl)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: if double_sided {
                        None
                    } else {
                        Some(wgpu::Face::Back)
                    },
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &renderer.shader,
                    entry_point: Some(fs_entry),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
    }

    fn ensure_composite_pipeline(
        renderer: &mut GpuAvatarRenderer,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
    ) {
        renderer
            .composite_pipelines
            .entry(color_format)
            .or_insert_with(|| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("vrm_composite_pipeline"),
                    layout: Some(&renderer.composite_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &renderer.composite_shader,
                        entry_point: Some("vs_composite"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &renderer.composite_shader,
                        entry_point: Some("fs_composite"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            });
    }

    static RENDERER: ::std::sync::OnceLock<::std::sync::Mutex<GpuAvatarRenderer>> =
        ::std::sync::OnceLock::new();

    let lock = RENDERER.get_or_init(|| ::std::sync::Mutex::new(init_renderer(world.device, world.queue)));
    let Ok(mut renderer) = lock.lock() else {
        return;
    };

    let Some(prepared) =
        horizon_vrm_avatar::render_bridge::prepare_render_frame(renderer.uploaded_revision)
    else {
        return;
    };

    if let Some(upload) = prepared.upload {
        let srgb_lut = build_srgb_lut();
        let mut tex_cache: ::std::collections::HashMap<(usize, bool), wgpu::TextureView> =
            ::std::collections::HashMap::new();

        // Pre-populate cache only for textures actually referenced and in the exact color space needed.
        let mut needed: ::std::vec::Vec<(usize, bool)> = ::std::vec::Vec::new();
        let mut mark = |opt: ::core::option::Option<usize>, is_srgb: bool| {
            if let Some(idx) = opt {
                if idx < upload.textures.len() {
                    needed.push((idx, is_srgb));
                }
            }
        };
        for m in &upload.materials {
            mark(m.base_texture, true);
            mark(m.shade_texture, true);
            mark(m.normal_texture, false);
            mark(m.matcap_texture, true);
            mark(m.emission_texture, true);
            mark(m.rim_texture, true);
            mark(m.outline_width_texture, false);
        }
        for (idx, is_srgb) in needed {
            if !tex_cache.contains_key(&(idx, is_srgb)) {
                let t = &upload.textures[idx];
                let view = upload_texture_view(
                    world.device,
                    world.queue,
                    t.width,
                    t.height,
                    &t.rgba,
                    is_srgb,
                    &srgb_lut,
                );
                tex_cache.insert((idx, is_srgb), view);
            }
        }

        fn pick_view<'a>(
            tex_cache: &'a ::std::collections::HashMap<(usize, bool), wgpu::TextureView>,
            opt: ::core::option::Option<usize>,
            is_srgb: bool,
            fallback: &'a wgpu::TextureView,
        ) -> &'a wgpu::TextureView {
            opt.and_then(|idx| tex_cache.get(&(idx, is_srgb)))
                .unwrap_or(fallback)
        }

        let mut materials = ::std::vec::Vec::with_capacity(upload.materials.len());
        for m in &upload.materials {
            let u = MaterialUniform {
                base_color: m.base_color_factor,
                shade_color: m.shade_color_factor,
                emission_color: [
                    m.emission_factor[0],
                    m.emission_factor[1],
                    m.emission_factor[2],
                    m.normal_scale,
                ],
                rim_color: [
                    m.rim_color[0],
                    m.rim_color[1],
                    m.rim_color[2],
                    m.rim_fresnel_power,
                ],
                outline_color: [
                    m.outline_color[0],
                    m.outline_color[1],
                    m.outline_color[2],
                    m.outline_width,
                ],
                matcap_color: [
                    m.matcap_factor[0],
                    m.matcap_factor[1],
                    m.matcap_factor[2],
                    m.rim_lift,
                ],
                params0: [
                    m.alpha_cutoff,
                    m.alpha_mode as f32,
                    m.shading_shift,
                    m.shading_toony,
                ],
                params1: [
                    m.rim_lighting_mix,
                    m.outline_width_mode as f32,
                    m.outline_color_mode as f32,
                    m.outline_lighting_mix,
                ],
                extra_params: [m.surface_kind as f32, 0.0, 0.5, 1.0],
            };
            let mbuf = make_buffer(
                world.device,
                "vrm_mat_u",
                as_bytes(&u),
                wgpu::BufferUsages::UNIFORM,
            );
            world.queue.write_buffer(&mbuf, 0, as_bytes(&u));

            let base_v = pick_view(&tex_cache, m.base_texture, true, &renderer.fallback_white_srgb);
            let shade_v = pick_view(&tex_cache, m.shade_texture, true, base_v);
            let bump_v = pick_view(&tex_cache, m.normal_texture, false, &renderer.fallback_flat_normal);
            let matcap_v = pick_view(&tex_cache, m.matcap_texture, true, &renderer.fallback_black_srgb);
            let emiss_v = pick_view(&tex_cache, m.emission_texture, true, &renderer.fallback_white_srgb);
            let rim_v = pick_view(&tex_cache, m.rim_texture, true, &renderer.fallback_white_srgb);
            let outw_v = pick_view(&tex_cache, m.outline_width_texture, false, &renderer.fallback_white_linear);

            let bg = world.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vrm_mat_bg"),
                layout: &renderer.mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: mbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(base_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(shade_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(bump_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(matcap_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(emiss_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(rim_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(outw_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::Sampler(&renderer.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::Sampler(&renderer.matcap_sampler),
                    },
                ],
            });
            materials.push(GpuMaterial {
                bind_group: bg,
                alpha_mode: m.alpha_mode,
                double_sided: m.double_sided,
                render_queue: m.render_queue,
                outline_enabled: m.outline_width_mode != 0
                    && m.outline_width > 1e-6
                    && m.alpha_mode != 2,
                surface_kind: m.surface_kind,
            });
        }

        let mut meshes = ::std::vec::Vec::with_capacity(upload.meshes.len());
        for mesh in &upload.meshes {
            let vb_bytes = slice_as_bytes(&mesh.vertices);
            let ib_bytes = slice_as_bytes(&mesh.indices);
            let vbuf = make_buffer(world.device, "vrm_vb", vb_bytes, wgpu::BufferUsages::VERTEX);
            let ibuf = make_buffer(world.device, "vrm_ib", ib_bytes, wgpu::BufferUsages::INDEX);
            world.queue.write_buffer(&vbuf, 0, vb_bytes);
            world.queue.write_buffer(&ibuf, 0, ib_bytes);
            meshes.push(GpuMesh {
                vertex_buffer: vbuf,
                index_buffer: ibuf,
                index_count: mesh.indices.len() as u32,
                material_index: mesh.material_index,
                bounds_center: mesh.bounds_center,
            });
        }

        let mut opaque_order = ::std::vec::Vec::new();
        let mut mask_order = ::std::vec::Vec::new();
        let mut blend_order = ::std::vec::Vec::new();
        let mut hair_opaque_order = ::std::vec::Vec::new();
        let mut hair_mask_order = ::std::vec::Vec::new();
        if !materials.is_empty() {
            for (idx, mesh) in meshes.iter().enumerate() {
                let mat = &materials[mesh.material_index.min(materials.len() - 1)];
                match mat.alpha_mode {
                    1 => mask_order.push(idx),
                    2 => blend_order.push(idx),
                    _ => opaque_order.push(idx),
                }
                if mat.surface_kind == 2 {
                    if mat.alpha_mode == 0 {
                        hair_opaque_order.push(idx);
                    } else {
                        hair_mask_order.push(idx);
                    }
                }
            }
            let mat_count = materials.len();
            let rq_of = |mesh_idx: usize| {
                materials[meshes[mesh_idx].material_index.min(mat_count - 1)].render_queue
            };
            opaque_order.sort_by_key(|&idx| rq_of(idx));
            mask_order.sort_by_key(|&idx| rq_of(idx));
            blend_order.sort_by_key(|&idx| rq_of(idx));
        }

        renderer.meshes = meshes;
        renderer.materials = materials;
        renderer.opaque_order = opaque_order;
        renderer.mask_order = mask_order;
        renderer.blend_order = blend_order;
        renderer.hair_opaque_order = hair_opaque_order;
        renderer.hair_mask_order = hair_mask_order;
        renderer.uploaded_revision = upload.revision;
    }

    if renderer.meshes.is_empty() || renderer.materials.is_empty() {
        return;
    }

    for morph_up in &prepared.morph_uploads {
        if let Some(mesh) = renderer.meshes.get(morph_up.mesh_index) {
            if !morph_up.vertex_bytes.is_empty() {
                world
                    .queue
                    .write_buffer(&mesh.vertex_buffer, 0, &morph_up.vertex_bytes);
            }
        }
    }

    // Unpack MC light (sky=bits 0..8, block=bits 8..16, 16x fixed-point)
    let sky_l_raw = ((prepared.packed_light & 0xFF) as f32 / 240.0).clamp(0.0, 1.0);
    let blk_l = (((prepared.packed_light >> 8) & 0xFF) as f32 / 240.0).clamp(0.0, 1.0);
    let sky_factor = world.look.sky_light_factor.clamp(0.0, 1.0);
    let sky_l_eff = (sky_l_raw * sky_factor).clamp(0.0, 1.0);

    // True world sun/moon key direction with low-angle elevation protection (y >= 0.22)
    let l_dir = world.look.light_direction;
    let l_len_sq = l_dir.x * l_dir.x + l_dir.y * l_dir.y + l_dir.z * l_dir.z;
    let raw_l = if l_len_sq > 1e-4 {
        l_dir
    } else if world.look.sun_direction.y >= world.look.moon_direction.y {
        world.look.sun_direction
    } else {
        world.look.moon_direction
    };
    let raw_len = (raw_l.x * raw_l.x + raw_l.y * raw_l.y + raw_l.z * raw_l.z).sqrt();
    let (sx, sy, sz) = if raw_len > 1e-4 {
        (raw_l.x / raw_len, raw_l.y / raw_len, raw_l.z / raw_len)
    } else {
        (0.35, 0.80, 0.48)
    };
    let clamped_y = sy.max(0.22);
    let klen = (sx * sx + clamped_y * clamped_y + sz * sz).sqrt().max(1e-4);
    let (kx, ky, kz) = (sx / klen, clamped_y / klen, sz / klen);

    // Linearize world sky/ambient/block/sunrise/fog colors
    let sky_c = world.look.sky_light_color;
    let sky_lin = [
        srgb_to_linear_f32(sky_c[0]),
        srgb_to_linear_f32(sky_c[1]),
        srgb_to_linear_f32(sky_c[2]),
    ];
    let amb_c = world.look.ambient_light_color;
    let amb_lin = [
        srgb_to_linear_f32(amb_c[0]),
        srgb_to_linear_f32(amb_c[1]),
        srgb_to_linear_f32(amb_c[2]),
    ];
    let bl_raw = world.look.block_light_tint;
    let bl_rgb = if bl_raw[0] + bl_raw[1] + bl_raw[2] > 1e-3 {
        let r = srgb_to_linear_f32(bl_raw[0]);
        let g = srgb_to_linear_f32(bl_raw[1]);
        let b = srgb_to_linear_f32(bl_raw[2]);
        let m = r.max(g).max(b).max(1e-4);
        [r / m, g / m, b / m]
    } else {
        [1.0, 0.76, 0.48]
    };
    let sr = world.look.sunrise_color;
    let sunrise_nv = [
        srgb_to_linear_f32(sr[0]),
        srgb_to_linear_f32(sr[1]),
        srgb_to_linear_f32(sr[2]),
        sr[3].clamp(0.0, 1.0),
    ];
    let fog_src = if world.look.underwater {
        world.look.water_fog_color
    } else {
        [
            world.look.fog_color[0],
            world.look.fog_color[1],
            world.look.fog_color[2],
        ]
    };
    let fog_color_water = [
        srgb_to_linear_f32(fog_src[0]),
        srgb_to_linear_f32(fog_src[1]),
        srgb_to_linear_f32(fog_src[2]),
        if world.look.underwater { 1.0 } else { 0.0 },
    ];
    let fog_params = [
        world.look.fog[0],
        world.look.fog[1],
        world.look.fog[3],
        world.look.night_vision.clamp(0.0, 1.0),
    ];

    let rel_x = (prepared.world_pos[0] - world.camera.x) as f32;
    let rel_y = (prepared.world_pos[1] - world.camera.y) as f32;
    let rel_z = (prepared.world_pos[2] - world.camera.z) as f32;

    let depth_params = if world.depth_size[0] > 0 && world.depth_size[1] > 0 {
        [
            world.depth_size[0] as f32 / world.size[0] as f32,
            world.depth_size[1] as f32 / world.size[1] as f32,
            (world.depth_size[0] - 1) as f32,
            (world.depth_size[1] - 1) as f32,
        ]
    } else {
        [-1.0, -1.0, -1.0, -1.0]
    };

    let inv_mat = world.view_proj.inverse().to_cols_array_2d();
    let inv_ok = inv_mat
        .iter()
        .flat_map(|col| col.iter())
        .all(|v| v.is_finite());
    let (inv_view_proj, shadow_strength) = if inv_ok {
        (inv_mat, prepared.contact_shadow_strength.clamp(0.0, 1.0))
    } else {
        (
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            0.0,
        )
    };

    let frame_u = FrameUniform {
        view_proj: world.view_proj.to_cols_array_2d(),
        inv_view_proj,
        model_offset_scale: [rel_x, rel_y, rel_z, prepared.scale],
        sun_dir_light: [kx, ky, kz, sky_factor],
        ambient_rgb: [
            amb_lin[0],
            amb_lin[1],
            amb_lin[2],
            prepared.hurt_flash.clamp(0.0, 0.85),
        ],
        depth_params,
        viewport_shadow: [
            world.size[0] as f32,
            world.size[1] as f32,
            shadow_strength,
            0.46 * prepared.scale,
        ],
        sky_light_tint: [sky_lin[0], sky_lin[1], sky_lin[2], sky_l_eff],
        block_light_info: [bl_rgb[0], bl_rgb[1], bl_rgb[2], blk_l],
        sunrise_nv,
        fog_color_water,
        fog_params,
        head_forward_pad: [
            prepared.head_forward[0],
            prepared.head_forward[1],
            prepared.head_forward[2],
            0.0,
        ],
        head_right_pad: [
            prepared.head_right[0],
            prepared.head_right[1],
            prepared.head_right[2],
            0.0,
        ],
        foot_l_rel: [
            rel_x + prepared.left_foot_world[0],
            rel_y + prepared.left_foot_world[1],
            rel_z + prepared.left_foot_world[2],
            0.0,
        ],
        foot_r_rel: [
            rel_x + prepared.right_foot_world[0],
            rel_y + prepared.right_foot_world[1],
            rel_z + prepared.right_foot_world[2],
            0.0,
        ],
    };

    world
        .queue
        .write_buffer(&renderer.frame_uniform_buf, 0, as_bytes(&frame_u));
    let joint_bytes = slice_as_bytes(&prepared.joint_matrices);
    world.queue.write_buffer(&renderer.joint_buf, 0, joint_bytes);

    // Ensure offscreen 4x MSAA + single-sample depth + 1/4-res Bloom targets match current color target size.
    if renderer.offscreen.as_ref().map(|t| t.size) != Some(world.size) {
        let targets = create_offscreen_targets(
            world.device,
            &renderer.bloom_bgl,
            &renderer.composite_bgl,
            &renderer.matcap_sampler,
            &renderer.post_uniform_buf,
            world.size,
        );
        renderer.offscreen = Some(targets);
    }

    // Per-frame back-to-front camera-distance sort for BLEND meshes sharing the same render_queue.
    if renderer.blend_order.len() > 1 {
        let GpuAvatarRenderer {
            meshes,
            materials,
            blend_order,
            ..
        } = &mut *renderer;
        let mat_count = materials.len();
        let rm = prepared.root_mat;
        let sc = prepared.scale;
        let dist_sq_of = |mesh_idx: usize| -> f32 {
            let c = meshes[mesh_idx].bounds_center;
            let wx = (rm[0] * c[0] + rm[4] * c[1] + rm[8] * c[2] + rm[12]) * sc + rel_x;
            let wy = (rm[1] * c[0] + rm[5] * c[1] + rm[9] * c[2] + rm[13]) * sc + rel_y;
            let wz = (rm[2] * c[0] + rm[6] * c[1] + rm[10] * c[2] + rm[14]) * sc + rel_z;
            wx * wx + wy * wy + wz * wz
        };
        blend_order.sort_by(|&a, &b| {
            let rq_a = materials[meshes[a].material_index.min(mat_count - 1)].render_queue;
            let rq_b = materials[meshes[b].material_index.min(mat_count - 1)].render_queue;
            match rq_a.cmp(&rq_b) {
                ::core::cmp::Ordering::Equal => dist_sq_of(b).total_cmp(&dist_sq_of(a)),
                other => other,
            }
        });
    }

    // Pre-build any missing pipelines before opening the render passes.
    for i in 0..renderer.materials.len() {
        let alpha_mode = renderer.materials[i].alpha_mode;
        let double_sided = renderer.materials[i].double_sided;
        let surface_kind = renderer.materials[i].surface_kind;
        ensure_avatar_pipeline(&mut renderer, world.device, alpha_mode, double_sided);
        if alpha_mode != 2 {
            ensure_avatar_depth_pipeline(&mut renderer, world.device, alpha_mode == 1, double_sided);
        }
        if surface_kind == 2 {
            ensure_hair_depth_pipeline(&mut renderer, world.device, alpha_mode != 0, double_sided);
        }
    }
    ensure_outline_pipeline(&mut renderer, world.device);
    ensure_contact_shadow_pipeline(&mut renderer, world.device);
    let color_format = world.color_view.texture().format();
    ensure_composite_pipeline(&mut renderer, world.device, color_format);

    let Some(offscreen) = renderer.offscreen.as_ref() else {
        return;
    };

    // Update PostUniform (SDR vs HDR auto-detection for ACES Filmic Tone Mapping + 1/4-res Bloom).
    let apply_tonemap = if color_format == wgpu::TextureFormat::Rgba16Float {
        0.0f32
    } else {
        1.0f32
    };
    let post_u = PostUniform {
        texel_size: [
            1.0 / (offscreen.bloom_size[0].max(1) as f32),
            1.0 / (offscreen.bloom_size[1].max(1) as f32),
        ],
        apply_tonemap,
        bloom_strength: 0.24,
    };
    world
        .queue
        .write_buffer(&renderer.post_uniform_buf, 0, as_bytes(&post_u));

    let prepass_frame_bg = world.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vrm_prepass_frame_bg"),
        layout: &renderer.prepass_frame_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: renderer.frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: renderer.joint_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(world.depth),
            },
        ],
    });

    let frame_bg = world.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vrm_frame_bg"),
        layout: &renderer.frame_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: renderer.frame_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: renderer.joint_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(world.depth),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&offscreen.hair_depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&offscreen.avatar_depth_view),
            },
        ],
    });

    // Pass 0a: lightweight single-sample Hair Depth Pass (Reverse-Z cleared to 0.0) for Screen-Space Hair Cast Shadow on Face.
    {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_hair_depth_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &offscreen.hair_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &prepass_frame_bg, &[]);
        for &mesh_idx in renderer.hair_opaque_order.as_slice() {
            let mesh = &renderer.meshes[mesh_idx];
            let mat = &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let Some(pipeline) = renderer.hair_depth_pipelines.get(&(false, mat.double_sided))
            else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        for &mesh_idx in renderer.hair_mask_order.as_slice() {
            let mesh = &renderer.meshes[mesh_idx];
            let mat = &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let Some(pipeline) = renderer.hair_depth_pipelines.get(&(true, mat.double_sided))
            else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    // Pass 0b: lightweight single-sample Avatar Depth Pre-Pass (world-occluded Reverse-Z) for Screen-Space Depth-Based Rim Light.
    {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_avatar_depth_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &offscreen.avatar_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &prepass_frame_bg, &[]);
        for &mesh_idx in renderer.opaque_order.as_slice() {
            let mesh = &renderer.meshes[mesh_idx];
            let mat = &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let Some(pipeline) = renderer.avatar_depth_pipelines.get(&(false, mat.double_sided))
            else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
        for &mesh_idx in renderer.mask_order.as_slice() {
            let mesh = &renderer.meshes[mesh_idx];
            let mat = &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let Some(pipeline) = renderer.avatar_depth_pipelines.get(&(true, mat.double_sided))
            else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    // Pass 1: render contact shadow, avatar, inverted-hull outlines, and blend meshes into 4x MSAA offscreen target.
    {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_avatar_msaa_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &offscreen.msaa_color_view,
                depth_slice: None,
                resolve_target: Some(&offscreen._resolve_color_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &offscreen.msaa_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });

        pass.set_bind_group(0, &frame_bg, &[]);

        // 1. Depth-projected soft contact shadow decal (drawn before avatar geometry)
        if shadow_strength > 0.001 && depth_params[2] >= 0.0 {
            if let Some(shadow_pipeline) = renderer.contact_shadow_pipeline.as_ref() {
                pass.set_pipeline(shadow_pipeline);
                pass.draw(0..36, 0..1);
            }
        }

        // 2. Opaque & 3. Mask avatar meshes
        for order in [
            renderer.opaque_order.as_slice(),
            renderer.mask_order.as_slice(),
        ] {
            for &mesh_idx in order {
                let mesh = &renderer.meshes[mesh_idx];
                let mat =
                    &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
                let Some(pipeline) = renderer.pipelines.get(&(mat.alpha_mode, mat.double_sided))
                else {
                    continue;
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(1, &mat.bind_group, &[]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
        }

        // 4. Inverted-hull toon outline pass (opaque then mask)
        if let Some(outline_pipeline) = renderer.outline_pipeline.as_ref() {
            pass.set_pipeline(outline_pipeline);
            for order in [
                renderer.opaque_order.as_slice(),
                renderer.mask_order.as_slice(),
            ] {
                for &mesh_idx in order {
                    let mesh = &renderer.meshes[mesh_idx];
                    let mat =
                        &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
                    if !mat.outline_enabled {
                        continue;
                    }
                    pass.set_bind_group(1, &mat.bind_group, &[]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
        }

        // 5. Translucent (blend) avatar meshes
        for &mesh_idx in renderer.blend_order.as_slice() {
            let mesh = &renderer.meshes[mesh_idx];
            let mat =
                &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let Some(pipeline) = renderer.pipelines.get(&(mat.alpha_mode, mat.double_sided))
            else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }

    // Pass 2a: 1/4-resolution Bloom extract + 5-tap horizontal Gaussian blur -> bloom_a.
    {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_bloom_extract_h_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &offscreen.bloom_a_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&renderer.bloom_h_pipeline);
        pass.set_bind_group(0, &offscreen.bloom_h_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // Pass 2b: 1/4-resolution 5-tap vertical Gaussian blur -> bloom_b.
    {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_bloom_v_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &offscreen.bloom_b_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&renderer.bloom_v_pipeline);
        pass.set_bind_group(0, &offscreen.bloom_v_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    // Pass 3: composite premultiplied resolved avatar + subtle Bloom + SDR ACES Filmic Tone Mapping onto world.color_view.
    if let Some(composite_pipeline) = renderer.composite_pipelines.get(&color_format) {
        let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vrm_avatar_composite_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: world.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(composite_pipeline);
        pass.set_bind_group(0, &offscreen.composite_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
