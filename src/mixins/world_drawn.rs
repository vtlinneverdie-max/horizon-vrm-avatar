fn world_drawn(world: &mut WorldDrawn<'_>) {
    struct GpuMesh {
        vertex_buffer: wgpu::Buffer,
        index_buffer: wgpu::Buffer,
        index_count: u32,
        material_index: usize,
    }

    struct GpuMaterial {
        bind_group: wgpu::BindGroup,
        alpha_mode: u32,
        double_sided: bool,
    }

    struct GpuAvatarRenderer {
        shader: wgpu::ShaderModule,
        frame_bgl: wgpu::BindGroupLayout,
        mat_bgl: wgpu::BindGroupLayout,
        pipeline_layout: wgpu::PipelineLayout,
        sampler: wgpu::Sampler,
        frame_uniform_buf: wgpu::Buffer,
        joint_buf: wgpu::Buffer,
        frame_bg: wgpu::BindGroup,
        pipelines: ::std::collections::HashMap<(wgpu::TextureFormat, bool, bool, bool), wgpu::RenderPipeline>,
        meshes: ::std::vec::Vec<GpuMesh>,
        materials: ::std::vec::Vec<GpuMaterial>,
        uploaded_revision: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FrameUniform {
        view_proj: [[f32; 4]; 4],
        model_offset_scale: [f32; 4], // xyz = player - camera, w = scale
        sun_dir_light: [f32; 4],      // xyz = sun dir, w = packed light factor (0.25..1.0)
        ambient_rgb: [f32; 4],        // xyz = ambient/sky tint
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MaterialUniform {
        base_color: [f32; 4],
        shade_color: [f32; 4],
        params: [f32; 4], // x = alpha_cutoff, y = alpha_mode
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
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: aligned,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        buf
    }

    const WGSL: &str = r#"
struct FrameUniform {
    view_proj: mat4x4<f32>,
    model_offset_scale: vec4<f32>,
    sun_dir_light: vec4<f32>,
    ambient_rgb: vec4<f32>,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var<storage, read> joints: array<mat4x4<f32>>;

@group(1) @binding(0) var<uniform> mat: MaterialUniform;
@group(1) @binding(1) var base_tex: texture_2d<f32>;
@group(1) @binding(2) var base_smp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) rel_pos: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
    let skin =
        joints[v.joints.x] * v.weights.x +
        joints[v.joints.y] * v.weights.y +
        joints[v.joints.z] * v.weights.z +
        joints[v.joints.w] * v.weights.w;
    let skinned_pos = (skin * vec4<f32>(v.pos, 1.0)).xyz;
    let skinned_nrm = (skin * vec4<f32>(v.normal, 0.0)).xyz;
    let rel_pos = skinned_pos * frame.model_offset_scale.w + frame.model_offset_scale.xyz;

    var out: VsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel_pos, 1.0);
    out.normal = normalize(skinned_nrm + vec3<f32>(0.0, 1e-5, 0.0));
    out.uv = v.uv;
    out.rel_pos = rel_pos;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(base_tex, base_smp, in.uv);
    let col = tex * mat.base_color;
    if (mat.params.y > 0.5 && mat.params.y < 1.5 && col.a < mat.params.x) {
        discard;
    }
    let n = normalize(in.normal);
    let l = normalize(frame.sun_dir_light.xyz + vec3<f32>(0.0, 1e-4, 0.0));
    let half_lambert = dot(n, l) * 0.5 + 0.5;
    // Soft directional cel ramp
    let cel = smoothstep(0.30, 0.68, half_lambert);

    // Warm MToon shade tint with gentle floor
    let raw_shade = clamp(mat.shade_color.rgb, vec3<f32>(0.45), vec3<f32>(1.0));
    let warm_floor = vec3<f32>(0.76, 0.71, 0.70);
    let shade_tint = mix(warm_floor, raw_shade * vec3<f32>(0.84, 0.82, 0.84), 0.65);

    // Hemisphere ambient (sky from above + warm ground bounce from below)
    let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let sky_tint = clamp(frame.ambient_rgb.rgb, vec3<f32>(0.72, 0.74, 0.78), vec3<f32>(1.05, 1.05, 1.08));
    let ground_bounce = vec3<f32>(0.78, 0.72, 0.68);
    let hemi = mix(ground_bounce, sky_tint, hemi_t);

    // Subtle camera-facing fill light so downward-tilted faces remain legible
    let v = normalize(-in.rel_pos + vec3<f32>(0.0, 0.0, 1e-5));
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let cam_fill = 0.08 + 0.14 * ndotv;

    // Combine without double-darkening ambient * light_level
    let shadow_color = shade_tint * mix(vec3<f32>(0.72), hemi, 0.55) + vec3<f32>(cam_fill * 0.65);
    let lit_color = mix(vec3<f32>(0.96, 0.96, 0.96), sky_tint, 0.20) + vec3<f32>(cam_fill * 0.15);
    let lighting = mix(min(shadow_color, vec3<f32>(0.92)), min(lit_color, vec3<f32>(1.05)), cel);
    let light_level = frame.sun_dir_light.w;
    let world_scale = mix(0.48, 1.0, clamp((light_level - 0.42) / 0.58, 0.0, 1.0));
    let lit = col.rgb * lighting * world_scale;
    return vec4<f32>(lit, col.a);
}
"#;

    fn init_renderer(device: &wgpu::Device) -> GpuAvatarRenderer {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vrm_avatar_shader"),
            source: wgpu::ShaderSource::Wgsl(::std::borrow::Cow::Borrowed(WGSL)),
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
            ],
        });

        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm_mat_bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vrm_pipeline_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vrm_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let frame_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm_frame_uniform"),
            size: ::core::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let joint_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm_joint_palette"),
            size: (512 * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vrm_frame_bg"),
            layout: &frame_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: joint_buf.as_entire_binding(),
                },
            ],
        });

        GpuAvatarRenderer {
            shader,
            frame_bgl,
            mat_bgl,
            pipeline_layout,
            sampler,
            frame_uniform_buf,
            joint_buf,
            frame_bg,
            pipelines: ::std::collections::HashMap::new(),
            meshes: ::std::vec::Vec::new(),
            materials: ::std::vec::Vec::new(),
            uploaded_revision: 0,
        }
    }

    fn get_or_create_pipeline<'a>(
        renderer: &'a mut GpuAvatarRenderer,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        use_depth: bool,
        double_sided: bool,
        alpha_blend: bool,
    ) -> &'a wgpu::RenderPipeline {
        let key = (color_format, use_depth, double_sided, alpha_blend);
        renderer.pipelines.entry(key).or_insert_with(|| {
            let vertex_attrs = [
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
            ];
            let vbl = wgpu::VertexBufferLayout {
                array_stride: 64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &vertex_attrs,
            };
            let blend = if alpha_blend {
                Some(wgpu::BlendState::ALPHA_BLENDING)
            } else {
                Some(wgpu::BlendState::REPLACE)
            };
            let depth_stencil = if use_depth {
                Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(!alpha_blend),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                })
            } else {
                None
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("vrm_avatar_pipeline"),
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
                depth_stencil,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &renderer.shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    static RENDERER: ::std::sync::OnceLock<::std::sync::Mutex<GpuAvatarRenderer>> =
        ::std::sync::OnceLock::new();

    let lock = RENDERER.get_or_init(|| ::std::sync::Mutex::new(init_renderer(world.device)));
    let Ok(mut renderer) = lock.lock() else {
        return;
    };

    let Some(prepared) =
        horizon_vrm_avatar::render_bridge::prepare_render_frame(renderer.uploaded_revision)
    else {
        return;
    };

    if let Some(upload) = prepared.upload {
        let mut tex_views = ::std::vec::Vec::with_capacity(upload.textures.len());
        for t in &upload.textures {
            let tex = world.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vrm_tex"),
                size: wgpu::Extent3d {
                    width: t.width.max(1),
                    height: t.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            world.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &t.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(t.width.max(1) * 4),
                    rows_per_image: Some(t.height.max(1)),
                },
                wgpu::Extent3d {
                    width: t.width.max(1),
                    height: t.height.max(1),
                    depth_or_array_layers: 1,
                },
            );
            tex_views.push(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        }

        let mut materials = ::std::vec::Vec::with_capacity(upload.materials.len());
        for m in &upload.materials {
            let u = MaterialUniform {
                base_color: m.base_color_factor,
                shade_color: m.shade_color_factor,
                params: [m.alpha_cutoff, m.alpha_mode as f32, 0.0, 0.0],
            };
            let mbuf = make_buffer(
                world.device,
                "vrm_mat_u",
                as_bytes(&u),
                wgpu::BufferUsages::UNIFORM,
            );
            world.queue.write_buffer(&mbuf, 0, as_bytes(&u));
            let tview = &tex_views[m.texture_index.min(tex_views.len().saturating_sub(1))];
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
                        resource: wgpu::BindingResource::TextureView(tview),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&renderer.sampler),
                    },
                ],
            });
            materials.push(GpuMaterial {
                bind_group: bg,
                alpha_mode: m.alpha_mode,
                double_sided: m.double_sided,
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
            });
        }

        renderer.meshes = meshes;
        renderer.materials = materials;
        renderer.uploaded_revision = upload.revision;
    }

    if renderer.meshes.is_empty() || renderer.materials.is_empty() {
        return;
    }

    // Compute camera-relative light factor from packed MC light (sky=bits 0..8, block=bits 8..16, 16x fixed-point)
    let sky_l = ((prepared.packed_light & 0xFF) as f32 / 240.0).clamp(0.0, 1.0);
    let blk_l = (((prepared.packed_light >> 8) & 0xFF) as f32 / 240.0).clamp(0.0, 1.0);
    let light_level = (sky_l * world.look.sky_light_factor.max(0.32))
        .max(blk_l)
        .clamp(0.42, 1.0);

    // Key light elevation protection: blend smoothly toward a soft overhead-front key direction
    // when the sun is low or below the horizon.
    let raw_lx = world.look.light_direction.x;
    let raw_ly = world.look.light_direction.y;
    let raw_lz = world.look.light_direction.z;
    let raw_len = (raw_lx * raw_lx + raw_ly * raw_ly + raw_lz * raw_lz).sqrt();
    let (sx, sy, sz) = if raw_len > 1e-4 {
        (raw_lx / raw_len, raw_ly / raw_len, raw_lz / raw_len)
    } else {
        (0.35, 0.80, 0.48)
    };
    let elev_blend = ((0.25 - sy) / 0.55).clamp(0.0, 1.0);
    let lifted_y = sy.max(0.35);
    let kx = sx * (1.0 - elev_blend) + 0.32 * elev_blend;
    let ky = lifted_y * (1.0 - elev_blend) + 0.82 * elev_blend;
    let kz = sz * (1.0 - elev_blend) + 0.48 * elev_blend;
    let klen = (kx * kx + ky * ky + kz * kz).sqrt().max(1e-4);

    let rel_x = (prepared.world_pos[0] - world.camera.x) as f32;
    let rel_y = (prepared.world_pos[1] - world.camera.y) as f32;
    let rel_z = (prepared.world_pos[2] - world.camera.z) as f32;

    let frame_u = FrameUniform {
        view_proj: world.jittered.to_cols_array_2d(),
        model_offset_scale: [rel_x, rel_y, rel_z, prepared.scale],
        sun_dir_light: [kx / klen, ky / klen, kz / klen, light_level],
        ambient_rgb: [
            world.look.ambient_light_color[0].clamp(0.55, 1.1),
            world.look.ambient_light_color[1].clamp(0.55, 1.1),
            world.look.ambient_light_color[2].clamp(0.60, 1.1),
            1.0,
        ],
    };

    world
        .queue
        .write_buffer(&renderer.frame_uniform_buf, 0, as_bytes(&frame_u));
    let joint_bytes = slice_as_bytes(&prepared.joint_matrices);
    world.queue.write_buffer(&renderer.joint_buf, 0, joint_bytes);

    let use_depth = world.depth_size == world.size;
    let color_format = world.color_format;

    // Pre-build any missing pipelines before opening the render pass.
    for i in 0..renderer.materials.len() {
        let double_sided = renderer.materials[i].double_sided;
        let alpha_blend = renderer.materials[i].alpha_mode == 2;
        let _ = get_or_create_pipeline(
            &mut renderer,
            world.device,
            color_format,
            use_depth,
            double_sided,
            alpha_blend,
        );
    }

    let depth_attachment = if use_depth {
        Some(wgpu::RenderPassDepthStencilAttachment {
            view: world.depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        })
    } else {
        None
    };

    let mut pass = world.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("vrm_avatar_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: world.color_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: depth_attachment,
        ..Default::default()
    });

    pass.set_bind_group(0, &renderer.frame_bg, &[]);

    // Pass 1: opaque & alpha-mask meshes; Pass 2: alpha-blend meshes.
    for want_blend in [false, true] {
        for mesh in &renderer.meshes {
            let mat = &renderer.materials[mesh.material_index.min(renderer.materials.len() - 1)];
            let is_blend = mat.alpha_mode == 2;
            if is_blend != want_blend {
                continue;
            }
            let key = (color_format, use_depth, mat.double_sided, is_blend);
            let Some(pipeline) = renderer.pipelines.get(&key) else {
                continue;
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &mat.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
}
