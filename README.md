**English** | [繁體中文](./README.zh-TW.md)

# Horizon VRM Avatar

> **A standalone client-side Native Mod for [Horizon (Rust Minecraft)](https://github.com/Horizon-MC)** that replaces the local player's third-person model with GPU-skinned **VRM 0.x / 1.0 (`.vrm` / `.glb`)** anime avatars, featuring an MToon NPR cel-shading pipeline, 120 Hz SpringBone physics, expressive procedural + `.vrma` animations, vanilla 3D held items, and a zero-friction in-game GUI.

📖 **Beginner's Guide**: [`BEGINNER_GUIDE.md`](./BEGINNER_GUIDE.md) *(Traditional Chinese — plain-language walkthrough for drag-and-drop import, avatar menu, radial wheel, and common tweaks)*  
📜 **License**: [`LICENSE`](./LICENSE) *(Source-Available / All Rights Reserved — free for personal use; unmodified inclusion in free public modpacks is welcome)*

---

## Showcase

### MToon Cel-Shading & Lighting
![MToon Cel-Shading Showcase](docs/images/showcase-rendering.png)

### In-Game Avatar Menu (`Y`)
![In-Game Avatar Menu](docs/images/showcase-ui.png)

### Third-Person 3D Held Items & Poses
![Gameplay Poses and 3D Held Items](docs/images/showcase-gameplay.png)

---

## Core Features

### 1. Anime Cel-Shading Pipeline (MToon NPR)
- **World Lighting Integration**: Syncs with Horizon world lighting in real time—sun/moon light, warm sunrise/sunset scattering, torch & block light, night vision, distance fog, and underwater tint.
- **Advanced MToon Shading**: Warm subsurface scattering (SSS) shadow transitions, Kajiya-Kay hair angel-ring highlights, eye & metallic highlight detection, plus 4x MSAA and `MASK` material anti-aliasing.
- **Refined Face Shading & Outlines**: Directional head lighting (prevents harsh black shadows on faces) with **screen-space bangs-to-face cast shadows**, uniform depth-based rim lighting, and FOV-compensated clip-space toon outlines with lighter warm-brown facial strokes.
- **Depth & Post-Processing**: Dual-foot contact shadows (ledge/step aware), per-frame back-to-front translucent mesh sorting by `renderQueue` and camera distance, 1/4-resolution 2-pass bloom, and automatic SDR/HDR ACES Filmic tone mapping.

### 2. Lifelike Motion & 120 Hz Physics
- **Expressive Bones & Facial Brain**: Full 30-finger bone gestures, eye tracking with idle micro-saccades, automatic blinking, and context-aware facial expressions (hurt, sprinting, falling, eating/chewing, drinking, sleeping).
- **Natural Locomotion & Anti-Foot-Sliding**: Decoupled body/head yaw (with in-place turn stepping), multi-segment breathing & post-sprint panting, **analytic 2-bone leg IK** with velocity-calibrated gait (forward, strafing, and alternating sprint jumps), plus lean-on-acceleration/braking, turn banking, landing cushion, and hurt flinch layers.
- **120 Hz Fixed-Timestep SpringBone Physics**: Centrifugal swing on turns, airflow wind fields, automatic full-body anti-clipping colliders (torso, thighs, calves, arms) plus VRM 1.0 `Plane` colliders, bounce-free tangent sliding, and **incomplete skirt sibling-bone auto-repair**.

### 3. Deep Minecraft Gameplay Integration
- **Vanilla 3D Held Items on VRM Hands**: Attaches vanilla 3D weapons, tools, and blocks directly to the VRM hand bones in third-person (toggleable anytime via `/vrm items`).
- **Full Action Coverage**: Bow & crossbow drawing (with full-charge tremble and string-pull hand pose), main/off-hand shield blocking, eating & drinking (synced with jaw chewing and expressions), spyglass, trident charging, and bed-aligned supine sleeping poses.
- **Upper-Body Layered Attack Blending**: Attacking or mining while running, jumping, or swimming preserves smooth lower-body locomotion while seamlessly blending upper-body swing animations (compatible with both procedural poses and external `.vrma` clips).

### 4. Creator Ecosystem & Zero-Friction UI
- **Visual Avatar Menu (`Y`)**: Paginated avatar pack cards that automatically extract embedded `.vrm` thumbnails or pack `preview.png`, with instant toggles (render / physics / animations / auto-scale) and scale fine-tuning.
- **Expression & Emote Radial Wheel (Hold `V`)**: 8-sector radial menu applied on release; switch between Expressions and Emotes via mouse wheel or right-click, with exclusive expression selection and loop/once emote playback.
- **Drag-and-Drop Import**: Drag `.vrm`, `.glb`, `.vrma`, or entire avatar pack folders directly into the game window to auto-organize and switch immediately.
- **3-Tier Animation Fallback**: Every motion state resolves strictly in order: **Pack-specific animation → Global `.vrma` animation pack → Built-in procedural fallback**, so any model works out of the box.

---

## Installation & Quick Start

### 1. Building & Installing
This is a standalone Horizon Native Mod built with a pure Rust `std` dependency chain. Make sure you have the matching Horizon Launcher installed (target version: `nightly-2026-12-28-a397cae`):

```powershell
# Build from source and install into your Horizon instance
<path-to-horizon-launcher>\horizon-launcher.exe native-build <path-to-horizon-vrm-avatar> --instance horizon --version nightly-2026-12-28-a397cae --trust-native-code
```

> **Tip**: Launch the game through Horizon Launcher, enter a world, and press **`F5`** to switch to third-person view.

### 2. Adding Avatars & Animations
- **1-Click Free Starter Pack**: If no avatars are installed yet, the mod defaults cleanly to the vanilla player model. Press **`Y`** in-game and click **Download Starter Pack** to fetch the official ~41 MB Starter Pack ZIP (verified with pure-Rust SHA-256) containing 4 legal sample avatars and 12 general-purpose `.vrma` animations (`vrm_starter_anims`).
- **Drag-and-Drop Import**: Press **`Y`** in-game to open the Avatar Menu, then **drag and drop** `.vrm`, `.glb`, `.vrma`, or avatar pack folders straight into the game window.
- **Manual paths (Windows)**:
  - Avatars / Packs: `%APPDATA%\Horizon\vrm-avatars\`
  - Global `.vrma` Animations: `%APPDATA%\Horizon\vrm-animations\`
- **Default Keybinds** *(customizable under Options → Controls → VRM Avatar)*:
  - **`Y`**: Open / close the visual Avatar Menu
  - **Hold `V`**: Open the Expression / Emote Radial Wheel (right-click or use the top tab to switch between Expressions and Emotes)

---

## Commands (`/vrm`)

| Command | Description |
| :--- | :--- |
| `/vrm` or `/vrm info` | Show current model info, status, scale, SpringBone multipliers, held-item toggle, and geometry stats |
| `/vrm list` | List all single-file models and `[Pack]` folders in `vrm-avatars/` |
| `/vrm load <name\|builtin>` | Load a specific model/pack, or switch back to the built-in test avatar |
| `/vrm reload` | Reload the current model and rescan the avatar folder |
| `/vrm open` | Open the avatar folder in your system file explorer |
| `/vrm toggle` | Toggle 3D VRM avatar rendering (switch back to vanilla Steve) |
| `/vrm physics` | Toggle 120 Hz SpringBone physics simulation |
| `/vrm items` | Toggle third-person 3D held items attached to VRM hand bones |
| `/vrm scale <value\|auto>` | Set overall scale (`0.1–10.0`) or restore automatic height-based scaling |
| `/vrm headscale <value\|reset\|auto>` | Adjust head bone scale (`0.5–2.0`) and sync the head collider |
| `/vrm spring` | View current SpringBone `stiffness` / `drag` / `gravity` multipliers |
| `/vrm spring <param> <value>` | Adjust `stiffness` / `drag` / `gravity` multiplier in real time (`0.0–3.0`) |
| `/vrm spring reset` | Reset all SpringBone multipliers to `1.00` and reset physics state |
| `/vrm expr` / `/vrm expr list` | List supported expressions and their current weights |
| `/vrm expr <name> [weight] [seconds]` | Trigger a specific expression manually (e.g. `/vrm expr happy 1.0`) |
| `/vrm expr reset` | Clear manual expression override and resume automatic expressions |
| `/vrm expr auto <on\|off>` | Toggle automatic blinking and contextual gameplay micro-expressions |
| `/vrm anim` / `/vrm anim list` | List loaded pack-specific and global `.vrma` / `.glb` animation clips |
| `/vrm anim status` | Inspect the active source tier (pack / global / procedural) for all 13 motion states |
| `/vrm anim toggle` | Toggle external glTF / VRMA keyframe animations (forces procedural poses when off) |
| `/vrm anim reload` | Reload `.vrma` clips and `.anim.json` calibration configs |
| `/vrm anim play <keyword> [loop\|once] [speed]` | Play an emote clip (supports `pack:` / `glb:` / `global:` prefixes) |
| `/vrm anim stop` | Stop the currently playing emote |
| `/vrm anim bind <state> <target\|procedural>` | Bind a motion state to a specific clip or revert it to procedural |
| `/vrm anim pack [name\|default]` | View or switch the active global animation pack under `vrm-animations/<pack>/` |

---

## Community Avatar Packs, Starter Pack Credits & Support

- **Community Avatar Packs**:
  [horizon-vrm-packs](https://github.com/vtlinneverdie-max/horizon-vrm-packs) — Official community index for compliant avatar packs, config-only patches, and `.vrma` animation packs.
- **Optional 1-Click Starter Pack Credits** *(not bundled inside `.hmod`; downloaded only when clicked in the `Y` menu)*:
  - **4 Sample Avatars**:
    - **Vita** & **HairSample Male** — **pixiv Inc. (VRoid Studio)** (`CC0-1.0`)
    - **Seed-san** — **VirtualCast, Inc.** (`VRM Public License 1.0`)
    - **VRM1 Constraint Twist Sample** — **pixiv Inc.** (`VRM Public License 1.0`)
  - **12 General `.vrma` Animations (`vrm_starter_anims`, MIT License)**:
    - **TK256** ([`tk256ailab/vrm-viewer`](https://github.com/tk256ailab/vrm-viewer), MIT License)
    - **ZaberKo** ([`ZaberKo/vrm-studio`](https://github.com/ZaberKo/vrm-studio), MIT License — `idle.vrma`)
- **Support Development**:
  [![Support on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/vtlinneverdiemax)  
  *All core features are free for personal use and source-available forever. Donations are completely voluntary.*

---

## Known Limitations & Roadmap

- [ ] **Multiplayer Remote Avatars**: Currently replaces only the local player's third-person model; remote players' VRM models are not synced yet.
- [ ] **First-Person Body Mode**: VRM body and hands are rendered in third-person only and are not yet shown in first-person view.
- [ ] **Shader Pack Shadow Map Integration**: Uses an independent MToon rendering pipeline integrated with Horizon's world lighting; does not yet write directly into third-party shader packs' real-time shadow maps.

---

## Author's Note & Contact

I'm still relatively new to mod development, and I'm aware that the current version still has quite a few bugs. I'm actively working on fixing them and improving the mod step by step.

- **Bug Reports & Feedback**: Feel free to open an issue on [GitHub Issues](https://github.com/vtlinneverdie-max/horizon-vrm-avatar/issues).
- **Extra Feature Requests / Custom Mod Development**: If you have special requests or would like to discuss custom mod development, feel free to contact me at **vtlinneverdie@gmail.com**.

---

## License Summary

This project is released under a **Source-Available / All Rights Reserved** license (see [`LICENSE`](./LICENSE) for full terms):
- ✅ **Permitted**: Free personal download and gameplay; inclusion in free public modpacks using **official unmodified files** with original attribution and official links intact; submitting fixes or features via official GitHub Pull Requests.
- ❌ **Not Permitted**: Unauthorized modified redistribution; bundling unverified third-party models (especially infringing or NSFW assets) in redistributions or modpacks; commercial use or closed-source derivatives; removing or altering author attribution or official support links.
- ⚠️ **Disclaimer**: Provided "AS IS". The author assumes no responsibility for crashes, policy-violating content, or copyright disputes caused by unofficial builds or third-party VRM/VRMA files loaded locally by users.
