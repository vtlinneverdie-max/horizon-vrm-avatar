# Horizon VRM Avatar

> ⚠️ **狀態：🚧 未做完成（WIP / 開發中原型）**
> 本倉庫為開發中途的快照，上傳至 GitHub 方便其他 AI 接手開發，以及搭配純聊天 AI（例如 Gemini）進行觀念解說與問題討論。
> 第三方測試模型（`*.vrm` / `*.glb`）因版權與檔案大小考量已透過 `.gitignore` 排除，不包含在倉庫內。

## 專案簡介
這是一個獨立的 **Horizon（Rust Minecraft）客戶端 Native Mod**（`horizon_vrm_avatar`），用來將本地玩家第三人稱的原版方塊人模型，替換成支援 GPU 蒙皮（4-bone skinning）與 CPU Verlet **SpringBone** 物理擺動（裙擺、頭髮、耳環、緞帶）的 **VRM 0.x / 1.0 (`.vrm` / `.glb`)** 3D 角色模型。

## 導覽文件
- [`HANDOFF.md`](./HANDOFF.md) — 給接手開發的 AI / 開發者的完整架構、已知問題、編譯指令與踩坑限制
- [`BEGINNER_GUIDE.md`](./BEGINNER_GUIDE.md) — 給零基礎使用者的白話解說（眼鏡框為何斷斷續續、動作如何綁定、哪裡找免費模型資源、名詞速查表、以及純聊天 Gemini 討論開場白範本）

## 目前進度

### 已完成（Working）
- [x] 純 Rust GLB / VRM 0.x / 1.0 解析器與 `unify_skins()` 單一 GPU 關節調色盤（`MAX_JOINTS = 512`）
- [x] 自動 T-Pose 手臂自然垂放校正（`src/anim.rs`）
- [x] 120 Hz 固定步長 SpringBone 物理穩定化（`src/spring_bone.rs`）
  - 累加器、hitch 幀阻尼衰減、高幀率零子步插值姿態套用
  - VRM 1.0 `Capsule` 碰撞體精確線段距離
  - 初始化重疊碰撞體排除（修正瀏海／耳環抽動）
  - 依骨骼長度的阻尼下限、速度鉗制、最大擺角限制與非彈性反彈阻尼
- [x] MToon 暖色陰影與臉部防死黑光影（`src/vrm.rs`, `src/mixins/world_drawn.rs`）
  - 解析 VRM 0.x `_ShadeColor`（sRGB 轉線性）與 VRM 1.0 `shadeColorFactor`
  - 主光仰角保護、半球環境光（天光 + 暖色地面反彈）、微弱鏡頭補光
- [x] `/vrm spring` 物理微調指令與 `/vrm headscale` 頭部縮放比例指令
- [x] `world_pos.y` 落地／滯空推算（`GroundTracker`）、修正蹲姿（上半身前傾＋屈膝）、走路膝蓋後彎／骨盆起伏與扭轉、跳躍收腿（`src/anim.rs`, `src/render_bridge.rs`）
- [x] VRM 0.x / 1.0 表情與 Blink 眨眼偵測（`/vrm info` 顯示數量與是否支援眨眼，`src/vrm.rs`）

### 未完成 / 已知問題（TODO / Known Issues）
- [ ] **細眼鏡框斷斷續續**（如 `Vayuna.vrm` 的 `Accessory_GlassesLowFrame_01_MATCAP`：`MASK` 裁切、無 mipmap、無 MSAA/alpha-to-coverage、TAA 抖動無 motion vector）
- [ ] **半透明層排序**（尚未讀取 VRM `renderQueue` 或依相機距離由後往前排序 `BLEND` 網格）
- [ ] **完整遊戲動作綁定**（揮手/攻擊/挖礦 `Hooks::set_player_pose`、拿道具、拉弓、舉盾、游泳、騎乘、睡覺、受傷閃紅）
- [ ] **臉部表情與眨眼**（已解析表情清單與 Blink 偵測，尚未載入 Morph Target 頂點位移與自動眨眼播放）
- [ ] **完整 MToon Shader**（陰影貼圖、`_ShadeShift`/`_ShadeToony`、Rim Light、MatCap、卡通外框線）
- [ ] **TAA 縮放解析度深度測試退路**（`world.depth_size != world.size` 時改用手動 `textureLoad` 遮擋判斷）
- [ ] **多人模式其他玩家與第一人稱身體模式**

## 遊戲內指令（`/vrm`）
| 指令 | 功能說明 |
| :--- | :--- |
| `/vrm` / `/vrm info` | 查看目前模型、狀態、頭部比例、SpringBone 倍率與幾何統計 |
| `/vrm list` | 列出 `vrm-avatars/` 資料夾內可用的 `.vrm` / `.glb` 模型 |
| `/vrm load <檔名\|builtin>` | 載入指定模型，或切回內建測試裙擺角色 |
| `/vrm reload` | 重新載入目前模型或重新掃描資料夾 |
| `/vrm toggle` | 開關 3D 角色渲染（切回原版模型） |
| `/vrm physics` | 開關 SpringBone 物理擺動 |
| `/vrm scale <數值\|auto>` | 手動設定整體縮放（`0.1~10.0`）或恢復依模型高度自動縮放 |
| `/vrm headscale <倍率\|reset\|auto>` | 調整頭部骨骼比例（`0.5~2.0`），並同步縮放頭部碰撞體 |
| `/vrm spring` | 查看目前 `stiffness` / `drag` / `gravity` 倍率 |
| `/vrm spring stiffness\|drag\|gravity <0.0~3.0>` | 即時調整 SpringBone 參數倍率 |
| `/vrm spring reset` | 重設所有 SpringBone 倍率為 `1.00` 並重置物理狀態 |

## 模型放置與編譯方式
- **模型放置資料夾**：`%APPDATA%\Horizon\vrm-avatars\`（支援 `.vrm` / `.glb`）
- **目標 Horizon 版本**：`nightly-2026-12-28-a397cae`（最新已安裝建置：`native-a397cae-ba24fe8e62c6`）

```powershell
# 編譯並安裝到 Horizon 實例
A:\Horizon\horizon-launcher.exe native-build <本專案路徑> --instance horizon --version nightly-2026-12-28-a397cae --trust-native-code
```

- 編譯後請從 `A:\Horizon\horizon-launcher.exe` 點擊 Play 啟動遊戲，按 **F5** 切換第三人稱查看。
- 完整技術限制與 PowerShell 背景等待注意事項請參考 [`HANDOFF.md`](./HANDOFF.md)。
