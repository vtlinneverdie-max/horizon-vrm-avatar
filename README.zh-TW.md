[English](./README.md) | **繁體中文**

# Horizon VRM Avatar

> **專為 [Horizon（Rust Minecraft）](https://github.com/Horizon-MC) 打造的獨立客戶端 Native Mod**。將本地玩家第三人稱方塊人替換為支援 GPU 蒙皮、二次元賽璐珞 MToon 渲染、120 Hz SpringBone 物理、活人感動畫與 `.vrma` 動作系統、原版 3D 手持物品掛載與零門檻圖形介面的 **VRM 0.x / 1.0 (`.vrm` / `.glb`)** 3D 角色模型。

📖 **新手玩家請看**：[`BEGINNER_GUIDE.md`](./BEGINNER_GUIDE.md)（非開發者超白話入門指南：拖曳匯入、角色選單、圓環輪盤與常用微調）  
📜 **授權條款**：[`LICENSE`](./LICENSE)（Source-Available / All Rights Reserved — 個人免費使用，歡迎無改動收錄至免費整合包）

---

## 實機展示

### 賽璐珞光影與描邊（MToon Cel-Shading）
![MToon Cel-Shading Showcase](docs/images/showcase-rendering.png)

### 遊戲內角色選單（`Y`）
![In-Game Avatar Menu](docs/images/showcase-ui.png)

### 第三人稱 3D 手持物品與動作
![Gameplay Poses and 3D Held Items](docs/images/showcase-gameplay.png)

---

## 核心特色

### 1. 二次元賽璐珞 NPR 渲染（Anime Cel-Shading Pipeline）
- **世界環境光影整合**：完整對接 Horizon 世界光照，即時反應日光／月光、日出日落暖色散射、火把與方塊暖光、夜視效果、距離霧氣與水下濾鏡。
- **MToon 進階著色**：支援暖色 SSS（次表面散射）陰影交界、Kajiya-Kay 頭髮天使環高光、眼部與金屬高光辨識，以及 4x MSAA 與 `MASK` 材質抗鋸齒。
- **精緻臉部光影與描邊**：頭部方向光臉部陰影（避免死黑）搭配 **Screen-Space 劉海投射臉部陰影**；等寬深度輪廓光（Depth-Based Rim Light）與 FOV 補償 Clip-Space 卡通描邊（臉部細緻減重與暖棕色筆觸）。
- **深度細節與後製**：雙腳追蹤防穿牆接觸陰影（支援台階與高低差邊緣）、半透明網格依 `renderQueue` 與相機距離逐幀由後往前排序、1/4 解析度 2-Pass Bloom 光暈與 SDR/HDR 自動偵測 ACES Filmic 色調映射。

### 2. 活人感動畫與 120 Hz 物理
- **精細骨骼與表情大腦**：完整 30 根手指骨骼手勢控制、眼球追蹤與待機微跳視（Micro-Saccade）、自動眨眼，以及依遊戲狀態觸發的情境微表情（受擊、衝刺、高空墜落、進食咀嚼、喝水、安睡閉眼）。
- **自然肢體與移動防滑步**：身體朝向與視角解耦（支援原地踏步轉身）、多節段呼吸與奔跑後微喘、**2-Bone 解析式腿部 IK** 搭配位移校準步態防滑步（支援前後移動、側步與交替衝刺跳躍），以及加速／急停前傾、轉彎壓彎、落地緩衝與受擊硬直疊加層。
- **120 Hz 固定步長 SpringBone 物理**：轉身離心甩動與氣流風場、全身自動防穿模碰撞體（軀幹、大腿、小腿、手臂）與 VRM 1.0 `Plane` 碰撞體、零彈跳切線滑動推開，以及**殘缺裙擺同族骨骼自動修復**（解決部分模型下擺撕裂問題）。

### 3. Minecraft 深度遊戲動作與手持 3D 物品
- **原版 3D 物品掛載 VRM 手骨**：第三人稱直接將原版 3D 武器、工具與方塊掛載至 VRM 雙手骨骼（可透過 `/vrm items` 隨時切換純空手模式）。
- **完整互動動作**：拉弓與弩（含滿蓄微顫與拉弦手勢）、主副手舉盾格擋、進食／喝水（同步聯動嘴部咀嚼與表情）、望遠鏡、三叉戟蓄力，以及依床鋪朝向自動對齊的仰臥睡姿。
- **邊跑邊攻擊上身分層混合**：移動、跳躍或游泳中揮手攻擊與挖礦時，下半身維持流暢步態，上半身無縫混合攻擊動作（相容程序姿勢與外部 `.vrma` 動作）。

### 4. 創作者生態與零門檻 UI
- **視覺化角色選單（`Y` 鍵）**：分頁角色包卡片介面，自動提取 `.vrm` 內嵌縮圖或角色包 `preview.png`，內建即時開關（渲染／物理／動畫／自動縮放）與縮放微調。
- **表情與 Emote 圓環輪盤（長按 `V` 鍵）**：8 扇區圓環輪盤，鬆開 `V` 即時套用；支援滑鼠滾輪或右鍵快速切換「表情 ↔ Emote 動作」、單選互斥表情與 Emote 循環／單次播放切換。
- **拖曳自動匯入**：在遊戲內直接將 `.vrm`、`.glb`、`.vrma` 或整個角色包資料夾拖進視窗即可自動歸檔並切換。
- **三層動作自動降級**：每個動作狀態嚴格依序套用 **角色包專屬動作 → 全域通用 `.vrma` 動作包 → 內建程序化動畫保底**，確保任何模型都能即裝即玩。

---

## 安裝與快速上手

### 1. 建置與安裝
本 Mod 為獨立 Horizon Native Mod，使用純 Rust 標準庫依賴鏈。請先確認已安裝對應版本的 Horizon Launcher（目標版本：`nightly-2026-12-28-a397cae`）：

```powershell
# 從原始碼編譯並安裝至 Horizon 實例
<path-to-horizon-launcher>\horizon-launcher.exe native-build <path-to-horizon-vrm-avatar> --instance horizon --version nightly-2026-12-28-a397cae --trust-native-code
```

> **提示**：請透過 Horizon Launcher 啟動遊戲進入世界，按 **`F5`** 切換至第三人稱即可看到角色模型。

### 2. 放入角色模型與動作
- **一鍵下載免費示範包**：尚未安裝任何模型時會預設維持原版角色。進入遊戲後按 **`Y`** 開啟角色選單，點擊 **「下載免費示範角色包」** 即可從官方 GitHub Release 下載約 41 MB 的示範包 ZIP（內建純 Rust SHA-256 驗證），一次安裝 4 隻合法示範角色與 12 支通用 `.vrma` 動作包（`vrm_starter_anims`）。
- **拖曳匯入**：進入遊戲後按 **`Y`** 開啟角色選單，直接把 `.vrm` / `.glb` / `.vrma` 或角色包資料夾**拖進遊戲視窗**即可自動匯入。
- **手動放置路徑（Windows）**：
  - 角色模型／角色包：`%APPDATA%\Horizon\vrm-avatars\`
  - 全域 `.vrma` 動作：`%APPDATA%\Horizon\vrm-animations\`
- **預設熱鍵**（可在遊戲「選項 → 控制 → VRM Avatar」自由修改）：
  - **`Y`**：開啟／關閉視覺化角色卡片選單
  - **長按 `V`**：開啟表情／Emote 圓環輪盤（滑鼠右鍵或上方分頁切換「表情 ↔ 動作」）

---

## 遊戲內指令一覽（`/vrm`）

| 指令 | 說明 |
| :--- | :--- |
| `/vrm` 或 `/vrm info` | 查看目前模型資訊、狀態、縮放比例、SpringBone 倍率、手持物品開關與幾何統計 |
| `/vrm list` | 列出 `vrm-avatars/` 內所有可用的單檔模型與 `[Pack]` 角色包 |
| `/vrm load <名稱\|builtin>` | 載入指定模型／角色包，或切回內建測試角色 |
| `/vrm reload` | 重新載入目前模型並重新掃描資料夾 |
| `/vrm open` | 直接在系統檔案總管開啟角色資料夾 |
| `/vrm toggle` | 開關 3D 角色渲染（切換回原版史蒂夫） |
| `/vrm physics` | 開關 120 Hz SpringBone 物理擺動 |
| `/vrm items` | 開關第三人稱 VRM 手骨 3D 手持物品顯示 |
| `/vrm scale <數值\|auto>` | 設定整體縮放倍率（`0.1~10.0`）或恢復依模型高度自動縮放 |
| `/vrm headscale <倍率\|reset\|auto>` | 調整頭部骨骼比例（`0.5~2.0`），並同步縮放頭部碰撞體 |
| `/vrm spring` | 查看目前 SpringBone `stiffness` / `drag` / `gravity` 倍率 |
| `/vrm spring <param> <數值>` | 即時調整 `stiffness` / `drag` / `gravity` 倍率（`0.0~3.0`） |
| `/vrm spring reset` | 重設所有 SpringBone 倍率為 `1.00` 並重置物理狀態 |
| `/vrm expr` / `/vrm expr list` | 查看目前模型支援的表情清單與權重狀態 |
| `/vrm expr <名稱> [權重] [秒數]` | 手動觸發指定表情（例如 `/vrm expr happy 1.0`） |
| `/vrm expr reset` | 清除手動表情並恢復自動情境表情 |
| `/vrm expr auto <on\|off>` | 開關自動眨眼與遊戲情境微表情 |
| `/vrm anim` / `/vrm anim list` | 查看已載入的角色包專屬與全域 `.vrma` / `.glb` 動作清單 |
| `/vrm anim status` | 檢視 13 種動作狀態目前的來源層級（角色包／全域／程序保底） |
| `/vrm anim toggle` | 開關外部 glTF / VRMA 關鍵幀動畫（關閉時強制使用程序姿勢） |
| `/vrm anim reload` | 重新載入 `.vrma` 動作與 `.anim.json` 校準設定 |
| `/vrm anim play <關鍵字> [loop\|once] [速度]` | 播放指定 Emote 動作（支援 `pack:` / `glb:` / `global:` 前綴） |
| `/vrm anim stop` | 停止目前播放中的 Emote 動作 |
| `/vrm anim bind <狀態> <目標\|procedural>` | 即時將特定狀態綁定至指定動作或改回程序姿勢 |
| `/vrm anim pack [名稱\|default]` | 檢視或切換 `vrm-animations/<pack>/` 全域動作包 |

---

## 社群資源、示範包授權標註與贊助

- **社群角色包倉庫**：
  [horizon-vrm-packs](https://github.com/vtlinneverdie-max/horizon-vrm-packs) — 官方社群合法角色包、純設定補丁包與 `.vrma` 動作包索引庫。
- **免費示範包授權與原作者標註**（不包含於 `.hmod` 本體內，僅於玩家主動點擊 `Y` 選單按鈕時下載）：
  - **4 隻合法示範角色**：
    - **Vita** 與 **HairSample Male** — **pixiv Inc. (VRoid Studio)**（`CC0-1.0`）
    - **Seed-san** — **VirtualCast, Inc.**（`VRM Public License 1.0`）
    - **VRM1 Constraint Twist Sample** — **pixiv Inc.**（`VRM Public License 1.0`）
  - **12 支 MIT 授權通用 `.vrma` 動作包（`vrm_starter_anims`）**：
    - **TK256**（[`tk256ailab/vrm-viewer`](https://github.com/tk256ailab/vrm-viewer)，MIT License）
    - **ZaberKo**（[`ZaberKo/vrm-studio`](https://github.com/ZaberKo/vrm-studio)，MIT License — `idle.vrma`）
- **自願贊助**：
  [![Support on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/vtlinneverdiemax)  
  *所有核心功能永久免費開源閱覽與個人使用，贊助純屬自願支持開發維護。*

---

## 已知限制與未來規劃

- [ ] **多人模式遠端玩家渲染**：目前僅替換本地玩家第三人稱模型，尚未同步渲染伺服器內其他玩家的 VRM 模型。
- [ ] **第一人稱身體模式**：目前於第一人稱視角下不顯示 VRM 身體與手部模型，僅於第三人稱視角渲染。
- [ ] **第三方光影包陰影貼圖限制**：本 Mod 透過獨立的 MToon 渲染管線與 Horizon 環境光資料整合，尚未直接寫入第三方光影包的即時陰影貼圖（Shadow Map）。

---

## 作者的話與聯繫方式

作者目前仍算是 Mod 開發新手，也知道現階段版本還有不少 Bug，目前正在一步步持續修復與改進中。

- **問題回報與建議**：歡迎直接到 [GitHub Issues](https://github.com/vtlinneverdie-max/horizon-vrm-avatar/issues) 回報或留言討論。
- **額外功能請求／客製化 Mod 製作**：如果有額外需求或 Mod 製作合作想法，歡迎來信至 **vtlinneverdie@gmail.com** 與我聯繫。

---

## 授權摘要

本專案採用 **Source-Available / All Rights Reserved** 專屬條款（詳見 [`LICENSE`](./LICENSE)）：
- ✅ **允許**：個人免費下載與遊玩；使用**官方未修改原版檔案**並保留署名與官方連結的前提下，收錄至免費公開整合包；透過官方 GitHub Pull Request 提交修正或功能。
- ❌ **禁止**：未經授權私自二改重發、於整合包或重發檔夾帶未經審核的第三方模型（特別是侵權或 NSFW 模型）、任何商業營利或閉源分發、移除或篡改原作者署名與官方贊助連結。
- ⚠️ **免責聲明**：本 Mod 依現狀提供；任何非官方修改版或玩家本機自行載入之第三方 VRM/VRMA 模型所引發的崩潰、違規內容或版權問題，原作者概不負責。
