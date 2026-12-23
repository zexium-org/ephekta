# ephekta 実装計画

前提: `zexium → ephekta → ngpu` 一方向。ephekta は描画・合成・エフェクト層、editor 機能は Zexium、GPU 抽象は ngpu。性能優先、wgpu 互換の安全側 API にはしない。16 項目は全部やる。順序は依存関係で決める。

## 境界

- ephekta が持つ: 色空間変換、合成、ジオメトリ描画、ライティング/RT、ポスト、フレームグラフ、リソースプール方針
- Zexium が持つ: タイムライン、デコード、UI、プロジェクト、書き出し制御
- ngpu が持つ: device/queue、bindless、barrier（declare_uses）、pipeline、RT AS、surface、外部メモリ import
- 入力は「テクスチャ + 色メタデータ（primaries/transfer/range/matrix）」で受ける。デコード方式を知らない
- 出力は「テクスチャ + 色メタデータ」。present/encode は呼び出し側

## API スケッチ

```rust
let mut fx = Ephekta::new(device)?;               // ngpu Device を借用、所有しない
let frame = fx.begin(FrameDesc { size, working: WorkingSpace::Linear709, output: Output::SdrSrgb })?;
frame.layer(tex, ColorMeta::bt709_limited(), Transform::identity(), Blend::Normal)?;
frame.layer(tex2, meta, transform, Blend::Screen)?;
frame.effect(Effect::Bloom { threshold, knee, strength })?;
let out = frame.finish()?;                        // ngpu Texture + ColorMeta
```

- 即時記録 + 内部フレームグラフ。pass 順序・barrier は declare_uses に委ねる
- 失敗は Result、panic なし。検証は debug assert + release フォールバック
- 型で色空間を分ける: `LinearTex` / `EncodedTex`、変換は明示関数だけ

## フェーズ

### Phase 0: 土台
- crate 骨格、CI（下記）、ngpu git 依存（pin なし常に最新、Cargo.lock は gitignore）
- フレームグラフ最小形、Rgba16Float 中間テクスチャプール（ngpu TexturePool 厳密キー）
- 検証: 空フレームが 3OS CI で通る

### Phase 1: 縦切り 1 フレーム（項目 1,2,3 の核）
- NV12/P010/YUV420P サンプリング + BT.601/709/2020 変換（limited/full）
- リニア合成、ブレンド 8 種（通常/加算/スクリーン/乗算/オーバーレイ/比較明暗/マスク）
- ACES/AgX + sRGB/PQ/HLG 出力
- 検証: CPU 参照実装とピクセル一致（許容誤差明記）、色変換は既知ベクタで単体検証

### Phase 2: ゼロコピー入力（項目 1 完成）
- dma-buf / Win32Shared / IOSurface import（ngpu 側に無ければ ngpu に追加）
- 検証: 実機で import → 合成、コピー回数 0 をプロファイラで確認。CI はモック import

### Phase 3: ジオメトリ（項目 4,5,6）
- GPU driven instancing + mesh shader culling、SDF テキスト/シェイプ、OIT（weighted blended から、必要なら per-pixel linked list）
- 検証: 10 万インスタンス、CPU 記録時間・draw 数を計測して基準値化

### Phase 4: ポスト（項目 12,14,15）
- ブルーム（dual filter）、ブラー群・歪み、3D LUT・カラーホイール・カーブ・HSL
- 検証: CPU 参照 or 既知画像との誤差、4K での GPU 時間計測

### Phase 5: ライティング/RT（項目 7,8,10,11）
- Visibility buffer、RT ソフトシャドウ、反射・屈折、SVGF/temporal accumulation
- 前提: ngpu DX12 ray_query クラッシュ真因確定（未解決、診断 PR #52 済み）
- 検証: WARP/Metal/lavapipe で同一シーン、ノイズ量・フレーム時間

### Phase 6: GI・DoF・アップスケール（項目 9,13,16）
- ハイブリッド GI、DoF/モーションブラー、TAA/FSR 移植
- 検証: 参照シーンで品質・性能の両方を数値化してから採用判定

## ngpu ギャップ（先に埋める順）

1. 外部メモリ/テクスチャ import（dma-buf 等）— Phase 2 の前提
2. DX12 ray_query AV 真因 — Phase 5 の前提
3. YUV サンプラ（YCbCr conversion）対応可否の確認。無ければシェーダ内手動変換で回避可能か判定
4. declare-miss 検出（validation 時のみ）— 合成 pass 増加に伴う事故防止
5. storage stride 計算の align 8 漏れ（contixion glyph で発覚）— 構造体レイアウト全般に効く

## CI

- 3OS: lavapipe（Linux コンテナ）/ WARP（Windows）/ Metal（macOS）、runner は全部 `*-latest`
- rust-cache 使わない（truncate 埋め込み事故の再発防止）。Cargo.lock gitignore、ngpu 常に最新
- fmt / clippy 厳格（ngpu 水準）/ test / docs。GPU テストは `EPHEKTA_REQUIRE_GPU=1` で skip 禁止
- ピクセルテストは CPU 参照と比較。GPU 無い環境では skip、CI では必須

## リスク

- Slang 最新追従で CI が外部要因で赤くなる（contixion で実績）。受け入れる方針は既決
- RT は WARP/Metal 実機差が大きい。Phase 5 は診断先行、推測修正禁止
- FSR 移植はライセンス確認が先。TAA 自前実装を代替に持つ
- 色変換の誤りは静かに全編を壊す。Phase 1 のベクタ検証を最優先に固める
- 性能基準は Phase ごとに数値で固定し、回帰を CI で検出する
