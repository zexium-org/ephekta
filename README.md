# ephekta

Zexium (Rust 動画編集) と ngpu の間の描画・合成・エフェクト層。

入力は「テクスチャ + 色メタデータ」、出力も同じ。合成はリニア作業空間
(`Rgba16Float`) で行い、最終段で ACES/AgX + sRGB/PQ/HLG へ変換する。

計画は [PLAN.md](PLAN.md)。Phase 0 (骨格・空フレーム) 実装済み。
