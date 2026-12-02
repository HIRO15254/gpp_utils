# 平滑化パイロット v1 の解析スクリプト

図の書式は同じフォルダの `gpp_style.py`（プロジェクト共通の書式モジュールの写し）に従う。
すべて標準ライブラリと matplotlib だけで動く。

| スクリプト | 入力 | 出力 |
|---|---|---|
| `eo_summary.py <export> <eo_base.json>` | `gpp export` の runs.tsv / traces.tsv（`../eo_flip_n500.toml` の結果） | EO の最終値・最適τ・最適τでの推移 |
| `analyze.py <agg> <eo_base.json> <out>` | `../aggregate.py` の final.csv / trace_mean.csv | summary.csv、response_*、improve_vs_level、theta_shift、process_best |
| `anytime.py <agg> <export> <out>` | 同上と EO の export | anytime_twohop（打ち切りステップ数ごとに最適パラメータを選んだ値） |
| `cv_table.py <agg> <eo_base.json>` | final.csv | 交差検証による比較表（Markdown） |
| `confirm.py <out> <agg> <results.jsonl>...` | `../sa_confirm_geometric*.toml` の results.jsonl | confirm_summary.csv、confirm_geometric、stun_scale |
| `fine.py <results.jsonl>...` | `../sa_confirm_fine_d*.toml` の results.jsonl | 細かい温度格子での平滑化なしと stun の比較（標準出力） |
| `cool.py <out> <results.jsonl>...` | `../sa_confirm_fine_d*.toml` と `../sa_cool_d*.toml` の results.jsonl | cool_summary.csv、cool_geometric（平滑化なし・stun・徐冷・全対一様の比較） |
