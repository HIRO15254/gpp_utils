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
| `compare.py <agg> <eo_base.json> <export> <out> [--cool <徐冷の agg> [<n>=<徐冷の agg> ...]]` | 本計算の final.csv / trace_mean.csv、EO の export。`--cool` を付けると `../sa_cool_n500.toml` の結果も比較に加える（`<n>=` は `max_steps` を n に書き換えた徐冷） | response_A〜D、process_best、anytime、compare_summary.csv（定温SA・平滑化A〜D・EO の比較）。`--cool` のときは各図に徐冷を重ね、response_cool と cv_cool.md も出力する |
| `illustrate.py <out>` | なし（模式図） | illust_A〜D、illust_cool（平滑化A〜Dと徐冷の図解） |

レポートでの呼び名: 平滑化A = `softmin`、平滑化B = `twohop`、平滑化C = `refpull`、平滑化D = `stun`、徐冷 = `cool`、全対一様の平滑化 = `uniform`。

打ち切りステップ数ごとの徐冷は、`../sa_cool_n500.toml` の `max_steps` を 1000、3000、10000、30000、100000、300000 に書き換えた仕様をそれぞれ計算し、`../aggregate.py` で集計して `compare.py` の `--cool <徐冷の agg>` の後ろに `<n>=<agg>` として渡す。

Notion のレポートの図は、`compare.py` を `--cool` なしで実行したもの（徐冷を含まない比較）である。
