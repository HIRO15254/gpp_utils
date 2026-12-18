# 平滑化 本実験 v1 計画

2026-12-17 作成、2026-12-18 Hiroto 承認（「クラウドで、24時間以内で一番安く」）。計画書（Claude Doc）: https://claude.ai/artifact/KUpPPEnLnRkRwmNPDqoZEM

- 問題例: N=2000, D=40, グラフシード0 の random / geometric × Flip / Swap（4つ）。10^8 ステップ、実行シード0〜31。
- 平滑化（定温SA、`gpp-pilot`）: A softmin β=1,2,4,8,∞ / B twohop λ=0.05,0.1,0.2,0.3,0.5 / C refpull γ=0.003,0.01,0.02,0.03,0.05 は Θ*±0.25（0.05刻み11点）。
  D stun は s=g·Δ̄=0.03,0.05,0.07,0.09,0.12,0.15 で Θ*−0.6〜+0.1（15点）。Δ̄ は平滑化なしの Θ* での ⟨f(x_n)−f(x*)⟩（最終計測点、32実行平均）。
- Θ*（scale1e8_v1 の平滑化なし SA 10^8 最適値）: random 0.05（Flip・Swap）、geometric 1.10（Flip・Swap）。
- 段階1: 平滑化なしを Θ* で32実行×4（128ジョブ。既存結果とのビット一致確認と Δ̄）。段階2: 32,640ジョブ。
- 比較対象: 既存の平滑化なし SA（Flip・Swap）、EO Flip（補正済み、乗算型 α_m=0.3）、EO Swap（修正なし）の 10^8 結果。徐冷は入れない。

## 実行（AWS スポット）

```
python aws/launch.py price
python aws/launch.py start --bucket <bucket>
python aws/launch.py status --bucket <bucket>
python aws/launch.py fetch --bucket <bucket> E:\gpp_v1\smoothing_main_v1
```

インスタンスは `aws/instance_run.sh` で、src を S3 から取りビルド → 段階1 → `make_specs.py stage2` → 段階2 を回し、5分ごとに S3 へ同期、終わると自分で終了する。
中断されたら `start` をもう一度実行すると S3 の結果から再開する。
