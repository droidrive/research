#!/usr/bin/env python3
"""Render research/ideas/2/out/B0.md (Japanese) from out/B0.json.

Every number in the tables comes from B0.json (spec rule 2c: copy numbers
from script output, never type them by hand).

Usage: python -I b0_report.py out/B0.json out/B0.md
"""
import json
import sys


def pct(x, digits=1):
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def n(x):
    return "—" if x is None else f"{x:,}"


def main(src, dst):
    d = json.load(open(src))
    cov, opp, ctl, ver = d["coverage"], d["opportunity"], d["controllers"], d["verdict_b_vs_a"]
    a, b = ctl["a_exact"], ctl["b_zero_budget"]
    va = ver["a_exact"]
    labels = {
        "a_exact": "(a) 完全一致の検出【主】操作=コマンド文、結果=観測の全文",
        "a_exact_thought": "(a') 同上で、思考文の一致も要求(OpenHands の CmdRunAction の等号どおり)",
        "a_exact_loose": "(a'') 同上で、シェルの結果はコマンドだけで比べる(終了コードが記録に無いため)",
        "b_zero_budget": "(b) 枠 0 の最速停止(最初の無進展の再試行で止める)",
    }
    rows = []
    for k in ("a_exact", "a_exact_thought", "a_exact_loose", "b_zero_budget"):
        c = ctl[k]
        rows.append(
            f"| {labels[k]} | {n(c['E_saved_npr_unresolved'])} | {pct(c['E_share_of_denominator'])} | "
            f"{n(c['stopped_unresolved'])} | {n(c['false_stops'])} | {pct(c['false_stop_rate'], 2)} | "
            f"{100 * c['success_rate_drop_all_trajectories']:.2f} pt | {n(c['steps_after_stop_unresolved'])} |"
        )
    vrows = []
    for k in ("a_exact", "a_exact_thought", "a_exact_loose"):
        v = ver[k]
        reach = "届く" if v["b_reaches_2E"] else ("E=0 のため倍率なし" if v["b_reaches_2E"] is None else "届かない")
        vrows.append(
            f"| {labels[k].split('】')[0].split(' ')[0]} | {n(v['E_a'])} | {n(2 * v['E_a'])} | {n(v['E_b'])} | {reach} | "
            f"{v['ratio_b_over_a'] if v['ratio_b_over_a'] is not None else '—'} | "
            f"{v['false_stops_a']} → {v['false_stops_b']}(純増 {v['net_false_stop_increase_b_minus_a']:+d}) | "
            f"{v['allowance_floor_n_resolved_over_200']} | {'内' if v['b_within_allowance'] else '外'} |"
        )
    upper = 1 - opp["unresolved_with_npr"] / opp["npr_total_unresolved_denominator"] if opp["npr_total_unresolved_denominator"] else None
    reasons_a = ", ".join(f"{k} {n(v)}" for k, v in sorted(a["stop_reasons"].items(), key=lambda kv: -kv[1]))
    src_info = d["baseline_source"]
    reach_main = "届いた" if va["b_reaches_2E"] else ("判定なし(E=0)" if va["b_reaches_2E"] is None else "届かなかった")

    md = f"""# B0 — 無進展の再試行を数える道具と、二つの止め方の再生(開発用)

Lane B(#2 Lean Pilot)の最初の段。AI の修正エージェントが、直らないまま同じテストを何度も流し直す「無進展の再試行」を、
作業記録から数える道具を作り、既存の止め方(OpenHands の完全一致の検出)と、我々の判定の最も速い形(枠 0)を、
開発用の作業記録 {n(d['n_trajectories'])} 件の頭から再生して比べた。試験用(封印)は読んでいない。

- 入力: nebius/SWE-agent-trajectories の開発用({n(d['n_trajectories'])} 件、解決 {n(d['n_resolved'])} 件・未解決 {n(d['n_unresolved'])} 件、{n(opp['repos_in_input'])} リポジトリ)
- 台本: `src/parse.py`(この表の数字はすべて `out/B0.json` から `src/b0_report.py` が写したもの)
- 比較相手の版: `{src_info['file']}` @ {src_info['commit']}({src_info['note']})
- `target`(最後に解決したか)は採点にだけ使い、止め方には見せていない

## 結論

1. **(b) 枠 0 の最速停止は、完全一致の検出 (a) の 2E に{reach_main}。** 止めた無進展の再試行は (a) {n(va['E_a'])} 回に対し (b) {n(va['E_b'])} 回(2E = {n(2 * va['E_a'])})。
   誤停止は (a) {va['false_stops_a']} 件 → (b) {va['false_stops_b']} 件で、純増は {va['net_false_stop_increase_b_minus_a']:+d} 件(許容は ⌊{n(d['n_resolved'])}/200⌋ = {va['allowance_floor_n_resolved_over_200']} 件)。
   (a) の作り方を 3 通りに変えても結論は同じ(下の表 2)。第 11 節 2 の関門(枠 0 でも 2E に届かなければ枠を振る探索を打ち切る)は通過で、B1 に進める。
2. **ただし、この資料では機会が薄い。** テストの結果(失敗したテストの ID)まで読める検査を含む作業記録は {pct(cov['fully_observed_test_outcome_share'])}({n(cov['fully_observed_test_outcome'])} 件)。
   このエージェントは pytest より `python reproduce.py` を多く使う(検査の種類は表 3)。無進展の再試行は、未解決 {n(d['n_unresolved'])} 件のうち {n(opp['unresolved_with_npr'])} 件に計 {n(opp['npr_total_unresolved_denominator'])} 回だけで、
   {n(opp['repos_with_unresolved_npr'])} リポジトリに偏る(上位 5 リポジトリで {pct(opp['top5_repos_share_of_unresolved_npr'])})。第 4.4 節 B0 の線(網羅率 30%)は、テストの検査では下回る。
   リポジトリ単位で分けた試験用では、(a) の E が数回になる見込みで、倍率は不安定になる。
3. **止める対象が違う。** (a) は、構文エラーで弾かれた edit の繰り返しなどで未解決 {n(a['stopped_unresolved'])} 件を止め、止めた後に残っていた歩は {n(a['steps_after_stop_unresolved'])} 歩。
   (b) は未解決 {n(b['stopped_unresolved'])} 件・{n(b['steps_after_stop_unresolved'])} 歩。固定の指標(同じテストの失敗の繰り返し)は (a) が止める無駄の多くを数えない。
   最終の表では、無進展の再試行の数と並べて、止めた後の歩数(と文字数)と誤停止も載せないと、読み手が (a) を過小に見る。
4. **issue の目標「無進展の再試行 80% 減」は、1 回目の無進展を見てから止める方式では届かない。** 各作業記録の 1 回目は省けないため、
   省ける上限は 1 − {n(opp['unresolved_with_npr'])}/{n(opp['npr_total_unresolved_denominator'])} = {pct(upper)}。(b) はこの上限そのもの({pct(b['E_share_of_denominator'])})。

## 表 1 止め方ごとの結果(開発用、全 {n(d['n_trajectories'])} 件)

E は「未解決の作業記録で、最初に止めた歩より後に起きた無進展の再試行の数」(止めるきっかけになった検査は含めない)。
誤停止は「最後に解決した作業記録を、最後の歩より前で止めた件数」。全件での成功率の低下は、誤停止 ÷ 全件。

| 止め方 | E(止めた無進展の再試行) | 分母 {n(opp['npr_total_unresolved_denominator'])} 回に対する割合 | 止めた未解決 | 誤停止 | 誤停止率(解決 {n(d['n_resolved'])} 件中) | 全件での成功率の低下 | 止めた後の歩数(未解決) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

(a) が止めた理由の内訳: {reasons_a}。

## 表 2 2E の判定(第 11 節 2)

| 比較相手 | E_a | 2E_a | E_b | (b) は 2E に | 倍率 E_b/E_a | 誤停止 (a) → (b) | 許容 ⌊n/200⌋ | 許容内か |
|---|---:|---:|---:|---|---:|---|---:|---|
{chr(10).join(vrows)}

## 表 3 読み取りの網羅率と機会

| 項目 | 件数 | 全件に対する割合 |
|---|---:|---:|
| 検査(テストかスクリプトの実行)が 1 つ以上ある作業記録 | {n(cov['any_check'])} | {pct(cov['any_check_share'])} |
| テストの検査(pytest・unittest など、またはテストの結果を出したスクリプト)がある | {n(cov['test_check'])} | {pct(cov['test_check_share'])} |
| テストの結果を最後まで読めた検査がある | {n(cov['fully_observed_test_outcome'])} | {pct(cov['fully_observed_test_outcome_share'])} |
| 失敗 ID が空でない、最後まで読めた検査がある | {n(cov['fully_observed_nonempty_failing_set'])} | {pct(cov['fully_observed_nonempty_failing_set_share'])} |

- 検査の種類(回数): {", ".join(f"{k} {n(v)}" for k, v in d['check_kinds'].items())}
- 結果の読み取り(回数): {", ".join(f"{k} {n(v)}" for k, v in d['check_outcomes'].items())}
- 同じ範囲の検査が 3 回以上ある未解決の作業記録: {n(opp['unresolved_with_3plus_checks_one_scope'])} 件(テストの結果を読めた検査に限ると {n(opp['unresolved_with_3plus_fully_observed_test_checks_one_scope'])} 件)
- 無進展の再試行: 未解決 {n(opp['npr_total_unresolved_denominator'])} 回({n(opp['unresolved_with_npr'])} 件)、解決 {n(opp['npr_total_resolved'])} 回({n(opp['resolved_with_npr'])} 件)
- 解決した作業記録で無進展があった {n(opp['resolved_with_npr'])} 件(= (b) の誤停止)は {n(opp['repos_with_resolved_npr_trajectories'])} リポジトリに分かれ、最も多い 1 リポジトリに {n(opp['max_resolved_npr_trajectories_in_one_repo'])} 件が集まる
- 参考(指標の外): 同じスクリプトを流し直して、正規化した例外(型+数値を消した文)が前回と同じだった回数は、未解決で {n(opp['supplementary_script_signature_repeats_unresolved_not_in_metric'])} 回。
  第 11 節 6 により、例外文だけの一致は数えない。機会の大半はここにあるが、指標を変える話なので、この段では触れていない。

## 固定した指標(第 11 節 6。止め方と無関係に決まる)

- 検査: `pytest` / `python -m pytest` / `unittest` / `nose` / `tox` / Django の `runtests.py`・`manage.py test` / `setup.py test` / `make test`、
  それに `python <ファイル>.py`(reproduce.py など)。範囲は、実行の種類+対象(パス、`-k`・`-m`・`--deselect`・`--ignore`)。`-v` などの表示の旗、リダイレクト、パイプ先は範囲に入れない。
- 失敗 ID: pytest の `FAILED`・`ERROR` のノード ID(短い要約の欄。無ければ詳細表示の行、それも無ければ FAILURES/ERRORS 欄の見出し)、unittest の `FAIL:`・`ERROR:` の ID。
- 最後まで読めた: 最終の結果行(pytest の `== … in 0.12s ==`、unittest の `Ran N tests` と `OK`/`FAILED (…)`)があり、読めた ID の数が結果行の failed・error の数と一致する。
  時間切れ、パイプで切れた出力、使い方の誤りは「読めていない」。
- 無進展の再試行: 同じ範囲の直前の検査と今回の検査が両方とも最後まで読めていて、失敗 ID の集合が同一で空でない再検査。
  スクリプトの例外の型と文は別の欄(`script_sig`)に残すが、指標には使わない。

## 完全一致の検出の移植(OpenHands V0 の StuckDetector)

- 取得: `raw.githubusercontent.com/OpenHands/OpenHands/{src_info['commit']}/openhands/controller/stuck.py`(SHA-256 `f4f8ca95cd1fa4f9696f04b1deed6c29911c0b168107175236bb98e802373e54`)。
  OpenHands は旧 All-Hands-AI/OpenHands。V0 の制御は 180a35f(2026-04-24)で削除されたので、削除直前の版を固定した。写しは `work/ref/openhands-18365e0/`。
- 移した規則(頭からの全履歴を見る headless の動き): ①同じ操作と同じ結果が 4 回続く、②同じ操作が 3 回続き結果がすべてエラー、④2 つの操作と結果の組が 3 回交互に続く(6 歩)。
  ③独り言(観測なしの発言が 3 回)と⑤文脈あふれの繰り返しは、SWE-agent の記録では起こり得ない(毎回観測が返り、要約の出来事が無い)。
- 置き換え: 操作=SWE-agent の 1 歩のコマンド文。SWE-agent の `edit` は OpenHands の `edit_file_by_replace` に当たるので、同じ扱い(先頭 3 行で比べ、2 行以下は不一致、思考文は見ない)。
  エラーの結果(ErrorObservation に当たるもの)は、SWE-agent の道具自身のエラー: 構文エラーで弾かれた edit、`Usage:`、`Error:`、`EXECUTION FAILED OR COMMAND MALFORMED`、`No file open`。
  シェルのコマンドが失敗して出すトレースバックは、OpenHands でも普通の出力(CmdOutputObservation)なので、エラーに数えない。
- 主の作り方 (a) を「操作=コマンド文、結果=観測の全文」にした理由: OpenHands はシェルの結果を「コマンド+終了コード」で比べるが、SWE-agent の記録には終了コードが無い。全文の一致は、終了コードの一致の代わりとして最も近い。
  思考文まで一致を求める (a') は、自由文の思考が毎回少しずつ違うために比較相手を不当に弱くする。結果を見ない (a'') は「同じ結果」を見ていない。3 通りとも表 2 に載せた。

## 司令塔に判断してほしいこと

- **機会を広げるか。** 第 11 節 2 は「機会が乏しければ、規則を緩める前に取得の範囲を広げる(リポジトリ単位の分割は保ち、S+2:00 までに対象を固定)」。
  候補は (1) 同じ資料の残り 9 個の parquet(`src/split.py --prior-split` で既存の側を固定)、(2) 第 4.4 節の OpenHands の作業記録(nebius/SWE-rebench-openhands-trajectories。pytest を流す回数が多い見込みだが、未確認)。
  この台本は約 20 秒で開発用 1 万件を処理するので、資料を足しても計算は問題にならない。
- **B1 への申し送り。** Progress.lean の `gate` は、枠 0 だと「失敗の集合が真に縮まない再検査」(新しい失敗が増えた場合を含む)でも止まるので、(b) より早く止まりうる。
  その分 E は {pct(upper)} の上限を超えうるが、誤停止も増えうる。B1 で両方を測る。
- **最終の表の列。** 結論 3 のとおり、無進展の再試行の数だけでは (a) が過小に見える。止めた後の歩数・文字数と誤停止を並べることを勧める。

## 再現

```
cd research/ideas/2
OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -I src/parse.py --dev data/dev/trajs.parquet \\
    --out-json out/B0.json --work work/b0_dev_checks.jsonl.gz
../.venv/bin/python -I src/b0_report.py out/B0.json out/B0.md
```

- `work/b0_dev_checks.jsonl.gz`: 作業記録ごとの検査(範囲・失敗 ID・無進展の印)と、各止め方の停止の歩。B1 はこれを読めば読み取りをやり直さなくてよい(`target_scoring_only` は採点専用)。
- 同じ入力で 2 回流し、`out/B0.json` と作業ファイルが一致することを確かめた。
"""
    open(dst, "w").write(md)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
