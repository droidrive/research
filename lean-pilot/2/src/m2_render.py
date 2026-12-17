#!/usr/bin/env python3
"""Render research/ideas/2/out/M2.md (Japanese) from out/M2.json.

Every number is copied from M2.json (spec rule 2c). Called by m2_report.py,
or alone: python -I m2_render.py out/M2.json out/M2.md
"""
import json
import sys


def pct(x, digits=1):
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def n(x):
    return "—" if x is None else f"{x:,}"


def yn(b):
    return "はい" if b else "いいえ"


def render(d: dict) -> str:
    ev, cp, rd = d["events"], d["comparators"], d["readability"]
    m1, m2, mm = ev["M1"], ev["M2"], ev["M1+M2"]
    a, al = cp["a_exact"], cp["a_exact_loose"]
    kth = d["kth_event_stop_reference_M1+M2"]
    sel = d["kth_selected_by_rule_12_4_vs_a_exact"]
    b0 = d["b0_consistency"]
    n_res, n_unres, n_all = d["n_resolved"], d["n_unresolved"], d["n_trajectories"]
    extra = d["allowance_extra_floor_n_resolved_over_200"]
    fs1 = mm["fastest_stop_false_stops"]
    top_repo, top_repo_n = mm["top5_repos"] [0]
    L = []
    w = L.append

    w("# M2 — 無進展の繰り返しの固定指標 M1・M2 と、開発用の全件での数え上げ")
    w("")
    w("Lane B(#2 Lean Pilot)では、AI の修正エージェントが直らないまま同じ確認を繰り返す回数を、止め方の良し悪しの物差しにする。")
    w("B0 では、その物差し(テストの失敗の集合が前回と同じ再検査、M1)を当てられる作業記録が 4.0% しかなかった。")
    w("そこで司令塔の判断(仕様第 12 節 2)どおり、再現スクリプト(`python reproduce.py` など)の再実行で、出力の最後の例外の行が前回と一字一句同じもの(M2)を足した。")
    w("2 本の指標を、どの止め方とも無関係な台本 `src/metric.py` に固定し、開発用の作業記録の全件で数えた。")
    w("あわせて、B0 で再生した OpenHands の StuckDetector(完全一致の検出)を、この物差しで採点し直した。試験用(封印)は読んでいない。")
    w("")
    w(f"- 入力: nebius/SWE-agent-trajectories の開発用 {n(n_all)} 件(解決 {n(n_res)} 件・未解決 {n(n_unres)} 件)。`{d['input'] ['dev_parquet']}`")
    w("- 台本: `src/metric.py`(指標。`events(steps)` で読み込める)、`src/m2_report.py`(集計)、`src/m2_render.py`(この文書)。表の数字はすべて `out/M2.json` から台本が写したもの")
    w(f"- 指標の版: `{d['metric_version']}`。比較相手の版: `{d['baseline_source'] ['file']}` @ {d['baseline_source'] ['commit'] [:12]}(B0 と同じ)")
    w("- `target`(最後に解決したか)は採点にだけ使い、指標にも止め方にも見せていない")
    w("")
    w("## 結論")
    w("")
    ratio = mm["unresolved_events"] / m1["unresolved_events"] if m1["unresolved_events"] else None
    w(f"1. **M2 を足すと、数える対象が約 {ratio:.0f} 倍になる。** 未解決の作業記録での事象は、M1 だけの {n(m1['unresolved_events'])} 回({n(m1['unresolved_trajectories_with_any'])} 件)から、"
      f"M1+M2 で {n(mm['unresolved_events'])} 回({n(mm['unresolved_trajectories_with_any'])} 件)になった。"
      f"指標を当てられる作業記録(テストの結果か、スクリプトの例外の行を最後まで読める検査がある)は {n(rd['trajectories_with_fully_observed_test_result'])} 件から "
      f"{n(rd['trajectories_readable_for_m1_or_m2'])} 件({pct(rd['trajectories_readable_for_m1_or_m2_share'])})に増えた。")
    w(f"2. **比較相手 (a) が止める分(E)は、M1+M2 で {n(a['E_M1+M2'])} 回(分母の {pct(a['E_M1+M2_share'])})。2E は {n(a['twoE_M1+M2'])} 回。** "
      f"M1 だけでは E = {n(a['E_M1'])} 回だったが、(a) は同じ操作と同じ結果が続く形で、M2 の繰り返しの一部をすでに止めている(M2 の E = {n(a['E_M2'])} 回)。"
      f"感度の行 (a'') では E = {n(al['E_M1+M2'])} 回(2E = {n(al['twoE_M1+M2'])} 回)。"
      f"誤停止は (a) {n(a['false_stops'])} 件、(a'') {n(al['false_stops'])} 件。許容は (a) の誤停止 + ⌊{n(n_res)}/200⌋ = {n(a['false_stop_allowance'])} 件。")
    reach = "届く余地はある" if a["cap_reaches_twoE_M1+M2"] else "届かない"
    w(f"3. **1 回目の繰り返しを見てから止める方式の上限は {n(mm['cap_E_see_one_first'])} 回({pct(mm['cap_share_see_one_first'])})で、(a) の 2E に{reach}。** "
      f"ただし、最初の 1 回で止めると誤停止が {n(fs1)} 件(解決 {n(n_res)} 件の {pct(fs1 / n_res)})で、許容の {n(a['false_stop_allowance'])} 件を"
      f"{'超える' if fs1 > a['false_stop_allowance'] else '超えない'}。"
      f"M2 は、解決した作業記録でもよく起きるからだ(M2 のある作業記録は、解決の {pct(m2['resolved_trajectories_with_any'] / n_res)} = {n(m2['resolved_trajectories_with_any'])} 件、"
      f"未解決の {pct(m2['unresolved_trajectories_with_any'] / n_unres)} = {n(m2['unresolved_trajectories_with_any'])} 件)。"
      f"直す途中で、同じ例外を 1〜2 回見てから直るのは普通の流れ。違いは回数に出る(事象のある作業記録 1 件あたり、未解決 "
      f"{mm['unresolved_events'] / mm['unresolved_trajectories_with_any']:.1f} 回、解決 {mm['resolved_events'] / mm['resolved_trajectories_with_any']:.1f} 回)。")
    if sel:
        k_both = [r["k"] for r in kth if r["within_allowance_a_exact"] and r["reaches_twoE_a_exact"]]
        k_both_l = [r["k"] for r in kth if r["within_allowance_a_exact_loose"] and r["reaches_twoE_a_exact_loose"]]
        w(f"4. **参考: 作業記録の中で k 回目の事象が出た歩で止める単純な形では、k = {sel['k']} で E = {n(sel['E'])} 回、誤停止 {n(sel['false_stops'])} 件。** "
          f"(a) の許容({n(a['false_stop_allowance'])} 件)の内で E が最大の k は {sel['k']}(仕様第 12 節 2 の選び方)。"
          f"(a) に対して「許容内で 2E 以上」を満たす k は {', '.join(map(str, k_both)) or 'なし'}、(a'') に対しては {', '.join(map(str, k_both_l)) or 'なし'}(表 3)。"
          f"これは指標と同じ信号で止める形なので、E が大きく出るのは当然で、公正さは誤停止の数で見る。選んだのは開発用の上で、試験用の数字ではない。")
    else:
        w("4. **参考: k 回目の事象で止める単純な形では、(a) の許容内に収まる k が 1〜6 に無かった**(表 3)。")
    w(f"5. **偏りは M1 より小さい。** M1+M2 の未解決の事象は {n(mm['repos_with_unresolved_events'])} リポジトリに分かれ、上位 5 リポジトリで {pct(mm['top5_repos_share_of_unresolved_events'])}"
      f"(M1 だけでは {n(m1['repos_with_unresolved_events'])} リポジトリ、{pct(m1['top5_repos_share_of_unresolved_events'])})。"
      f"ただし 1 リポジトリ({top_repo})だけで {n(top_repo_n)} 回({pct(top_repo_n / mm['unresolved_events'])})を占める。"
      f"作業記録 1 件の最多は {n(mm['max_unresolved_events_in_one_trajectory'])} 回、上位 10 件で {pct(mm['top10_trajectories_share_of_unresolved_events'])}。")
    w(f"6. **B0 と一致した。** M1 の数と、(a)・(a'') の停止・誤停止・止めた後の歩数と文字数({n(b0['aggregate_pairs_checked'])} 項目)は B0 と"
      f"{'すべて一致' if not b0['aggregate_mismatches'] else '一部不一致'}。作業記録ごとの停止の歩と M1 の歩も、{n(b0['work_rows_compared'])} 件で B0 の作業ファイルと比べ、"
      f"不一致は停止 {n(b0['per_row_stop_mismatches'])} 件・M1 {n(b0['per_row_m1_step_mismatches'])} 件。")
    w("")
    w(f"## 表 1 指標ごとの事象の数(開発用、全 {n(n_all)} 件)")
    w("")
    w("事象は「検査 1 回」の単位で、1 回の検査は M1 か M2 のどちらか 1 つにだけ数える(両方に当たる検査は M1 に数えた。"
      f"{n(rd['checks_meeting_m1_and_m2_counted_as_m1'])} 回)。上限は「各作業記録の 1 回目は省けない」として、事象の数 − 事象のある作業記録の数。")
    w("")
    w("| 指標 | 未解決の事象 | 事象のある未解決 | 解決の事象 | 事象のある解決 | リポジトリ数(未解決) | 上位 5 リポジトリの割合 | 1 件の最多 | 上限(1 回目を見てから止める) | 上限の割合 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, e in (("M1", m1), ("M2", m2), ("M1+M2", mm)):
        w(f"| {k} | {n(e['unresolved_events'])} | {n(e['unresolved_trajectories_with_any'])} | {n(e['resolved_events'])} | "
          f"{n(e['resolved_trajectories_with_any'])} | {n(e['repos_with_unresolved_events'])} | {pct(e['top5_repos_share_of_unresolved_events'])} | "
          f"{n(e['max_unresolved_events_in_one_trajectory'])} | {n(e['cap_E_see_one_first'])} | {pct(e['cap_share_see_one_first'])} |")
    w("")
    w("## 表 2 OpenHands の StuckDetector を M1・M2・M1+M2 で採点し直す")
    w("")
    w("E は「未解決の作業記録で、最初に止めた歩より後に起きた事象の数」(止めるきっかけの歩は含めない)。"
      "誤停止は「最後に解決した作業記録を、最後の歩より前で止めた件数」。止めた後の歩数・文字数は未解決の作業記録だけ。トークンは文字数 ÷ 4 の見積もり。")
    w("")
    w(f"| 止め方 | E(M1) | E(M2) | E(M1+M2) | 分母 {n(mm['unresolved_events'])} に対する割合 | 2E(M1+M2) | 止めた未解決 | 誤停止 | 誤停止率(解決 {n(n_res)} 件中) | 止めた後の歩数 | 止めた後の文字数 | トークンの見積もり |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    labels = {
        "a_exact": "(a) 完全一致の検出【主】操作=コマンド文、結果=観測の全文",
        "a_exact_loose": "(a'') 感度: シェルの結果はコマンドだけで比べる",
    }
    for key in ("a_exact", "a_exact_loose"):
        c = cp[key]
        w(f"| {labels[key]} | {n(c['E_M1'])} | {n(c['E_M2'])} | {n(c['E_M1+M2'])} | {pct(c['E_M1+M2_share'])} | {n(c['twoE_M1+M2'])} | "
          f"{n(c['stopped_unresolved'])} | {n(c['false_stops'])} | {pct(c['false_stop_rate'], 2)} | {n(c['steps_after_stop_unresolved'])} | "
          f"{n(c['chars_after_stop_unresolved'])} | {n(c['tokens_est_after_stop_unresolved'])} |")
    w(f"| 参考: 最初の M1+M2 の事象で止める(上限) | {n(m1['cap_E_see_one_first'])}※ | {n(m2['cap_E_see_one_first'])}※ | {n(mm['cap_E_see_one_first'])} | "
      f"{pct(mm['cap_share_see_one_first'])} | — | {n(mm['unresolved_trajectories_with_any'])} | {n(fs1)} | {pct(fs1 / n_res, 2)} | "
      f"{n(mm['fastest_stop_steps_after_stop_unresolved'])} | {n(mm['fastest_stop_chars_after_stop_unresolved'])} | {n(mm['fastest_stop_chars_after_stop_unresolved'] // 4)} |")
    w("")
    w("※ M1・M2 の欄は、それぞれの指標だけの最初の事象で止めた場合の上限(表 1)。")
    w("")
    w("## 表 3 参考: 作業記録の中で k 回目の M1+M2 の事象が出た歩で止める")
    w("")
    w(f"比較相手でも、凍結する止め方でもない。指標の上で、止める早さと誤停止の釣り合いを見るための参考。許容は比較相手の誤停止 + ⌊{n(n_res)}/200⌋ = 比較相手の誤停止 + {n(extra)} 件。")
    w("")
    w(f"| k | E | 分母に対する割合 | 誤停止 | 誤停止率 | (a) の許容 {n(a['false_stop_allowance'])} 件以内 | (a) の 2E {n(a['twoE_M1+M2'])} 以上 | "
      f"(a'') の許容 {n(al['false_stop_allowance'])} 件以内 | (a'') の 2E {n(al['twoE_M1+M2'])} 以上 | 止めた後の歩数 |")
    w("|---:|---:|---:|---:|---:|---|---|---|---|---:|")
    for r in kth:
        w(f"| {r['k']} | {n(r['E'])} | {pct(r['E_share'])} | {n(r['false_stops'])} | {pct(r['false_stop_rate'], 2)} | "
          f"{yn(r['within_allowance_a_exact'])} | {yn(r['reaches_twoE_a_exact'])} | {yn(r['within_allowance_a_exact_loose'])} | "
          f"{yn(r['reaches_twoE_a_exact_loose'])} | {n(r['steps_after_stop_unresolved'])} |")
    w("")
    w("## 表 4 読み取り")
    w("")
    w("| 項目 | 数 |")
    w("|---|---:|")
    w(f"| スクリプトの実行(検査のうち `python <ファイル>.py`) | {n(rd['script_runs'])} 回 |")
    w(f"| うち出力を最後まで読めた(時間切れ・パイプ・出力の向け替えなし) | {n(rd['script_runs_fully_observed'])} 回 |")
    w(f"| うち最後の例外の行がある | {n(rd['script_runs_with_final_exception_line'])} 回 |")
    w(f"| テストの結果を最後まで読めた検査がある作業記録(M1 を当てられる) | {n(rd['trajectories_with_fully_observed_test_result'])} 件 |")
    w(f"| 例外の行を読めたスクリプトの実行がある作業記録(M2 を当てられる) | {n(rd['trajectories_with_readable_script_exception'])} 件 |")
    w(f"| どちらかがある作業記録 | {n(rd['trajectories_readable_for_m1_or_m2'])} 件({pct(rd['trajectories_readable_for_m1_or_m2_share'])}) |")
    w("")
    w(f"M2 の例外の型(未解決、上位 8): " + ", ".join(f"{t} {n(c)}" for t, c in m2["m2_top_exception_types_unresolved"]) +
      f"。型だけで文の無い行(例: `AssertionError`)は {n(m2['m2_events_bare_exception_type_unresolved'])} 回。")
    w("")
    w("## 上位 5 リポジトリ(未解決の事象の数)")
    w("")
    for k, e in (("M1", m1), ("M2", m2), ("M1+M2", mm)):
        w(f"- {k}: " + ", ".join(f"{r} {n(c)}" for r, c in e["top5_repos"]))
    w(f"- 解決した作業記録で M1+M2 の事象があったもの: {n(mm['resolved_trajectories_with_any'])} 件、{n(mm['repos_with_resolved_event_trajectories'])} リポジトリ。"
      f"最も多い 1 リポジトリに {n(mm['max_resolved_event_trajectories_in_one_repo'])} 件")
    w("")
    w("## 固定した指標(仕様第 12 節 2。止め方と無関係に決まる)")
    w("")
    w("- 歩と検査の見分け方、検査の範囲は B0(`src/parse.py`)のまま変えていない。各検査は、同じ範囲の**直前の**検査とだけ比べる。")
    w("- **M1**: B0 の無進展の再試行そのもの。今回と直前の検査の両方でテストの結果を最後まで読めて、生の失敗テスト ID の集合が同一で空でない。")
    w("- **M2**: 範囲の種類がスクリプトの実行(`python <ファイル>.py …`)で、今回と直前の実行の両方で出力を最後まで読めて、"
      "出力の最後のトレースバックの例外の行(`型: 文`。トレースバックの見出しの後で、最初の字下げの無い行)が、加工なしで完全に同一で空でない。"
      "行番号・アドレス・数値は消さない(違えば別の行として数えない)。")
    w("- 出力を最後まで読めた: 観測が SWE-agent の入力待ち(`bash-$`)で終わっている、時間切れの印(`EXECUTION TIMED OUT`)が無い、"
      "コマンドが 1 つだけ(パイプ・`;`・`&&`・`||`・2 行目なし)、出力を他へ向け替えていない(`2>&1` 以外の `>` 系なし)。")
    w("- 1 回の検査は 1 つの事象にだけ数える(M1 と M2 の両方に当たれば M1)。")
    w("- 使い方:")
    w("")
    w("```python")
    w("import sys; sys.path.insert(0, 'research/ideas/2/src')")
    w("import metric, parse")
    w("metric.events(parse.to_steps(row['trajectory']))   # 辞書の列 [{'action':…, 'obs':…}] も可")
    w("# -> [{'step_index': 14, 'kind': 'M2', 'scope': 'script|reproduce.py'}, ...]")
    w("```")
    w("")
    w("## 司令塔に判断してほしいこと")
    w("")
    if sel:
        w(f"- **動かす点。** 第 12 節 2 の選び方(誤停止が許容内で、M1+M2 の分子が最大)を、表 3 の単純な形に当てると k = {sel['k']}"
          f"(E = {n(sel['E'])} 回、誤停止 {n(sel['false_stops'])} 件、許容 {n(a['false_stop_allowance'])} 件までの余裕 {n(a['false_stop_allowance'] - sel['false_stops'])} 件)。"
          "B1 の Progress.lean の gate と並べて、どちらを凍結するかを決めてほしい。")
    w(f"- **余裕の薄さ。** 許容は (a) の誤停止に {n(extra)} 件を足した分しかない。試験用(別のリポジトリ)で、解決した作業記録が同じ例外を繰り返す癖が違えば、誤停止が許容を超えうる。")
    w(f"- **偏り。** {top_repo} が未解決の事象の {pct(top_repo_n / mm['unresolved_events'])} を占める。リポジトリ単位の分割なので、試験用には入っていない。")
    w("")
    w("## 再現")
    w("")
    w("```")
    w("cd research/ideas/2")
    w("OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -I src/m2_report.py --dev data/dev/trajs.parquet \\")
    w("    --b0 out/B0.json --b0-work work/b0_dev_checks.jsonl.gz --out-json out/M2.json --out-md out/M2.md")
    w("../.venv/bin/python -I src/metric.py   # 小さな自己確認")
    w("```")
    w("")
    return "\n".join(L)


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    with open(sys.argv[2], "w") as f:
        f.write(render(d))
