#!/usr/bin/env python3
"""Lane B2: write out/OH_READER.md from out/OH_READER.json (src/validate_oh.py), the part-1 dev
reference files (research/ideas/2/out/GATE.json, M2.json, B0.json; read only) and the hand
spot-check verdicts (work/b2-ohparse/spot10_verdicts.json). Every number in the tables is copied
from those files by this script.

Usage (from research/ideas/2b):
  ../.venv/bin/python -B -I src/oh_reader_md.py --json out/OH_READER.json \
      --verdicts work/b2-ohparse/spot10_verdicts.json --out out/OH_READER.md
"""
from __future__ import annotations

import argparse
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
PART1_OUT = os.path.normpath(os.path.join(_HERE, "..", "..", "2", "out"))


def f(x) -> str:
    return f"{x:,}" if isinstance(x, int) else ("—" if x is None else str(x))


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def per(a, b) -> str:
    return "—" if not b else f"{a / b:.3f}"


ROW_JA = {
    "no_control": "制御なし",
    "stuck_a": "StuckDetector (a)(凍結した移植・主の形)",
    "stuck_a_loose": "StuckDetector (a'')(シェルの結果をコマンドだけで比べる)",
    "step_cap": "歩数の上限(歩 42 の後。第 1 部の開発用の値のまま)",
    "ident_k2_job_raw": "主 `ident_k2_job_raw`(凍結)",
    "gate_k6_job_raw": "副 `gate_k6_job_raw`(凍結)",
}


def render(d: dict, verdicts: dict) -> str:
    F, K = d["modes"] ["footer"], d["modes"] ["keep"]
    g1 = json.load(open(os.path.join(PART1_OUT, "GATE.json")))["table"]
    m2 = json.load(open(os.path.join(PART1_OUT, "M2.json")))
    b0 = json.load(open(os.path.join(PART1_OUT, "B0.json")))
    L = []
    L.append("# OH_READER — OpenHands の作業記録を、第 1 部の凍結した読み取りと同じ形に直す(OH-dev での確かめ)")
    L.append("")
    L.append("AI の修正エージェントが、直らないまま同じテストや再現スクリプトを何度も実行し続けるのを止める制御(#2 Lean Pilot)を、"
             "第 1 部では SWE-agent の作業記録で作って凍結した。第 2 部では、別のエージェント OpenHands の作業記録(T3)でも試す。"
             "そのために、OpenHands の作業記録 1 件を、凍結した読み取り `../2/src/parse.py` が SWE-agent に対して作るのと同じ「歩」"
             "(操作の文と観測の文)に直す台本 `src/parse_oh.py` を作り、読み取りの形式合わせ用の OH-dev で、凍結した指標"
             "(M1・M2)・凍結した gate・StuckDetector の移植を、1 行も変えずに最後まで流した。封印した T3 は読んでいない。"
             "しきい値と設定は動かしていない(OH-dev は設定を選ぶのに使わない)。")
    L.append("")
    inp = d["input"]
    L.append(f"- 入力: `{inp['parquet']}`({f(inp['rows_read'])} 件、SHA-256 `{inp['sha256'] [:16]}…`)。"
             f"解決 {f(F['n_resolved'])} 件・未解決 {f(F['n_unresolved'])} 件。")
    L.append(f"- 版: 読み取り `{d['adapter_version']}`、指標 `{d['metric_version']}`、gate `{d['gate_version']}`・`{d['ident_version']}`。"
             f"数字はすべて `out/OH_READER.json`(台本 `src/validate_oh.py`)から、この台本 `src/oh_reader_md.py` が写した。")
    L.append("- 読み方は 2 通りを同じ全件で並べた。**既定 `footer`**(流す前に決めた): コマンドの頭の `cd <dir> &&` を、SWE-agent が"
             "末尾に出す作業場所の表示へ移す。**厳しい読み方 `keep`**: コマンドをそのまま読む(`cd X && python s.py` は 2 つの"
             "コマンドなので、凍結した M2 の「1 つのコマンド」の条件で、スクリプトの結果がほとんど完全にならない)。")
    L.append("")
    L.append("## 1. 形式合わせの対応(OpenHands → 凍結した読み取りが読む SWE-agent の形)")
    L.append("")
    L.append("| OpenHands | 直した形 | 凍結した側で効く所 |")
    L.append("|---|---|---|")
    L.append("| 道具の呼び出し 1 回 + 同じ `tool_call_id` の返事 | 1 歩(操作の文 + 観測の文) | `parse.Step` |")
    L.append("| 呼び出しの無い発言 + 直後の user の文 | 操作なしの 1 歩 | SWE-agent の操作なしの発言と同じ |")
    L.append("| `execute_bash` のコマンド | コマンドの文(`footer` では頭の `cd <dir> &&` を外す) | 検査の見分け・範囲・M2 の 1 コマンドの条件 |")
    L.append("| `[Command finished with exit code N]`(最後の行) | 観測の末尾に `bash-$` | M2 の「コマンドが返った」 |")
    L.append("| `[Current working directory: D]` | 観測の末尾に `(Current directory: D)` | 範囲の正規化に使う作業場所 |")
    L.append("| `no new output after` / `timed out after` | `EXECUTION TIMED OUT` | M2 の時間切れの除外 |")
    L.append("| 編集器の view / create | `open …` / `create …`(1 行の JSON) | 検査に数えない(SWE-agent の道具の命令) |")
    L.append("| 編集器の str_replace など | 3 行の `edit …` | StuckDetector の移植で呼び出し全体の一致 |")
    L.append("| `finish` | `submit …`(観測なし) | 最後の歩 |")
    L.append("| `think`・`task_tracker` | 道具名 + 区切り記号を逃がした 1 行の JSON | 検査に数えない |")
    L.append("| `ERROR:` で始まり終了コードの無い返事 | 頭に `Error: ` | StuckDetector の「道具の誤り」 |")
    L.append("")
    L.append("## 2. 読み取れた割合(網羅率)")
    L.append("")
    n = F["n_trajectories"]
    L.append(f"作業記録 {f(n)} 件のうち、各条件を満たす作業記録の数と割合。参考に、第 1 部の SWE-agent の開発用({f(b0['n_trajectories'])} 件)の値も並べた。")
    L.append("")
    L.append("| 条件 | `footer`(既定) | `keep`(厳しい) | 第 1 部 SWE-agent 開発用 |")
    L.append("|---|---:|---:|---:|")
    cF, cK, sF, sK = F["coverage_trajectories"], K["coverage_trajectories"], F["coverage_share"], K["coverage_share"]
    rd = m2["readability"]
    L.append(f"| 検査(テストかスクリプトの実行)が 1 回以上 | {f(cF['any_check'])}({pct(sF['any_check'])}) | {f(cK['any_check'])}({pct(sK['any_check'])}) | {f(b0['coverage'] ['any_check'])}({pct(b0['coverage'] ['any_check_share'])}) |")
    L.append(f"| テストの実行が 1 回以上 | {f(cF['test_check'])}({pct(sF['test_check'])}) | {f(cK['test_check'])}({pct(sK['test_check'])}) | {f(b0['coverage'] ['test_check'])}({pct(b0['coverage'] ['test_check_share'])}) |")
    L.append(f"| 完全なテスト結果(失敗 ID の数が最後の行の数と一致)が 1 回以上 | {f(cF['test_complete'])}({pct(sF['test_complete'])}) | {f(cK['test_complete'])}({pct(sK['test_complete'])}) | {f(b0['coverage'] ['fully_observed_test_outcome'])}({pct(b0['coverage'] ['fully_observed_test_outcome_share'])}) |")
    L.append(f"| うち失敗が 1 件以上の完全なテスト結果が 1 回以上 | {f(cF['test_complete_nonempty'])}({pct(sF['test_complete_nonempty'])}) | {f(cK['test_complete_nonempty'])}({pct(sK['test_complete_nonempty'])}) | {f(b0['coverage'] ['fully_observed_nonempty_failing_set'])}({pct(b0['coverage'] ['fully_observed_nonempty_failing_set_share'])}) |")
    L.append(f"| 完全なスクリプトの結果(返った・1 コマンド・出力を捨てない)が 1 回以上 | {f(cF['script_complete'])}({pct(sF['script_complete'])}) | {f(cK['script_complete'])}({pct(sK['script_complete'])}) | — |")
    L.append(f"| M1 か M2 を判定できる結果が 1 回以上 | {f(cF['any_complete_result'])}({pct(sF['any_complete_result'])}) | {f(cK['any_complete_result'])}({pct(sK['any_complete_result'])}) | {f(rd['trajectories_readable_for_m1_or_m2'])}({pct(rd['trajectories_readable_for_m1_or_m2_share'])}) |")
    L.append("")
    tF, tK = F["check_totals"], K["check_totals"]
    L.append(f"- 検査の回数({'`footer`'}): 全 {f(tF['n_checks'])} 回(テスト {f(tF['n_test_checks'])}・スクリプト {f(tF['n_script_checks'])})。"
             f"完全なテスト結果 {f(tF['test_complete'])} 回(失敗 1 件以上 {f(tF['test_complete_nonempty'])} 回)、"
             f"完全なスクリプトの結果 {f(tF['script_complete'])} 回(最後に例外の行があるもの {f(tF['script_complete_with_line'])} 回)。"
             f"`keep` では完全なスクリプトの結果 {f(tK['script_complete'])} 回。")
    L.append(f"- 第 1 部の SWE-agent 開発用: スクリプトの実行 {f(rd['script_runs'])} 回のうち完全 {f(rd['script_runs_fully_observed'])} 回、"
             f"最後に例外の行があるもの {f(rd['script_runs_with_final_exception_line'])} 回。")
    L.append("")
    L.append("## 3. M1・M2 の回数(凍結した指標のまま)")
    L.append("")
    L.append("**M1** = 同じ範囲のテストの再実行で、失敗したテスト ID の集合が前回と同じで空でないもの。**M2** = 同じ範囲の再現スクリプトの再実行で、"
             "最後の例外の行が加工なしで前回と同じで空でないもの。")
    L.append("")
    L.append("| | `footer` 未解決 | `footer` 解決 | `keep` 未解決 | `keep` 解決 | 第 1 部 SWE-agent 開発用 未解決 | 第 1 部 解決 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    eF, eK = F["events"], K["events"]
    m2e = m2["events"]
    L.append(f"| M1 の回数 | {f(eF.get('M1_unresolved', 0))} | {f(eF.get('M1_resolved', 0))} | {f(eK.get('M1_unresolved', 0))} | {f(eK.get('M1_resolved', 0))} | {f(m2e['M1'] ['unresolved_events'])} | {f(m2e['M1'] ['resolved_events'])} |")
    L.append(f"| M2 の回数 | {f(eF.get('M2_unresolved', 0))} | {f(eF.get('M2_resolved', 0))} | {f(eK.get('M2_unresolved', 0))} | {f(eK.get('M2_resolved', 0))} | {f(m2e['M2'] ['unresolved_events'])} | {f(m2e['M2'] ['resolved_events'])} |")
    L.append(f"| M1 か M2 が 1 回以上ある作業記録 | {f(eF.get('traj_with_event_unresolved', 0))} | {f(eF.get('traj_with_event_resolved', 0))} | {f(eK.get('traj_with_event_unresolved', 0))} | {f(eK.get('traj_with_event_resolved', 0))} | — | — |")
    L.append(f"| 作業記録 1 件あたりの M1+M2 | {per(eF.get('M1_unresolved', 0) + eF.get('M2_unresolved', 0), F['n_unresolved'])} | {per(eF.get('M1_resolved', 0) + eF.get('M2_resolved', 0), F['n_resolved'])} | {per(eK.get('M1_unresolved', 0) + eK.get('M2_unresolved', 0), K['n_unresolved'])} | {per(eK.get('M1_resolved', 0) + eK.get('M2_resolved', 0), K['n_resolved'])} | {per(m2e['M1'] ['unresolved_events'] + m2e['M2'] ['unresolved_events'], g1['n_unresolved'])} | {per(m2e['M1'] ['resolved_events'] + m2e['M2'] ['resolved_events'], g1['n_resolved'])} |")
    L.append("")
    L.append("## 4. 凍結した制御を最後まで流した結果(OH-dev。設定は選ばない)")
    L.append("")
    L.append("読み取りから採点まで、第 1 部と同じ関数(`gate.analyse_steps`、`gate.score`)を通した。表の主・副の行は Python の制御(`gate.GateState`)の判断で、"
             "試験で判断する Lean との一致は、すぐ下の確かめで全件を見た(第 1 部の開発用と試験用でも不一致 0)。**この表は形式合わせが最後まで通ることの確認で、試験の結果ではない。**")
    L.append("")
    lk = d.get("_lean_check")
    if lk:
        pr, se = lk["lean"] ["ident_k2_job_raw"], lk["lean"] ["gate_k6_job_raw"]
        dv = lk["install_path_vs_direct_path_differing_trajectories"]
        L.append(f"- 試験の経路の確かめ(`src/lean_check_oh.py`、`{lk['_path']}`): `parse_oh.install()` の後で、凍結した `replay.replay_row`(試験で使う関数)に "
                 f"OH-dev の {f(lk['rows'])} 件を通し、Lean(`lean/Gate.lean`)に判断させた。主: Lean の判断 {f(pr['calls'])} 回、Python との不一致 {f(pr['mismatches'])} 回・"
                 f"違った作業記録 {f(pr['trajectories_differing'])} 件・読めない行 {f(pr['n_problems'])}、判断したのは `{pr['decided_by']}`。"
                 f"副: Lean の判断 {f(se['calls'])} 回、不一致 {f(se['mismatches'])} 回・違った作業記録 {f(se['trajectories_differing'])} 件・読めない行 {f(se['n_problems'])}。"
                 f"`install()` の経路と、上の表の直接の経路で、停止や M1/M2 が違った作業記録: {json.dumps(dv, ensure_ascii=False)}。")
        L.append("")
    for label, M in (("`footer`(既定)", F), ("`keep`(厳しい)", K)):
        T = M["table"]
        den = T["denominator_unresolved_events"]
        L.append(f"**{label}**: 解決 {f(T['n_resolved'])} 件・未解決 {f(T['n_unresolved'])} 件。分母(未解決の中の全件)M1 {f(den['M1'])}・M2 {f(den['M2'])}・M1+M2 {f(den['M1+M2'])}。"
                 f"誤停止の許容(第 1 部と同じ式: (a) の誤停止 + ⌊解決件数/200⌋)= {f(M['allowance_false_stops_reference'])} 件。")
        L.append("")
        L.append("| 止め方 | E(M1) | E(M2) | E(M1+M2)(割合) | 誤停止(率) | 止めた後の歩数(未解決) | トークンの見積もり | 方針変更の知らせ(解決の作業記録) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for nm in d["names"]:
            r = T["rows"] [nm]
            L.append(f"| {ROW_JA.get(nm, nm)} | {f(r['E_M1'])} | {f(r['E_M2'])} | {f(r['E_M1+M2'])}({pct(r['E_M1+M2_share'])}) | "
                     f"{f(r['false_stops'])}({pct(r['false_stop_rate'])}) | {f(r['steps_after_stop_unresolved'])} | "
                     f"{f(r['tokens_est_after_stop_unresolved'])} | {f(r['changeplan_resolved_trajectories'])} |")
        L.append("")
    L.append("- **E** = 未解決の作業記録で、最初に止めた歩より後に起きた M1・M2 の回数。**誤停止** = 解決した作業記録を最後の歩より前で止めた件数。")
    L.append(f"- StuckDetector (a) が止めた理由(`footer`): {json.dumps(F['stuck_a_reasons'], ensure_ascii=False)}。")
    L.append("")
    L.append("## 5. OpenHands 自身の StuckDetector が止めた作業記録")
    L.append("")
    ag = F["openhands_own_stuck_runs"]
    cf = ag["counterfactual_last_obs_diagnostic_only"]
    L.append(f"収集のときに OpenHands 自身の StuckDetector が止めた作業記録(`exit_status` が AgentStuckInLoopError)は {f(ag['n'])} 件。"
             f"凍結した移植 (a) がこの中で止めたのは {f(ag['stuck_a'] ['fired'])} 件、(a'') は {f(ag['stuck_a_loose'] ['fired'])} 件。")
    L.append("")
    L.append(f"- 理由: この資料の作業記録は「最後の LLM 呼び出しへの入力 + その出力」なので、最後の道具の呼び出しには返事(観測)が無い。"
             f"OpenHands の検出器は、その最後の観測を見て止めている。移植は観測のある歩しか比べないので、4 回目の繰り返しが見えない。")
    L.append(f"- 診断(表には使わない): 最後の歩に、同じ操作の直前の観測を仮に入れると、(a) は {f(cf['a_fires'])} 件で止まり、"
             f"そのうち最後の歩で止まるのは {f(cf['a_fires_at_last_step'])} 件、(a'') は {f(cf['loose_fires'])} 件。"
             f"最後の操作が直前の操作と同じ文だったのは {f(cf['last_action_repeats_previous'])} 件。理由の内訳 {json.dumps(cf['a_reasons'], ensure_ascii=False)}。"
             f"操作の文の直し方が、OpenHands 自身の比べ方と食い違っていないかの確かめ。")
    L.append("")
    L.append("## 6. 読み取りの内訳(`footer`)")
    L.append("")
    dg = F["reader_diagnostics"]
    L.append(f"- 歩 {f(dg.get('steps', 0))}(bash {f(dg.get('bash', 0))}、編集器 {f(dg.get('tool_str_replace_editor', 0))}、think {f(dg.get('tool_think', 0))}、"
             f"task_tracker {f(dg.get('tool_task_tracker', 0))}、finish {f(dg.get('tool_finish', 0))}、呼び出しなし {f(dg.get('tool_None', 0))})。観測の無い歩 {f(dg.get('no_obs', 0))}。引数が読めない呼び出し {f(dg.get('bad_arguments', 0))}。")
    L.append(f"- bash: 返った {f(dg.get('bash_returned', 0))}、時間切れ {f(dg.get('bash_timed_out', 0))}、前のコマンドが走っていて実行されず {f(dg.get('bash_not_executed', 0))}、"
             f"頭の `cd` を外した {f(dg.get('bash_cd_stripped', 0))}({pct(dg.get('bash_cd_stripped', 0) / dg['bash'] if dg.get('bash') else None)})、"
             f"途中を省いた出力 {f(dg.get('bash_truncated', 0))}、実行中のプロセスへの入力 {f(dg.get('bash_is_input', 0))}、空のコマンド {f(dg.get('bash_empty_command', 0))}。")
    L.append(f"- 道具の誤りとして `Error: ` を付けた返事 {f(dg.get('tool_error', 0))}。")
    L.append(f"- 検査 {f(dg.get('checks', 0))} 回のうち、作業場所がまだ分からない時点の検査 {f(dg.get('checks_before_any_cwd', 0))} 回、"
             f"`cd` の行き先が直前の作業場所と違う検査 {f(dg.get('checks_cd_target_ne_prev_cwd', 0))} 回(どちらも、絶対パスの範囲の正規化だけに効く)。"
             f"途中を省いた出力の検査 {f(dg.get('checks_truncated', 0))} 回(うち完全と読めたもの {f(dg.get('checks_truncated_complete', 0))} 回)。")
    L.append("")
    L.append("## 7. 抜き取り 10 件を手で読んだ結果")
    L.append("")
    if verdicts:
        L.append(verdicts.get("intro", ""))
        L.append("")
        L.append("| 層 | 作業記録 | 読んだ検査 | 判定 | メモ |")
        L.append("|---|---|---:|---|---|")
        for v in verdicts["rows"]:
            L.append(f"| {v['stratum']} | `{v['id'] [-12:]}` {v['repo']} | {v['checks_read']} | {v['verdict']} | {v['note']} |")
        L.append("")
        for x in verdicts.get("findings", []):
            L.append(f"- {x}")
    else:
        L.append("(未記入)")
    L.append("")
    L.append("## 8. 試験(T3)を流す人への申し送り")
    L.append("")
    L.append("- 凍結した台本をそのまま使う: `import parse_oh; parse_oh.install()` の後で、`parse.to_steps` を呼ぶ凍結した関数(`gate.analyse_row`、"
             "`replay.replay_row`、`metric.events_from_trajectory`)が OpenHands の行も読む(SWE-agent の行は元の関数のまま)。"
             "行は `parse_oh.oh_row_to_replay_row(row)` で `row_key`(= trajectory_id)・`repo`・`target`(= resolved。採点だけ)・`trajectory` の形にする。")
    for x in verdicts.get("handover", []) if verdicts else []:
        L.append(f"- {x}")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--verdicts", default="")
    ap.add_argument("--lean-check", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    d = json.load(open(args.json))
    if args.lean_check and os.path.exists(args.lean_check):
        d["_lean_check"] = json.load(open(args.lean_check))
        d["_lean_check"] ["_path"] = os.path.relpath(args.lean_check)
    v = json.load(open(args.verdicts)) if args.verdicts and os.path.exists(args.verdicts) else {}
    with open(args.out, "w") as fh:
        fh.write(render(d, v))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
