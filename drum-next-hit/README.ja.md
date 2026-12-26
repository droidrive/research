# Next hit: ドラマーの次の打鍵がいつ来るかを、来る前に予測する

[Hugging Face のモデル](https://huggingface.co/Droidrive/drum-next-hit)。

人と一緒に演奏する AI の、タイミングを受け持つ部分を作っています。たとえば、人がドラムを叩いて、機械がその 1 打ごとに音をぴったり重ねたいとします。機械がドラムの音を聞いてから鳴らすと、音に気づいて音を出すまでの分だけ、必ず遅れます。人と「一緒に」鳴らすには、次の打鍵がいつ来るかを、来る前に知っている必要があります。このリポジトリはその 1 つの部品です。それまでに叩かれた打鍵(時刻つきの MIDI の音)を読んで、次の打鍵の時刻と、その前後の幅を予測する小さなモデルです。

## 何が起きたか

資料は Google Magenta の Groove MIDI Dataset です。ドラマー 10 人(演奏時間の 8 割超は雇われたプロ)が、電子ドラムでグルーヴやフィルを叩いた MIDI の記録で、全員メトロノームに合わせて演奏しています。これをドラマー単位で分けました。6 人(641 演奏、8.3 時間)はモデルづくり用です。残りの 4 人(drummer3, drummer5, drummer6, drummer7。509 演奏、5.3 時間、全打鍵の 40.8%)は封印して、最後に 1 回だけ開けました。つまり最後の試験は、モデルが一度も聞いたことのないドラマーで行っています。

比べる相手は、同じ過去の打鍵だけから次の打鍵を当てる単純な方法 5 つです。直前の間隔をくり返す、直近いくつかの間隔を平均する、テンポの傾向を直線でのばす、カルマンフィルタでテンポを追う、そして 1 小節前をくり返す(くり返しのパターンの長さを求めて、1 小節前に来た打鍵が 1 小節後にも来ると考える)です。設定はどれもモデルづくり用の 6 人で合わせました。5 つの中では「1 小節前をくり返す」が飛び抜けて良く、これが超えるべき相手です。

最初の版は、これに勝てませんでした。小さな GRU(再帰型のネットワーク)に、次の打鍵の時刻の候補の中央値を出させていました。学習に使っていない 4 人で測ると、予測の誤差の中央値は 33.9 ms でした。同じ 30,072 打で、1 小節前をくり返す方法は 22.5 ms です。外れた所を見ると、次の打鍵が「16 分音符あと」か「8 分音符あと」かの、どちらもありうる場面が多くありました。モデルは両方に賭けを分け、中央値はその間に落ちるので、どちらが来ても外れていました。

そこで 3 つを変えました。1 つ目に、次の時刻の候補の広がり全体(ヒストグラム)を出させ、いちばん来そうな時刻、つまり前後 30 ms に入る確率がいちばん高い時刻を狙うようにしました(30 ms はモデルづくり用のドラマーで決めた値)。2 つ目に、見えている打鍵から計算した「くり返しのパターンの長さ」のヒントを入力に足しました(「1 小節前をくり返す」と同じ考え方)。3 つ目に、GRU を小さな Transformer に替えました。パラメータは 94,016 個で、CPU 1 コアで 20 分で学習できます。同じ 4 人で、誤差の中央値は 16.5 ms まで下がりました。モデルづくり用の 6 人全員(190,811 打)を、それぞれそのドラマーで学習していないモデルで予測すると、1 小節前をくり返す方法より 19.9% 小さくなりました(95% 区間 17.8%〜22.2%)。目標にしていた 20% には、わずかに届きませんでした。

そのあと、モデルを作っていない別の作業員が、コードと重みを SHA-256 で凍結し(`out/FREEZE.json`)、封印したドラマーを 1 回だけ採点しました。一度も見ていない 4 人(131,073 打)で、モデルの予測の誤差の中央値は **18.6 ms**、1 小節前をくり返す方法は **25.8 ms** で、**27.9% 小さく**なりました(95% 区間 23.2%〜32.0%。予測する打鍵がある 471 演奏を 10,000 回選び直して計算)。4 人それぞれでも、22.0%〜40.1% 小さくなっています。実際の打鍵との差が 30 ms 未満に収まった割合は 62.8%(1 小節前をくり返す方法は 53.5%)で、30 ms 以上早く鳴らした割合(16.8% 対 20.8%)も、30 ms 以上遅く鳴らした割合(20.4% 対 25.7%)も減りました。

| 方式 | 誤差の中央値 (ms) | 90 パーセンタイル (ms) | 95 パーセンタイル (ms) | 30 ms 以上早く鳴らした | 30 ms 以上遅く鳴らした |
|---|---:|---:|---:|---:|---:|
| 直前の間隔をくり返す | 42.0 | 177.2 | 220.8 | 29.0% | 29.6% |
| 直近 k 個の間隔の平均 | 45.3 | 121.7 | 153.8 | 30.0% | 35.4% |
| テンポの直線の傾向をのばす | 46.0 | 122.6 | 155.0 | 31.9% | 34.1% |
| カルマンフィルタでテンポを追う | 37.7 | 163.0 | 201.3 | 28.0% | 28.2% |
| 1 小節前をくり返す(単純な方法で最良) | 25.8 | 160.1 | 206.1 | 20.8% | 25.7% |
| **私たちのモデル、いちばん来そうな時刻(本命)** | **18.6** | **123.5** | **163.9** | **16.8%** | **20.4%** |
| 私たちのモデル、分布の中央の時刻(副) | 20.0 | 114.6 | 150.8 | 15.7% | 23.0% |

誤差は、次の打鍵の |予測した時刻 − 実際の時刻|。「早く」「遅く」は、実際の打鍵より 30 ms 以上前・後を予測したものの割合です(「早く」の 30 ms は作業を始める前の計画で決めた線で、「遅く」にも採点の台本で同じ 30 ms を使っています。こちらも試験の前に決めました)。表は、台本で `out/test/SCORE.json`(採点の台本が書いた時点の sha256 は `41c8948d91c5ee30…`。ここにある写しは、中のローカルのファイルのパスを `<repo>/` に置き換えた点だけが違う。封印したドラマーを採点した唯一の結果)から作りました。

![一度も見ていないドラマー別の誤差の中央値: 私たちのモデルと、1 小節前をくり返す方法](figures/by_drummer.ja.png)

## うまくいかなかったこと

- **自信がないときは鳴らさずに待つ。** モデルは予測の幅(候補の広がりの 10% の点から 90% の点まで)も出します。予測した間隔に比べて幅が広いときは鳴らさない、という判断を試しました。しきい値(比で 1.24)は、モデルづくり用のドラマーで 80.0% 鳴らすように決めました。比べる相手は、1 小節前をくり返す方法に同じ考え方を足したもの(直近の間隔がばらついているときは鳴らさない)です。一度も見ていないドラマーで、休止の最中とその直後(休止を終える打鍵と、そのあとの 2 打。4,570 打)に早く鳴らしてしまう割合は減りました(29.8% 対 32.0%)。ところが、鳴らさなかった分も取りこぼしに数えると、全体の取りこぼしが増えました(40.9% 対 36.6%)。試験の前に決めた線には届いていません。また、実際に鳴らした割合が狙いより低く(76.0%。比べる相手は 84.6%)、同じ割合での比較にもなっていません。
- **休止。** ドラマーが一瞬止まると、モデルはグルーヴが続くと考えて鳴らしてしまいます。試験用の休止 1,760 か所(直前の最大 8 個の間隔の中央値の 3 倍以上、かつ 0.25 秒以上あいた所)では、93.7% で早く鳴らしていて、1 小節前をくり返す方法(83.5%)より悪い結果です。休止のあとの立ち直りは速く、休止明けの 2 打の誤差の中央値は 41.2 ms(1 小節前をくり返す方法は 58.4 ms)でした。
- **中央値を狙う版。** 候補の広がりの中央値を狙うと 20.0 ms で、1 小節前をくり返す方法より 22.5% 小さい結果でした。本命の予測を中央値から「いちばん来そうな時刻」へ変えたのは試験の前で、モデルづくり用のドラマーの結果だけを見て決めました(そこでは、1 小節前をくり返す方法より、中央値の版は 12.5%、いちばん来そうな時刻の版は 19.9% 小さかった)。中央値の版は副の行として表に残しています。大きく外れたときの誤差(90・95 パーセンタイル)は、こちらの方が小さくなっています。

## どう測ったか

- **打鍵。** 最初の音から 20 ms 以内に始まったドラムの音は、まとめて 1 つの打鍵にしました。ドラマーが同時に叩いたつもりのバスドラムとハイハットでも、まったく同じミリ秒に始まることはまずないからです。打鍵の時刻は、その中の最初の音の時刻です。各演奏の最初の 8 打は、どの方式にも少しは過去の打鍵がある状態から始められるように、予測しません(全方式で同じ)。
- **各方式が見るもの。** *j* 番目の打鍵を予測するときに見てよいのは、*j* − 1 番目までの打鍵だけです。モデルは直近 64 打(数小節分)の、時刻・叩いた強さ・どの太鼓やシンバルか(バスドラム、スネア、タム、ハイハット、クラッシュ、ライド)を読みます。単純な方法 5 つは時刻だけを読みます。どの方式も、データセットにあるメトロノームのテンポやスタイルの記録は読みません。
- **合格の線(試験の前に固定)。** 誤差の中央値が、単純な方法の最良より 20% 以上小さいこと。差の 95% 区間が 0 より上であること(演奏単位で 10,000 回選び直し、毎回その回の最良の単純な方法と比べる。モデルが上回った回は 100.0%)。一度も見ていないドラマーの 1 人ずつで、中央値が小さいこと。3 つとも成り立ちました: 27.9%、差 7.2 ms(95% 区間 5.7〜8.8 ms)、4 人中 4 人。
- **幅の当たり具合。** 10%〜90% の幅に実際の打鍵が入った割合は 77.6% でした(本来は 80%)。休止では 31.2% しか入りません。

## 試す

`examples/synthetic_groove.json` は、100 bpm のロックのビート 4 小節に、小さな揺れを乱数で足した作りものの打鍵の列です(`examples/make_synthetic.py` で作成。データセットの演奏ではありません)。下の 10 行の例は、この打鍵をモデルに渡して、次の打鍵がいつ来るかを聞きます。PyTorch の入った Python 3 が要ります(CPU で十分)。`pip install -r requirements.txt` のあと、このフォルダで `python3 -B examples/predict_next.py` を実行します。

```python
import json, sys  # run from this folder: python3 -B examples/predict_next.py
sys.path.insert(0, ".")
from nexthit import NextHit
model = NextHit("out/model")  # the frozen 94,016-parameter model; CPU is enough
groove = json.load(open("examples/synthetic_groove.json"))  # made-up 4-bar rock beat
hits = groove["events"]  # what has been played so far (times in seconds)
last, real = hits[-1], groove["next_hit"]  # the last hit played, and the hit that really came next
p = model.predict_next(hits)  # reads only these hits: no tempo, no metadata
print(f"last hit {last['t']:.3f} s -> next hit predicted at {p['time']:.3f} s "
      f"(80% range {p['q10']:.3f} to {p['q90']:.3f} s); it really came at {real['t']:.3f} s")
```

出力:

```
last hit 9.357 s -> next hit predicted at 9.652 s (80% range 9.611 to 9.676 s); it really came at 9.647 s
```

この 1 例は、コードが動くことを示すだけです。測った精度は上の表です。`test_nexthit.py`(`python3 -B test_nexthit.py`)は、`NextHit` が、試験の予測を作ったコード(`src/predict.py`)と同じ予測を返すことを確かめます。

## 限界

- **ドラマーはメトロノームに合わせて演奏している。** フレーズの終わりで遅くなる、自由なルバートのような大きなテンポの変化は、このデータにはほとんど無く、試していません。この試験が測っているのは主に「次にどの拍の位置が来るか」と「人の揺れ」です。
- **これは次の打鍵の予測で、伴奏の生成ではない。** モデルは次の打鍵がいつ来るかを当てるだけで、どの音を鳴らすかは選びも作りもしません。一緒に生で演奏する仕組みは、まだ作っても試してもいません。
- **いつ来るかだけで、どの太鼓かは予測しない。** モデルが予測するのは、どの太鼓やシンバルかを問わず、次の打鍵がいつ来るかです。次にどれが鳴るかは予測しないので、たとえば次のバスドラムだけの時刻は出せません。
- **生の演奏での遅れは測っていない。** 音声や MIDI の機器、バッファ、音を出すまでの時間には、それぞれの遅れがあります。上の誤差は、記録された MIDI の時刻での値です。
- **入力が違う。** モデルは叩いた強さと太鼓の種類も読みます。単純な方法は時刻だけです。
- **一度も見ていないドラマーは 4 人。** ドラマー別の結果は 4 人分で、1 つのデータセット、1 台の電子ドラムの記録です。
- **ごく一部の予測が早すぎる。** モデルの予測のごく一部(モデルづくり用のドラマーで 0.12%、190,811 個中 230 個)は、直前の打鍵から 20 ms 未満の時刻です。実時間では、その時点で直前の打鍵の 20 ms のまとめの窓がまだ閉じていないので、直前の打鍵がそろう前に予測が出ることになります。
- **耳での評価をしていない。** まだ誰も、これと一緒に演奏したり、聞いて判断したりしていません。

## ファイル

- `src/fetch_groove.py`、`src/events.py`、`src/split.py`: データセットのダウンロード、MIDI から打鍵を作る処理、ドラマー単位の分割。
- `split/`: 固定した分割。`dev_files.txt`(641 演奏)と `test_files.txt`(509 演奏)は、それぞれの側に入ったデータセットの MIDI ファイルの一覧。`split.json` には、分け方の規則、ドラマーの順番、演奏ごとの側が入っています。
- `src/baselines.py`、`out/baseline_params.json`: 単純な方法 5 つと、合わせた設定。`out/baselines_dev_score.json`: モデルづくり用のドラマーでの、その採点。
- `src/seqmodel.py`、`src/train_model.py`、`src/predict.py`、`out/model/`(`weights.json`、`recipe.json`、`history.json`、`train_log.txt`): モデル、学習、予測。`out/model/dev_crossfit_score_mode30.json` と `dev_crossfit_score_q50.json`: モデルづくり用の 6 人全員を、それぞれそのドラマーで学習していないモデルで予測したときの採点。
- `src/score.py`: 採点(誤差、早い・遅い、幅、選び直し)。`src/gate.py`、`out/GATE.json`: 自信がないときに待つ判断。
- `out/test/SCORE.json`: 試験の採点。`out/FREEZE.json`(試験の前に書いた時点の sha256 は `48648b01b60be504…`。ここにある写しは、封印したファイルのローカルのパスを `<vault>/` に置き換えた点だけが違う): 試験の前に凍結したもの。
- `nexthit.py`、`test_nexthit.py`、`examples/`: 「試す」のコードと、その確認。

学習し直すには、`out/model/recipe.json` に保存したコマンドで `python3 -B src/train_model.py` を実行します(PyTorch 2.4.1+cpu、種 20261217)。

### 公開にあたって変えたこと

- **重みはテキストのファイルにした。** `out/model/weights.json` に、凍結した重みのすべてのテンソル(形と float32 の値。値は正確に書いてある)が入っています。凍結した PyTorch のファイルの sha256 は `09d97243727325198e6b0eb5c9709ad97509ccb2a7a206d83819c078c6258382` でした。JSON から読むと、すべての値がビット単位で同じで、予測も同じになります(確認: この方法で書いた重みで `src/predict.py` を動かすと、試験の予測のファイルがバイト単位で同じに再現されました)。`nexthit.py` は JSON のファイルを読みます。`src/predict.py` は PyTorch のファイルを読むので、先に `python3 -B nexthit.py --write-pt out/model/weights.pt` で書き出します。
- **`src/` の台本は、凍結したものに小さな修正を加えたもの。** 実行したものの sha256 は `out/FREEZE.json` にあります。`predict.py` は変えていません。`baselines.py`、`seqmodel.py`、`train_model.py`、`report_baselines.py`、`split.py`、`gate.py`、`score.py` では、添字の式で角かっこが続くところに空白を 1 つ入れました。これだけでは Python が実行する内容は変わりません(構文木が同じ)。それ以外に変えたのは次の行だけです: 封印した試験データのフォルダ(`split.py`、`score.py`)を環境変数 `NEXTHIT_VAULT`(既定は `vault`)から読む。採点の台本の自己テストのフォルダの既定を `work/score-selftest` にする。`gate.py` の変数 1 つの名前を変える(動作は同じ)。`events.py` の冒頭の説明で、データセットのページをリンクではなく名前で書く。`fetch_groove.py` はダウンロードのリンクを引数で受け取る。
- **含めなかったもの。** 打鍵ごとの予測のファイル(予測した打鍵 1 つにつき 1 行で、このリポジトリには大きすぎる)と、MIDI から作った打鍵の列。

### 再現

このフォルダで実行します。最初のコマンドには、Groove MIDI Dataset のページにある `groove-v1.0.0-midionly.zip` のダウンロードのリンクが要ります。台本がファイルの md5 を確かめます。

```
pip install -r requirements.txt
python3 -B src/fetch_groove.py vault/raw <download link of groove-v1.0.0-midionly.zip>
python3 -B src/split.py        # data/dev/events.jsonl (build drummers), vault/sealed/events_test.jsonl (test drummers)
python3 -B nexthit.py --write-pt out/model/weights.pt
python3 -B src/baselines.py predict --events vault/sealed/events_test.jsonl --params out/baseline_params.json --out-dir out/test --tag test
python3 -B src/predict.py --model out/model --events vault/sealed/events_test.jsonl --out out/test/pred_test_ours.jsonl --threads 1
python3 -B src/predict.py --model out/model --events vault/sealed/events_test.jsonl --out out/test/pred_test_ours_q50.jsonl --threads 1 --point q50
python3 -B src/gate.py apply --gate out/GATE.json --events vault/sealed/events_test.jsonl --pred out/test/pred_test_ours.jsonl --method ours --out out/test/pred_test_ours_gated.jsonl
python3 -B src/gate.py apply --gate out/GATE.json --events vault/sealed/events_test.jsonl --pred out/test/pred_test_ours.jsonl --method ours_abs_width --out out/test/pred_test_ours_gated_abs.jsonl
python3 -B src/gate.py apply --gate out/GATE.json --events vault/sealed/events_test.jsonl --pred out/test/pred_test_periodic.jsonl --method comparator --out out/test/pred_test_periodic_gated.jsonl
```

2 つの打鍵の列の sha256 は、`out/FREEZE.json`(モデルづくり用のドラマー)と `out/test/SCORE.json` の `events_file_sha256`(試験用のドラマー)にあります。試験で使った予測のファイルの sha256 は、すべて `out/test/SCORE.json` の `pred_files` にあります。採点は `src/score.py --side test` です。本番の 1 回と同じく、凍結のファイル(実行するコードの sha256。採点の台本そのものも含む)と、`src/split.py` が書く `vault/SEAL.json` を先に確かめます。

## 出典とライセンス

資料は Google Magenta の Groove MIDI Dataset(Jon Gillick、Adam Roberts、Jesse Engel、Douglas Eck、David Bamman、"Learning to Groove with Inverse Sequence Transformations"、ICML 2019)で、Google LLC が CC BY 4.0 で公開しています。モデルの重みはこの資料で学習しました。`RIGHTS.md` を参照してください。私たちのコードとモデルの重みのライセンスは MIT License です(このリポジトリの最上位にある `LICENSE` のファイル)。
