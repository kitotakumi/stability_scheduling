# 参考にする既発表資料

作成：2026-11-30

修論の予稿・本論を書くときに参考にする，これまでの発表資料と論文の写し．元のファイルは各フォルダに残してあり，ここにあるのは写し（元を直してもここは変わらない）．ファイル名の先頭の日付は，その版を書き出した日（PDF は書き出した日，md は最後に直した日）．

## 一覧（新しい順）

| 日付 | ファイル | 中身 | 元のファイル（コミット） |
|---|---|---|---|
| 2026-11-30 | `2026-11-30_APIEMS2026_発表_英語v2.pdf` | APIEMS 2026 の発表スライド 英語 v2（本編 25 枚＋予備 11 枚） | `doc/presentation_materials/APIEMS2026_presentation_v2.pdf`（067a037） |
| 2026-11-30 | `2026-11-30_APIEMS2026_発表_英語v2_読み上げ原稿.md` | 上の読み上げ原稿（本編，約 11 分） | `doc/presentation_materials/APIEMS2026_presentation_v2_script.md`（067a037） |
| 2026-11-29 | `2026-11-29_APIEMS2026_発表_英語v2_想定問答.md` | 上の想定問答 | `doc/presentation_materials/APIEMS2026_presentation_v2_qa.md`（8a97812） |
| 2026-11-17 | `2026-11-17_JIMA2026秋_発表_日本語v2.pdf` | JIMA 2026 秋の発表スライド 日本語 v2（37 枚） | `doc/presentation_materials/JIMA2026fall_発表_v2.pdf`（fb7b4d9） |
| 2026-09-30 | `2026-09-30_APIEMS2026_論文_提出版_英語.pdf`／`.md` | APIEMS 2026 に提出した論文（Submission 514，8 ページ）とその原稿 | `doc/paper_apiems2026_v2/APIEMS2026_manuscript_v2_en.pdf`／`apiems2026_manuscript_v2_en.md`（19a7689「提出版」） |
| 2026-09-30 | `2026-09-30_APIEMS2026_論文_提出版_日本語版.pdf`／`.md` | 上と対になる日本語版（8 ページ）とその原稿 | `doc/paper_apiems2026_v2/APIEMS2026_draft_v2_ja.pdf`／`apiems2026_manuscript_v2.md`（19a7689） |
| 2026-09-28 | `2026-09-28_JIMA2026秋_予稿_提出版.pdf` | JIMA 2026 秋に提出した予稿（2 ページ） | `doc/paper_jima2026fall/v2/鬼頭拓海_JIMA2026fall_yokou.pdf`（4d745c0） |

## 資料どうしの関係

- **発表資料**は次の順に作り直してきた．論理構成がいちばん新しいのは APIEMS 英語 v2．
  - JIMA v1（10/25）：JIMA の大会（10/24–25，姫路）用．
  - JIMA v2（11/17）：大会のあとで結果の章を組み直した版．
  - APIEMS 英語 v1（11/20）：JIMA v2 の文字を英訳した版（構成は JIMA v2 と同じ）．
  - APIEMS 英語 v2（11/30）：先生の指摘を受けて本文を句に縮めた版．
- **論文**は APIEMS（9/30）が JIMA 予稿（9/28）より 2 日新しい．JIMA 予稿で先生の指摘を受けて固めた書き方（観念語を測定量に置き換えるなど）を，APIEMS の原稿にも当てて提出した．
- **APIEMS の日本語版**は，提出した英語版と同じコミット（19a7689）で同時に直し，同じ実行で PDF を書き出している（9/30 22:25）．59 段落が順番どおり 1 対 1 で対応し，数値も同じ．違いは次の 2 点だけ．
  - 引用の書き方：日本語版は番号式 [n]，英語版は著者年式．
  - 図 2 の位置：英語版はページの都合で §4.1 の前に置いた（日本語版は §4.2）．
- 日本語版 md の冒頭（「# 本文ドラフト」より前）は原稿の書き方の規則（用語の置き換え表 11a を含む），末尾の「# 付録: 計画メモ」は作業メモで，どちらも提出した論文には入っていない．md の図は相対パスで参照しているのでここでは表示されない．図は PDF で見る．
- 採択後の最終版（camera-ready）として直した原稿はリポジトリにない（19a7689 のあと原稿は変わっていない）．

## ここに入れていない版（取り違えやすいもの）

| 場所 | 中身 |
|---|---|
| `doc/presentation_materials/JIMA2026fall_発表.pdf` | JIMA 発表の v1（大会用，10/25） |
| `doc/presentation_materials/暫定版_鬼頭拓海_JIMA2026fall_発表.pdf` | JIMA 発表の暫定版（10/22，先生に見せた版） |
| `doc/presentation_materials/APIEMS2026_presentation.pdf` | APIEMS 発表の英語 v1（11/20） |
| `doc/paper_apiems2026/` | APIEMS 原稿の v1（9 月に v2 で組み直す前の構成） |
| `doc/paper_apiems2026_v2/_backup_d75b7e8_*.md` | APIEMS 原稿の 9/27 時点（d75b7e8）の控え．提出版ではない |
| `doc/paper_jima2026fall/v1/` | JIMA 予稿の v1（9/26，先生の指摘を受ける前） |
| `doc/research_document.md` | 研究全体のまとめ（7/11 から更新しておらず，用語が古い） |
