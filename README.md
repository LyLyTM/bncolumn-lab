# bncolumn-lab — sinh cột học cấu trúc mạng Bayes, pricing hiệu hai hàm submodular

Mô phỏng chính xác quy mô nhỏ cơ chế của **Column Generation for Bayesian
Network Structure Learning: Heuristic and Exact Approaches via
Difference-of-Submodular Optimization**
([arXiv:2612.34740](https://arxiv.org/abs/2612.34740), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: điểm cục bộ thật (Gaussian/multinomial) được thay bằng một mô
hình coverage có cùng cấu trúc đại số mà abstract nêu — pricing là hiệu
hai hàm submodular (DS), heuristic kiểu DCA hiệu quả trên Gaussian nhưng
kém cạnh tranh trên multinomial, khung chính xác cải thiện điểm nhưng
chứng nhận tối ưu instance lớn còn khó. Mọi số đều là `Fraction` chính
xác, thư viện chuẩn thuần.

## Mô hình

- `n` biến; điểm cục bộ của nút `i` với tập cha `S ⊆ V∖{i}`:
  `score_i(S) = A_i(S) − C_i(S) − B(S)`, trong đó `A_i` là coverage các
  factor "fit", `C_i` là coverage các factor "confounder" (cả hai
  submodular), và `B` là phạt l0: họ Gaussian `B = λ|S|` (modular), họ
  multinomial `B = λ(r^|S| − 1)` (số tham số tăng nhân theo cha,
  supermodular). Cha trồng nằm trước trong một thứ tự ẩn; factor fit
  được cha trồng phủ với xác suất cao hơn nút nhiễu.
- Bài toán master: chọn một cột tập-cha cho mỗi nút, không chu trình
  bằng ràng buộc cụm `Σ_{i∈C} Σ_{S∩C=∅} x_{i,S} ≥ 1` mọi `C`, `|C|≥2`
  (DAG hạn chế trên `C` luôn có nguồn). Nới lỏng LP giải chính xác bằng
  simplex `Fraction` (quy tắc Bland); ràng buộc cụm thêm dần bằng tách
  vi phạm (hương vị branch-price-and-cut, bỏ phần branch). Pricing dùng
  đối ngẫu LP: `rc_i(S) = score_i(S) − α_i + Σ_{C∋i, S∩C=∅} y_C`.
- Năm pricer: vét cạn (oracle), local search thêm/bớt/đổi đa khởi đầu,
  DCA tuyến tính hoá phần bị trừ `D = C + B` (subproblem vét cạn hoặc
  local), DCA-penalty chỉ tuyến tính hoá `B` (một mức cardinality hoặc
  quét mọi mức). Tối ưu nguyên bằng DP tập con trên mọi tập cha (oracle)
  và trên riêng cột đã sinh (thứ sinh cột thật sự giao).

## Phát hiện chính (benchmark 8 bảng, ~53 giây)

- **Cấu trúc DS đúng ở Gaussian, vỡ ở multinomial.** Census vi phạm
  tính submodular (n=7): `A`, `C` luôn 0 vi phạm; phần bị trừ
  `D = C + B` có 0 vi phạm ở Gaussian (DS thật `A − D`) nhưng trung
  bình 441 vi phạm ở multinomial `r=3`. Bản thân `score` không
  submodular cũng không supermodular ở cả hai họ (Gaussian 108/92,5 vi
  phạm hai phía; multinomial 21,5/448,5 — gần supermodular nhưng không
  hẳn). Đây là cơ chế đứng sau câu "DCA kém trên multinomial" của
  abstract, trong mô hình tái dựng này.
- **DCA-penalty chính xác tuyệt đối trên Gaussian, thảm họa trên
  multinomial.** Vì `B` modular, tuyến tính hoá `B` là không mất gì:
  một lần giải subproblem vét cạn cho đúng pricing oracle (gap 0,000
  mọi census, và CG khôi phục tối ưu nguyên từng phân số). Trên
  multinomial `r=3, λ=1/8`, cùng thuật toán gap trung bình 2,094, tệ
  nhất 17,00 (n=10, 24 pricing): giá tuyến tính của một cha phụ thuộc
  dữ dội vào cardinality tại điểm tuyến tính hoá, nên nó định giá sai
  mọi tập cha khác cỡ. Quét mọi mức cardinality (`dca_pen_multi`) cứu
  phần lớn: gap 0,229 — nhưng tốn 16.494 evals, gấp 32 lần pricing vét
  cạn thẳng (512).
- **Heuristic chỉ rẻ khi subproblem cũng heuristic.** DCA tuyến tính
  hoá `D` với subproblem vét cạn đạt gap 0,000 (Gaussian) / 0,177
  (multinomial) nhưng tốn 3.248 evals — **nhiều hơn** pricing vét cạn
  trực tiếp (512 evals), vì mỗi vòng DCA lại vét cạn một subproblem.
  Bản subproblem local tốn 244 evals, gap 0,021/0,198. Local search
  thêm/bớt/đổi đa khởi đầu là pricer rẻ-và-tốt nhất trong mô hình này:
  70 evals, gap trung bình 0,021 cả hai họ, tệ nhất 0,50. Abstract báo
  DCA hiệu quả trên Gaussian thật — ở đó subproblem có cấu trúc để giải
  nhanh; khi subproblem phải vét cạn, DCA mất lý do tồn tại.
- **Pricing heuristic dừng sớm thì "bound" không còn là bound.** CG
  n=7 (pool 448 cột): pricing chính xác sinh 27,2 cột (Gaussian) /
  23,7 cột (multinomial), bound LP khớp tối ưu nguyên, cột đã sinh chứa
  nghiệm nguyên tối ưu. Mọi pricer heuristic trên Gaussian cũng khôi
  phục tối ưu. Trên multinomial, `dca_pen` dừng sau 20,0 cột/10,0 cut
  (ít hơn cả bản chính xác — dừng sớm trông như hiệu quả) nhưng nghiệm
  nguyên từ cột đã sinh hụt 2,417 điểm và giá trị master hạn chế nằm
  **dưới** tối ưu nguyên thật đúng 2,417: nó không phải cận trên, chứng
  nhận tối ưu là giả. `dca_exact`/`dca_pen_multi` hụt 0,125. Đây là
  dạng chính xác của "chứng nhận tối ưu còn khó": heuristic pricing
  không chỉ hụt điểm, nó phá tính hợp lệ của bound.
- **Vách theo cơ số cardinality.** Quét `r` multinomial: `r=1,5` và
  `r=2` thì `dca_pen` gần như không hụt (gap pricing 0,000/0,028, CG
  hụt 0); `r=3` gap 1,319 và CG hụt 1,375; `r=4` gap 2,701, CG hụt
  7,312. Local search gap 0,000 ở mọi `r` trong census này. Độ khó
  không tăng dần theo `r` — nó nhảy khi phạt nhân đủ mạnh để giá tuyến
  tính tại một cardinality nói dối về các cardinality khác.
- **λ lớn làm bài toán tự hết chu trình.** Quét λ (n=7): cạnh tối ưu
  13 → 9 (Gaussian) / 13 → 7 (multinomial) khi λ 0 → 2, và số cut cụm
  cần thêm rơi 16 → 0 ở λ=2 (Gaussian) và λ≥1 (multinomial): phạt đủ
  mạnh thì tập cha tối ưu cục bộ đã tự không chu trình, máy móc
  branch-price-and-cut không còn việc. Ngược lại λ nhỏ là nơi cut và
  cột bùng lên.
- **Nhiễu phá DS làm mọi pricer hụt dần, DCA-penalty hụt nhanh nhất.**
  Thêm nhiễu hữu tỉ vào bảng điểm Gaussian: gap trung bình của
  `dca_pen` đi 0,000 → 0,014 → 0,069 → 0,319 theo biên độ nhiễu
  0 → 1/4 → 1/2 → 1; local search 0,014 → 0,069. Tính chính xác của
  DCA-penalty trên Gaussian là hệ quả của cấu trúc modular chính xác —
  nhiễu nhỏ cũng phá nó, trong khi local search chỉ suy giảm mềm.
- **Sinh cột thật sự nén pool mũ, nhưng cut là chi phí ẩn.** Cột đã sinh
  chiếm 18,8% pool ở n=5, 5,9% ở n=7, 3,3% ở n=8 (Gaussian; multinomial
  2,1% ở n=8) — nén tốt dần theo n. Nhưng số cut cụm tăng 5,5 → 22,0
  và vòng lặp 6,5 → 15,5 cùng khoảng đó: phần việc chuyển từ cột sang
  cut. Trong mọi instance đã thử, nghiệm LP cuối cùng nguyên (0 cột
  phân số, bound = tối ưu nguyên) — quan sát thực nghiệm ở quy mô này,
  không phải định lý; instance lớn hơn có thể có gap nguyên thật và
  cần branch thật.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~53 giây
```

## Giới hạn

Chỉ đọc abstract; điểm coverage/factor trồng là tái dựng, không phải
điểm Gaussian/multinomial thật, và các biến thể DCA ở đây là cách đọc
hợp lý của abstract chứ không phải thuật toán của tác giả. Pricing
chính xác là vét cạn `2^(n−1)` nên census dừng ở n=10; CG dừng ở n=8.
Không có branch thật, không có MILP cắt phẳng submodular như bài báo.
Số liệu của tác giả trong abstract chưa được tái lập.

## English summary

Exact small-scale reconstruction of column generation for Bayesian
network structure learning via difference-of-submodular pricing
(arXiv:2612.34740, abstract only). Local scores are coverage fit minus
coverage confounders minus an l0 penalty (modular for the Gaussian
family, exponential-in-cardinality for multinomial); the master LP with
cluster acyclicity constraints is solved exactly with a Fraction
simplex, cuts added by separation, pricing by LP duals. Findings:
the subtracted part is submodular only in the Gaussian family (0 vs
441 mean violations); penalty-linearising DCA is exactly optimal for
Gaussian pricing but catastrophically misprices multinomial parent
sets (mean gap 2.09, worst 17.0), and heuristic pricing termination
makes the restricted-master value fall *below* the true integer
optimum, invalidating the bound; DCA with an exhaustive subproblem
costs more evaluations than exhaustive pricing itself, while
add/drop/swap local search is near-exact at ~1/7 the evaluations;
generated columns shrink to 2–3% of the exponential pool by n=8 while
cluster cuts become the hidden cost. 19 tests, 8 benchmark tables,
pure standard library.
