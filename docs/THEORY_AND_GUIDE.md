# Neuromorphic Kit — Theory & Implementation Guide

*Spike Encoding $\rightarrow$ LIF Neuron Simulation $\rightarrow$ Fixed-Point Quantization $\rightarrow$ Hardware Cost Estimation*.

---

## 1. Kiến trúc & Luồng dữ liệu

```text
neuromorphic-kit/
├── core/
│   ├── __init__.py
│   ├── encoder.py         # Tab 1: Signal -> Binary spike train (0/1)
│   ├── lif.py             # Tab 2: Discrete-time LIF neuron simulation (float32)
│   ├── quantizer.py       # Tab 3: Symmetric fixed-point quantization & error analysis
│   └── hw_cost.py         # Tab 4: Compute energy, memory footprint & AER bandwidth
├── docs/
│   └── THEORY_AND_GUIDE.md
├── app.py                 # Streamlit UI (4 tabs connected via st.session_state)
├── requirements.txt
└── README.md
```

**Luồng dữ liệu một chiều:**
1. **Tab 1 (`encoder.py`)** tạo `spike_train` dạng mảng nhị phân `(num_channels, num_steps)` lưu vào `st.session_state`.
2. **Tab 2 (`lif.py`)** gộp `spike_train` thành dòng điện 1D $I[t]$, mô phỏng điện thế màng $V_{\text{float}}[t]$ và xung đầu ra $S_{\text{float}}[t]$.
3. **Tab 3 (`quantizer.py`)** chạy lại đúng `input_current` đó nhưng lượng tử hóa tham số và $V[t]$ xuống $N$-bit, so sánh sai số với bản `float32`, đồng thời lưu `num_bits` vào `st.session_state`.
4. **Tab 4 (`hw_cost.py`)** lấy `spike_train`, độ thưa xung (`sparsity` / `spike_rate`) và `num_bits` từ các tab trước để ước lượng năng lượng tính toán (ANN vs SNN), bộ nhớ lưu trữ và hiệu quả nén băng thông bằng AER.

---

## 2. Spike Encoding (`core/encoder.py`)

Mạng neuron phát xung (SNN) làm việc với sự kiện nhị phân theo thời gian $S[t] \in \{0, 1\}$. Tín hiệu đầu vào $x$ luôn được chuẩn hóa về đoạn $[0, 1]$ với shape $(N, T)$.

### 2.1. Rate Coding (Mã hóa theo tần suất)
Thông tin nằm ở **số lượng xung** xuất hiện trong khoảng thời gian $T$. Giá trị tín hiệu càng cao thì xác suất phát xung ở mỗi bước càng lớn.
- Với mỗi phần tử $(i, t)$, rút ngẫu nhiên $u \sim \text{Uniform}(0, 1)$:
  $$S[i, t] = \begin{cases} 1 & \text{nếu } u < x[i, t] \\ 0 & \text{ngược lại} \end{cases}$$
- **Lưu ý cài đặt:** Không dùng chung cùng một `seed` cho hàm sinh tín hiệu ngẫu nhiên (`generate_signal`) và hàm lấy mẫu (`encode_rate`), nếu không hai mảng sẽ giống hệt nhau dẫn đến `draws < signal` luôn sai.

### 2.2. Latency / Temporal Coding (Mã hóa theo độ trễ)
Thông tin nằm ở **thời điểm xuất hiện xung đầu tiên**. Tín hiệu càng mạnh thì xung bắn ra càng sớm (mỗi kênh bắn tối đa 1 xung).
- Tính cường độ trung bình $\bar{x}_i$ của từng kênh. Nếu $\bar{x}_i < \text{threshold}$ thì kênh im lặng.
- Ngược lại, ánh xạ tuyến tính sang bước thời gian:
  $$t_{\text{spike}} = \left\lfloor (1 - \bar{x}_i) \cdot (T - 1) \right\rfloor$$

### 2.3. Chỉ số đánh giá
- **Total Spikes:** $\sum S[i, t]$
- **Average Firing Rate:** $\frac{\sum S[i, t]}{N \times T}$
- **Sparsity (Độ thưa):** $1 - \text{Avg Firing Rate}$

---

## 3. Leaky Integrate-and-Fire (LIF) Neuron (`core/lif.py`)

Neuron LIF mô phỏng màng tế bào tích điện khi có dòng vào $I[t]$, tự **rò rỉ (leak)** điện tích theo thời gian, **bắn xung** khi vượt ngưỡng và **reset** về mức nghỉ.

### 3.1. Phương trình rời rạc ($\Delta t = 1$)
Tại mỗi bước thời gian $t = 0, \dots, T - 1$:
$$V[t] = \beta \cdot V[t - 1] + W \cdot I[t]$$
$$S[t] = \begin{cases} 1 & \text{nếu } V[t] \ge V_{th} \\ 0 & \text{ngược lại} \end{cases}$$
Nếu $S[t] = 1$, đặt lại $V[t] \leftarrow V_{\text{reset}}$ (thường chọn $V_{\text{reset}} = 0$).

### 3.2. Ý nghĩa tham số
- $\beta \in (0, 1]$ (**Leak factor**): Hệ số suy giảm/trí nhớ. $\beta = 1$ là không rò rỉ; $\beta$ nhỏ làm điện thế tụt nhanh.
- $W$ (**Synaptic weight**): Trọng số khuếch đại dòng điện đầu vào $I[t]$.
- $V_{th}$ (**Threshold**): Ngưỡng bắn xung. Càng cao thì neuron càng ít bắn xung.

---

## 4. Fixed-Point Quantization (`core/quantizer.py`)

Trên phần cứng chuyên dụng (chip neuromorphic / FPGA), số thực `float32` tốn nhiều tài nguyên và điện năng nên các tham số ($\beta, W, V_{th}$) và trạng thái $V[t]$ được ép về lưới số nguyên có dấu $N$-bit.

### 4.1. Symmetric Uniform Fake Quantization
Với độ rộng $N$ bit và biên cắt $[-\text{max\_abs}, +\text{max\_abs}]$:
1. Mức nguyên lớn nhất: $q_{\max} = 2^{N - 1} - 1$
2. Bước nhảy (scale):
   $$\Delta = \frac{\text{max\_abs}}{q_{\max}}$$
3. Lượng tử hóa & cắt biên (`op` là `np.round` hoặc `np.trunc`):
   $$q = \text{clip}\!\left(\text{op}\!\left(\frac{x}{\Delta}\right),\ -q_{\max},\ q_{\max}\right)$$
4. Giải lượng tử để so sánh trên cùng thang đo với `float32`:
   $$\hat{x} = q \cdot \Delta$$

### 4.2. Chỉ số so sánh sai số
- **Voltage MSE:** $\frac{1}{T}\sum_{t=0}^{T-1}(V_{\text{float}}[t] - V_{\text{quant}}[t])^2$
- **Spike Mismatch Rate:** Tỷ lệ số bước thời gian mà $S_{\text{float}}[t] \ne S_{\text{quant}}[t]$
- **Memory Savings Ratio:** $\frac{32}{N}$ (so với chuẩn `float32`)

---

## 5. Hardware Cost Estimation (`core/hw_cost.py`)

Tab này đánh giá chi phí phần cứng khi đưa mô hình SNN xuống chip/FPGA theo 3 khía cạnh chính của bài toán HW/SW Co-design: **năng lượng tính toán**, **dung lượng bộ nhớ** và **băng thông truyền xung**.

### 5.1. Compute Energy: ANN MACs vs. SNN SOPs/ACs
- **ANN (Multiply-Accumulate):** Với danh sách kích thước các lớp $[L_0, L_1, \dots, L_k]$:
  $$\text{MACs} = \sum_{i=0}^{k-1} L_i \cdot L_{i+1}$$
  $$E_{\text{ANN}} = \text{MACs} \cdot E_{\text{MAC}} \quad (\text{pJ})$$
- **SNN (Synaptic Operations / Accumulate):** Nhờ tín hiệu dạng xung nhị phân `0/1`, phần cứng chỉ tốn phép cộng (AC) khi có xung `1`:
  $$\text{SOPs} = \text{MACs} \cdot T \cdot r$$
  $$E_{\text{SNN}} = \text{SOPs} \cdot E_{\text{AC}} \quad (\text{pJ})$$
  Trong đó $T$ là số bước thời gian và $r$ là `spike_rate` (tỷ lệ neuron phát xung mỗi bước). Giá trị mặc định tham khảo: $E_{\text{MAC}} = 4.6\text{ pJ}$, $E_{\text{AC}} = 0.9\text{ pJ}$.
- **Chỉ số đánh giá:**
  - **Energy Savings Ratio:** $\frac{E_{\text{ANN}}}{E_{\text{SNN}}}$ (lớn hơn $1$ nghĩa là SNN tiết kiệm năng lượng hơn).
  - **Break-even Spike Rate:** Ngưỡng tỷ lệ xung mà tại đó $E_{\text{SNN}} = E_{\text{ANN}}$:
    $$r_{\text{be}} = \frac{E_{\text{MAC}}}{T \cdot E_{\text{AC}}}$$
    Nếu $r > r_{\text{be}}$, SNN chạy quá dày hoặc quá nhiều bước thời gian sẽ tốn điện hơn ANN.

### 5.2. Memory Footprint (Float32 vs. Quantized)
So sánh bộ nhớ cần thiết để lưu **trọng số (`num_weights`)** và **điện thế màng (`num_neurons`)** giữa chuẩn `float32` (32 bit/giá trị) và chuẩn lượng tử hóa (`num_bits` bit/giá trị):
- `bits = count * width`
- Quy đổi