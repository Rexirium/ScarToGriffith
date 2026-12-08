# pxp_model：周期受限链、FSA 与热关联

入口：[pxp_basis.py](../../pxp_model/pxp_basis.py) · [谱](../../pxp_model/pxp_spectrum.py) · [参数扫描](../../pxp_model/pxp_scan.py) · [热关联](../../pxp_model/pxp_autocorrelation.py)。

| 内容 | 必须保留的约定与依据 |
|---|---|
| 物理约定 | `H=Σ P_(i-1) X_i P_(i+1)-mΣ Z_i`，`P=(1-Z)/2`，Pauli 驱动系数与 ħ 为 1；bit 1 对应 Z=+1/激发，PBC 禁止相邻 1（包括首尾）。文献若用 `-ΔΣn`，则 Δ=2m，本实现多常数 mL。 |
| 基底与对称性 | site 0 是最高位，数组顺序以 `basis.states` 为准，不按整数升序猜。无对称性空间维数 `F_(L-1)+F_(L+1)`。一步平移本征值 `exp(-2πik/L)`，反射 `i→L-1-i`；联合 k,p 仅在 k=0 或偶链 k=L/2 可用，普通 k 的反射会交换 ±k。 |
| 初态与 sector | 谱脚本将 `\|1010…〉` 投影到所选空间并归一化；k=0/p=+ 得 `\|Z2,+〉`，k=π/p=− 得差态。零投影的动力学为 NaN。扫描固定偶链 k=0,p=+；简并子空间按初态重叠旋转（能量容差 `1e-10`），不混合不同块。纠缠前投回无空间对称性的受限基底，半链熵用自然对数。 |
| 热态与时间 | 谱/扫描的热参照限制在所选 sector；热关联使用整个受限空间所有动量、两种反射宇称，配分函数全局归一化。`direction="zz"`（默认）取 A_j=Z_j；`"xx"` 取受限 Pauli 算符 A_j=P_(j-1)X_jP_(j+1)。`C_average` 对 M=ΣA_j/L；`C_local` 是各格点 A_j 自关联的平均，两者都减相应热平均平方。XX 的局域等时值为〈P_(j-1)P_(j+1)〉−〈A_j〉²，不是 1−〈A_j〉²。T=0 等权混合数值简并基态，T=∞ 均匀迹。虚时网格 T>0 重标为 `ts/max(ts)/(2T)`，T=0 保留输入。 |
| 数值验证 | [tests](../../pxp_model/tests/) 用独立全自旋矩阵投影核对 H、各 sector 拼回全谱、`P†P=I`、`HP=PH_sector`（常用 atol `1e-12`），并对小系统直接热谱和/时间演化核验。生产谱检查本征残差 `≤1e-9 max(1,max\|E\|)`；维数检查与约束检查不可省。 |
| 热关联扫描 | [扫描脚本](../../pxp_model/pxp_autocorrelation_scan.py) 对每个 (L,m) 同时计算虚时 ZZ、XX 的 average/local connected 关联，不计算实时关联；两个方向共享本征系统、全局热权重和实际 τ 网格。NPZ 的标量 `gap=E1−E0` 取全受限空间（所有动量、计入重数）的最低两个本征值，复用已有谱、不重复对角化；单位同 H，不依赖 T，不按简并容差截断微小劈裂。关联输出字段以 `_zz`、`_xx` 区分；TOML 不再接受 `real_times`、`direction`。单次计算 API 保留实时功能。 |
| 虚时关联拟合 | [绘图脚本](../../pxp_model/plot_pxp_autocorrelation.py) 在 T=0 固定拟合 `A exp(−γτ)`，在有限 T>0 固定拟合 `A cosh[γ(τ−β/2)]`（β=1/T，γ≥0），不再与幂律择优。使用保存的实际 τ、T 和全部有限正值样本（τ>0、C>0，排除掩码），最小化等权 ln(C) 残差；拟合不受坐标轴显示范围影响。γ 是该模型的拟合参数，不自动等同全谱能隙。 |
| FSA 决策 | [Turner 2018](../literature/Turner_2018_Weak_ergodicity_breaking.md) Eqs. (3)–(5) → `construct_fsa_eigensystem`：H+ 降低偶位激发、升高奇位空位，构造 L+1 层；hopping 求和止于 L−1。本项目增加 `-m〈ΣZ〉` 对角项；先构造全空间 FSA 再投影，保留权重 >1/2 的态并归一化。FSA 是近似，不把候选态当精确 scar。 |
| 匹配与统计 | 扫描 `matched_scar_indices` 对每个 FSA 态独立取最大重叠；`tracked_scar_indices` 从 m=0 独立追踪，允许重复，不是一一分配。能级统计先按对称性块取中央 4/5、局域展开（window=5），丢弃间隙 ≤1e-8 后归一化，再合并分布；不直接对拼接谱求间距。 |

[Choi 2019](../literature/Choi_2019_Emergent_SU2_Dynamics_and_Perfect_Quantum_Many_Body_Scars.md) 的 emergent SU(2)/复苏机制用于解释 FSA；当前 `-mΣZ` 不是其完美复苏形变的实现。`m=0.655` 是扫描中特别采样的点，不是这段代码独立确定的临界点。长寿命振荡、低纠缠异常态或幂律拟合都不能单独证明 QGP，见 [共同判据](../physics/criticality/PHYSICS.md)。

[manybodyscars 历史形变](manybodyscars.md) 使用两格点平移和交错场，与这里的一格点平移/均匀 m 不同。
