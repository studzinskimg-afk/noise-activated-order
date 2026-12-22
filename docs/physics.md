# When Noise Activates Quantum Control of Order

Suppose you can call the same unknown gate twice. You can store quantum information, process the first output before the second call and make a joint measurement at the end. **What can you gain by also controlling which box acts first?**

For two ideal copies of the gate, both routes produce the same amplitude when they use the same intermediate operation. Noise in the boxes can make the amplitudes different. Interfering the routes then gives a sign, $+$ or $-$. A useful sign tells you something about **which final operation to apply**.

Here is one way to see why the distinction matters. In a qubit task at visibility $v=3/4$, a detector reveals the true sign half the time and otherwise says “unknown”. Keeping that third outcome improves the probability of reading a bit by **1.20 percentage points** over the best fixed-order circuit. Replacing “unknown” by a fair guess gives signs that are correct 75% of the time and **zero improvement**, even after optimizing the entire circuit.

This guide develops that example, explains why inversion behaves differently and shows how to read a numerical claim of advantage. It assumes familiarity with density matrices and quantum channels. The [optimization section](#how-to-read-an-optimization) introduces the Choi conventions used here.

To follow a particular calculation, jump to the [bit detector example](#worked-example-at-visibility-three-quarters), [correlated failures](#correlated-failures-and-a-fixed-circuit), [bounds and numerical evidence](#which-numbers-prove-a-gain) or [exercises](#short-exercises-with-solutions).

## The experiment

Draw $U$ once from the uniform (Haar) distribution on $\mathrm{SU}(d)$. Each labeled box implements the channel

$$
\mathcal N_{U,v}(\rho)=vU\rho U^\dagger+(1-v)\operatorname{Tr}(\rho)\frac{I_d}{d}.
$$

The **visibility** $v$ is the probability of applying the ideal gate in this mixture. At $v=0$ the box replaces its input by the maximally mixed state. In the main experiment the two replacement events are independent given $U$. Both boxes use the **same** $U$. The circuit knows the law of the experiment, while $U$ and the replacement events remain hidden. Auxiliary operations and memory are ideal except for the specified sign readout.

We ask two questions.

| Task | Input and required output | Score |
| --- | --- | --- |
| Inversion, $d\ge 2$ | Accept any input and return an approximation to the channel $\rho\mapsto U^\dagger\rho U$ | Mean entanglement fidelity $F$ |
| Bit readout, $d=2$ | Receive $U\lvert j\rangle$ before either call, for a uniform bit $j$. Return a guess for $j$ | Mean probability of a correct guess $S$ |

For inversion, feed one half of a normalized maximally entangled pair through the circuit. Compare the joint output with the pure state that applying $U^\dagger$ to that half would have produced. Average the overlap over $U$. Every run counts, including both sign outcomes and every detector failure.

Bit readout allows the circuit to sacrifice the output quantum state. The distinction survives at $v=1$. An optimal fixed-order qubit inverter has $F_B=3/4$ and gives $5/6$ success when followed by a computational-basis measurement. A circuit optimized directly for the bit reaches $(2+\sqrt 3)/4\simeq 0.9330$. Timing also matters. If the data qubit arrives **after both calls**, all three circuit classes below give only $1/2+v/3$ for the bit.

## What is the benchmark?

| Class | Allowed processing |
| --- | --- |
| A, parallel | Prepare both box inputs before accessing either output. Keep memory and decode jointly. |
| B, fixed order | Use the first output and arbitrary retained memory to prepare the second input. Decode jointly. |
| C, quantum control of order | Coherently route the calls in opposite orders. Allow a joint final operation including the order register. |
| D, general deterministic processes | Impose positivity and process normalization. This gives a separate mathematical benchmark that can exceed C. |

Our primary comparison is **C versus B**, or a partially informed decoder versus B. Beating parallel calls alone leaves open whether an ordinary sequential circuit can do as well. In these exchange-invariant tasks, classical control of which box goes first has the same optimum as B. Relabel the two boxes in the branch that uses the reverse order, then add the two contributions. This preserves the score and gives a deterministic forward sequence.

A further distinction concerns the operation **between** calls. In the qubit inversion model a switch with only fixed target unitaries between calls and isolated bypass memory obeys

$$
F_{\rm switch}\le \frac14+\frac{2v}{5}
< F_A=\frac14+\frac{1+\sqrt5}{8}v
\quad (0<v\le1).
$$

Here the wrapper can retain arbitrary memory that stays isolated between the calls. Class C permits the first output to interact with memory. One realization of the optimal qubit inverter stores the input, sends half of a singlet through the first gate and uses the stored input and first output to control an operation on the singlet partner. This realization uses four working qubits just before the second call for $0<v<1$, excluding target and control. That count describes this construction.

## What the sign tells the decoder

![A common preparation routes two calls in opposite orders. A measurement of the control and a retained quantum register feed the decoder. Plots compare gains and detector thresholds for inversion and bit readout.](../figures/order.png)

Panel (a) shows the registers. Panels (b) and (c) give the gains and sign-error tolerances after optimizing separately at each visibility. Panel (d) compares two ways of handling missing signs.

Prepare the order qubit in $(\lvert0\rangle+\lvert1\rangle)/\sqrt2$. Use the same preparation and intermediate isometry on both paths. Let $V$ denote these two operations together. Keep the final box output and all available memory in $R$.

For Kraus indices $\mu,\nu$ attached to the two **labeled** boxes, let $L_{\mu\nu}$ and $L_{\mu\nu}^{\prime}$ denote the corresponding path amplitudes before decoding. Their middle parts look like $K_\nu V_{\rm mid} K_\mu$ and $K_\mu V_{\rm mid} K_\nu$, with memory identities implicit. Measuring the order qubit in the $+,-$ basis gives

$$
L_{\mu\nu}^{\pm}=\frac{L_{\mu\nu}\pm L'_{\mu\nu}}2.
$$

One factor $1/\sqrt2$ comes from preparing the control, the other from measuring it. **Add or subtract the amplitudes before summing over the Kraus indices.** Attaching the same index to the same box on both routes makes the resulting subchannels independent of the Kraus representation.

When both calls are ideal, $L=L'$ and the minus outcome has zero probability. With one replacement, that replacement occurs before the intermediate operation in one path and after it in the other. The difference can survive. The sign labels parity under exchange of the slots. It does not identify which box failed. At $v=0$ even a nonzero minus probability cannot help recover $U$, since both channels have lost all dependence on it.

### The report and the optimization

The decoder receives only $R$ and a classical report $i$. Given the sign, the report is independent of every other system. Write $r_i=\Pr(i\mid+)$ and $s_i=\Pr(i\mid-)$. Each row in the following table specifies two conditional distributions.

| Detector | Report order | $r$ | $s$ |
| --- | --- | --- | --- |
| Perfect | $+,-$ | $(1,0)$ | $(0,1)$ |
| Symmetric flips | $+,-$ | $(1-e,e)$ | $(e,1-e)$ |
| Flagged erasures | $+,-,?$ | $(\lambda,0,1-\lambda)$ | $(0,\lambda,1-\lambda)$ |
| No information | One constant report | $(1)$ | $(1)$ |

Here $0\le e\le1/2$ and $0\le\lambda\le1$. A symmetric flip also describes a Pauli $Z$ error on the logical order qubit immediately before decoding, while the two orders still have orthogonal labels. Earlier routing errors and noisy auxiliary memories would require separate models.

Let $f_\pm(V,D)$ be the two contributions to the task score for a decoder $D$. They **already include the outcome probabilities**. For either task the optimum has the form

$$
\mathcal F_{\rm det}=\max_V\sum_i\max_{D_i}
\left[r_i f_+(V,D_i)+s_i f_-(V,D_i)\right].
$$

Read the formula from the inside out. For each report choose the best decoder. Add the contributions, then optimize **one shared** $V$. Choosing a separate preparation for each report would let the circuit use future information.

Why do the extreme cases give B and C? Exchange symmetry makes the score insensitive to cross terms between even and odd sectors. For a fixed sequence, both sectors must use a common decoder. If $r=s$, every report asks for that same optimization. With perfect readout the two decoders can be chosen independently. Conversely, averaging a C strategy with its slot exchange preserves the score and gives equal branch weights. The balanced path construction purifies the resulting marginal, so a joint decoder realizes every allowed extension. Measuring the sign suffices because the cross terms contribute zero.

In particular, B and C tie exactly when **some** preparation optimal for C admits a common decoder optimal for both signs. The occurrence of a minus sign alone cannot establish an advantage.

## Why the answer depends on the task

### Inversion

For independent calls and every $d\ge2$,

$$
F_{\rm det}(v)>F_B(v)
\quad\Longleftrightarrow\quad
0<v<1\ \text{and}\ r\ne s .
$$

Any statistical distinction between the reports helps. An optimal ordered preparation can be retained while changing only the decoder. Here are two ways to understand strictness.

**Qubits.** Haar averaging reduces the ordered preparation to two probabilities $x,y$. They are the probabilities that the two box inputs are in the symmetric sector conditional on the past input and first box output being symmetric or antisymmetric, respectively. We use **total** probabilities. In the convention that gives the weight per triplet state, divide these $x,y$ by three.

Set $p=(3x+y)/4$, $q=(x+3y)/4$, $z=\sqrt3(q-p)/2$ and

$$
M=\begin{pmatrix}1-p&-z\\-z&1-q\end{pmatrix},
\qquad N=\begin{pmatrix}q&z\\z&p\end{pmatrix}.
$$

Positivity of a block matrix with diagonal blocks $M,N$ allows a cross block $\sqrt M K\sqrt N$ for any contraction $K$ (largest singular value at most one). Optimizing that block gives a trace norm, the sum of singular values,

$$
T(A,B)=\left\|\sqrt N\operatorname{diag}(A,B)\sqrt M\right\|_1 .
$$

With $A_i=(1+v)r_i$ and $B_i=(1-v)s_i$, the full optimum is

$$
F_{\rm det}=\frac14+\frac v8
\max_{0\le x,y\le1}\left[p+q+2\sum_i T(A_i,B_i)\right].
$$

For a common decoder the sum becomes $T(1+v,1-v)$. The ordered optimization gives $0<x<y<1$ for $0<v<1$. On nonnegative arguments $T^2$ is a quadratic form with determinant

$$
z^2\left(\sqrt{xy}+\sqrt{(1-x)(1-y)}\right)^2>0 .
$$

Thus $T$ acts like a Euclidean length after an invertible linear change of coordinates. The sum of lengths exceeds the length of the sum unless all nonzero pairs $(A_i,B_i)$ point in the same direction. Normalization of the two distributions makes that equality possible only for $r=s$.

**Higher dimensions.** Haar averaging groups the external input with both box outputs and the external output with both box inputs. Each triple decomposes into symmetric, antisymmetric and mixed permutation sectors. In the mixed sectors, positive matrices can be written as tables of inner products. Two pairs of the corresponding Gram vectors are $a,b'$ and $h,b$. Their relative orientation contributes

$$
v(1+v)\langle a,h\rangle+v(1-v)\langle b',b\rangle
$$

to $d^2 F$. One ordered optimum has linearly independent planar vectors $h,b$ with $b'$ a positive combination of both. Rotate $a,b'$ together while holding $h,b$ fixed. The marginal constraints stay unchanged. The odd term has nonzero derivative because $b'$ and $b$ are not parallel. At an ordered optimum the derivative of the sum is zero. A report with $r_i\ne s_i$ weights the two derivatives differently, so one direction of rotation improves its score.

**How large is the gain?** Write $F_e$ for the symmetric-flip optimum. Strict advantage can be very small. For qubits near $v=1$, the gain with perfect readout is asymptotic to $(1-v)/8$. For fixed $0<e<1/2$ it is

$$
F_e-F_B\sim \frac{(1-2e)^2}{36e(1-e)}(1-v)^3 .
$$

The limit is nonuniform in $e$. Substituting $e=0$ in this formula is invalid. For $d\ge3$ the gain at fixed nonzero $e<1/2$ is quadratic in $1-v$ near one. For fixed interior $v$ and large $d$, the gain scales as $d^{-6}$ for that detector and as $d^{-4}$ with perfect readout.

### Bit readout

For each sign let $H_\pm$ be the Haar-averaged difference between the two subnormalized retained states for bits 0 and 1. Given report $i$, the best binary measurement tests the sign of the eigenvalues of $r_i H_+ +s_i H_-$. The resulting score is

$$
S_{\rm det}=\frac12+\frac14\max_V\sum_i\left\|r_iH_++s_iH_-\right\|_1 .
$$

An uncertain report can change the eigenvalues without changing which bit to guess. For example, on a one-dimensional subspace where the two contrasts have values $+3/8$ and $-1/8$, a common decision favors bit 0. With symmetric errors, the report favoring minus has contrast $[3e-(1-e)]/8=(4e-1)/8$. If $e\ge1/4$, the original decision remains optimal there. This scalar illustration explains the mechanism. The full problem also optimizes the preparation.

The actual transition occurs at $v_0\simeq0.688445$, the unique root in $(0,1)$ of

$$
9v_0^4-32v_0^3-74v_0^2-8v_0+49=0 .
$$

- For $0<v\le v_0$, every informative detector helps.
- For $v_0<v<1$, symmetric flips help precisely for $e<e_c(v)$. The threshold decreases from $1/2$ to zero and behaves as $(1-v)/6$ near one.
- Flagged erasures with any $\lambda>0$ help throughout $0<v<1$. A conclusive odd report can change a decision even if it is rare.

### Worked example at visibility three quarters

With $v=3/4$, the optimal bit scores are $S_A=3/4$, $S_B=99/128$ and $S_C=2043/2560$. Perfect readout gains $63/2560$, or about 2.46 percentage points.

For symmetric flips, retaining the ordered preparation stops helping at $e=1/22$. Retaining the preparation optimal for perfect readout gives a first tie at $21/484$. If both can change, one must check whether moving away from the ordered preparation improves the optimized decision. The score is concave in the ordered marginal because we may mix two preparations and keep the mixing record. Thus a positive directional derivative at the ordered point detects an improvement, while nonpositive derivatives in all feasible directions certify optimality there.

For $1/22<e\le1/2$, the derivative test at this visibility reduces to $560u/(484u-21)>187/101$ with $u=e(1-e)$. The left side decreases as $e$ increases. Solving at equality gives the full threshold

$$
e_c=\frac{1-\sqrt{1520/2829}}2\simeq 0.1335 .
$$

For a flagged erasure, maximizing the score reduces to maximizing $10-10t^2+\sqrt3(10+\lambda)t$ over an amplitude $0\le t\le1$. The optimum is $t=\sqrt3(10+\lambda)/20$. Dividing the optimized expression by 64 gives the excess over random guessing. Subtracting $S_B-1/2$ gives

$$
S_{\rm flag}-S_B=\frac{3\lambda(20+\lambda)}{2560}.
$$

At $\lambda=1/2$ this is $123/10240\simeq0.01201$. Replacing each erased sign by a fair guess instead gives $e=(1-\lambda)/2=1/4>e_c$. The best score then ties B. Keeping the erasure flag lets the decoder distinguish reliable reports from guesses.

## Correlated failures and a fixed circuit

### How much does one visibility specify?

The same single-call visibility can describe several two-call experiments. Let hidden classical flags select a product of an ideal gate or complete replacement in each slot. The probabilities of both ideal, only the first ideal, only the second ideal and neither ideal are $(\alpha,\beta,\beta,\delta)$, independent of $U$. Then $\alpha+2\beta+\delta=1$ and $v=\alpha+\beta$. This model specifies a classical mixture of product channels. These probabilities alone do not describe an arbitrary shared quantum environment.

For a fixed circuit let $f_j$ be the unscaled conditional score with $j$ ideal calls, averaging the two locations when $j=1$. Then

$$
\mathcal F_{\rm mix}-f_0=\alpha(f_2-f_0)+2\beta(f_1-f_0).
$$

The baseline $f_0$ is $1/d^2$ for inversion and $1/2$ for bit readout. For $\alpha>0$, set $\tau=\alpha/(\alpha+\beta)$. Comparing coefficients with independent calls at visibility $\tau$ gives

$$
\mathcal F_{\rm mix}-f_0
=(\alpha+\beta)\frac{\mathcal F_{\rm ind}(\tau)-f_0}{\tau}.
$$

Since the same positive factor multiplies every circuit's excess, the identity survives optimization within a class. At $\alpha=0$ the right side becomes $\beta\mathcal F_{\rm ind}'(0^+)$.

Consider three experiments, all with $v=1/2$. The table asks whether there is a strict gain of C over B with perfect readout.

| Two-call law | $(\alpha,\beta,\beta,\delta)$ | Qubit inversion | Qubit bit readout | Inversion for $d\ge3$ |
| --- | --- | --- | --- | --- |
| Both succeed or both fail | $(1/2,0,0,1/2)$ | No | No | No |
| Independent | $(1/4,1/4,1/4,1/4)$ | Yes | Yes | Yes |
| Exactly one failure | $(0,1/2,1/2,0)$ | No | No | Yes |

For qubit inversion and bit readout the perfect-sign condition is $\alpha\beta>0$. In higher-dimensional inversion it is $\beta>0$. The fully antisymmetric sector of three $d$-dimensional systems has dimension $d(d-1)(d-2)/6$. It first appears at $d=3$ and supplies the missing weight in the odd sector of a construction that still attains the optimal score on two ideal calls.

### Can one inverter win for all visibilities?

Pointwise optimization lets us choose a new circuit at each $v$. A **uniform** advantage requires one circuit, including its decoders, to beat B for every $0<v<1$ while B remains calibrated to each $v$.

For qubits, neither task admits such a circuit even with perfect readout. A fixed strategy would have to match the best slope as $v$ rises from zero. For inversion this forces a symmetric preparation with $p=q$, whose best achievable performance is parallel. For the bit the slope constraint likewise leaves at most the parallel score. B strictly exceeds A in the interior.

For inversion in $d\ge3$ with perfect readout, take the fixed circuit with $x=1,y=0$. These probabilities have the same symmetric-pair meaning as in the qubit calculation. With $\epsilon=1/[d(d+2)]$ the construction gives

$$
\begin{aligned}
d^2 F_{\rm fix}&=1+2\alpha+\tfrac32\beta(1+\epsilon),\\
F_{\rm fix}-F_B&\ge\frac{\beta\epsilon}{2d^2}(1-6\epsilon).
\end{aligned}
$$

The first line evaluates one circuit. The second compares that circuit with **every** ordered competitor. It is positive whenever $\beta>0$.

With imperfect readout the decisive quantity for uniform advantage is the probability of certifying odd parity, conditional on odd parity,

$$
\lambda=\sum_{i:r_i=0}s_i.
$$

For pure flagged erasures this equals the reveal probability. For any positive symmetric flip rate in the allowed range it is zero. As $v\to1$, every decoder reached from even parity must attain the perfect-pair score. With flips, both decoders are subject to this constraint. Their remaining score differences come from odd parity, where a fixed-order circuit can simply use the better decoder.

A circuit designed for the detector but independent of $v$ can win throughout the independent-call interval precisely when $\lambda\ge\lambda_c(d)$. Let $F_B^{(1)}$ be the B optimum with exactly one hidden replacement. The threshold is determined by this one ordered score,

$$
\Delta=\frac{d^2 F_B^{(1)}-7/4}{\epsilon}-\frac12,
\qquad
\lambda_c(d)=1-\frac{\epsilon(1/2-\Delta)^2}{6(1+\epsilon)\Delta}.
$$

For qutrits $\lambda_c(3)\simeq0.94179$, permitting about 5.82% flagged erasures. The threshold tends to $13/14$ as $d$ grows. Requiring a strict win for **all** exchangeable flag laws with $\beta>0$, including $\alpha=0$, changes the condition to $\lambda>\lambda_c(d)$.

![A prescribed inverter tolerates fewer unflagged sign flips as visibility tends to one. The best single circuit designed for erasures tolerates a flagged fraction approaching one fourteenth as dimension grows.](../figures/fixed.png)

Panel (a) follows the prescribed circuit until its first tie with B at each visibility. Panel (b) shows the largest flagged erasure rate $1-\lambda_c(d)$ for a circuit that must win across all interior visibilities.

## How to read an optimization

### Choi matrices and normalization

A Choi matrix represents a linear map by its action on matrix units. We use the unnormalized convention

$$
J_{\mathcal E}=\sum_{m,n}\lvert m\rangle\langle n\rvert\otimes\mathcal E(\lvert m\rangle\langle n\rvert).
$$

For a channel, $J_{\mathcal E}\succeq0$ and tracing out the output yields the input identity. A qubit unitary therefore has Choi trace 2. Its Choi matrix divided by 2 is a normalized state. For inversion at general $d$, the entanglement fidelity for a given $U$ is

$$
F_U=\frac{\operatorname{Tr}(J_{\mathcal E_U}J_{U^\dagger})}{d^2}.
$$

The circuit itself has a positive Choi operator $W$ on wires $(P,I_1,O_1,I_2,O_2,F)$, where $P,F$ denote the external input and output and $I_j,O_j$ are the box ports. Here $F$ as a wire label is distinct from the scalar fidelity. Inserting a channel uses the transpose of its **whole slot** Choi matrix in the computational basis. Haar averaging the two transposed insertions and the target gives a score operator $\Omega$ such that $F=\operatorname{Tr}(\Omega W)$.

For qubit inversion $W$ is $64\times64$ with trace 8. At $v=0$, $\Omega=I_{64}/32$, so every normalized strategy yields $8/32=1/4$. For this qubit score the integrand has degree at most three in the matrix entries of $U$ and three in their complex conjugates. Averaging over the 24 projective single-qubit Clifford representatives reproduces the Haar average exactly, up to arithmetic precision.

### Why the trace constraints matter

Let $\mathcal M=\operatorname{Tr}_F W$. In order $1$ then $2$ the constraints are

$$
\begin{aligned}
\mathcal M &= M_2\otimes I_{O_2},\\
\operatorname{Tr}_{I_2} M_2&=M_1\otimes I_{O_1},\\
\operatorname{Tr}_{I_1} M_1&=I_P .
\end{aligned}
$$

The matrices $M_1,M_2$ are positive. These are channel normalization conditions read backward through the circuit. For instance, before the second call the prepared input cannot depend on the second output. That is why $I_{O_2}$ appears.

Keeping all memory purifies $\mathcal M$. Every positive extension with that same marginal can be implemented by a final channel on the purification. For several reports the variables are $W_i\succeq0$ with $\operatorname{Tr}_F W_i=\mathcal M$ **for every** $i$. This is the matrix form of a common preparation. The linear score and positive-matrix constraints define a semidefinite program (SDP). Symmetry reduces its size without losing the optimum because averaging feasible strategies preserves feasibility and the score.

### Which numbers prove a gain?

For a maximization problem a feasible **primal** circuit gives a lower bound. A feasible **dual** certificate gives an upper bound valid for the whole class. To see the direction, suppose a dual operator $Y$ satisfies $Y\otimes I_F\succeq\Omega$. Positivity of $W$ gives

$$
\operatorname{Tr}(\Omega W)\le
\operatorname{Tr}[(Y\otimes I_F)W]
=\operatorname{Tr}(Y\mathcal M).
$$

The remaining dual constraints bound the last expression by a scalar $U_B$ for every allowed B marginal. If a feasible C circuit scores $L_C$, then

$$
F_C-F_B\ge L_C-U_B.
$$

A positive right side certifies an advantage even when neither optimum is known exactly. We call such a circuit a witness of achievable performance. Two feasible circuit scores alone cannot do this. A numerical optimizer may have missed a better B circuit.

Three checks answer different questions.

1. **Feasibility.** Inspect the trace equalities, the smallest eigenvalues of the primal matrices and the dual slacks. Small residuals measure the accuracy of numerical constraints.
2. **Optimality.** Compare feasible lower and upper bounds. Exact certificates can verify the trace identities and positivity after clearing denominators. A requested solver tolerance alone gives no such guarantee.
3. **Strict separation.** Compare a lower bound for the stronger class with an upper bound for the benchmark. For example, with independent phase flips of probability $0.411$ after each qubit gate, a certificate gives $F_C-F_B>3.1\times10^{-11}$. This concerns noise **on the gates** with ideal order readout. It does not determine the minimum over nearby probabilities.

### A causal witness answers a different question

A causal witness is an operator with nonnegative expectation on all causally separable processes in a specified experiment. A negative expectation rules out such a decomposition. A fidelity gain compares performance on one task. A causal inequality instead constrains the probabilities observed by parties with specified inputs and outputs.

For example, consider the slot-symmetric, rotation-averaged **D** optimum for qubit inversion after discarding its final output. With a fixed past input and no reference access, the resulting bipartite process is causally separable. Feed half of a Bell pair into the past and give the other half to the first laboratory. This changes the experiment. The chosen process is now causally nonseparable for $v>v_*\simeq0.074639$, but a bipartite causal inequality can be violated only for $v>3/20$, and a test attaining that threshold exists. These statements allow arbitrary finite local instruments, local ancillas and shared randomness, without additional shared entanglement. The thresholds concern that particular D marginal and reference access.

## Short exercises with solutions

### 1. Convert fidelity units

At $v=3/4$ the qubit inversion scores are approximately $F_B=0.58388783$ and $F_C=0.60331292$. What is the improvement in percentage points? What would the improvement be in mean pure-state gate fidelity?

**Solution.** The difference is $0.01942509$, hence about $1.943$ percentage points. Qubit mean pure-state gate fidelity is $(2F+1)/3$, so its gain is two thirds as large, about $1.295$ percentage points. Dividing by $F_B$ would give a relative improvement, a different quantity.

### 2. Evaluate a qutrit witness

Take exactly one hidden replacement, with each location equally likely. Compute the fixed inverter's score and certified gain for $d=3$.

**Solution.** Here $\alpha=\delta=0$, $\beta=1/2$ and $\epsilon=1/15$. The fixed-circuit formula gives $9F_{\rm fix}=1+(3/4)(16/15)=9/5$, hence $F_{\rm fix}=1/5$. The lower bound on $F_{\rm fix}-F_B$ is $1/900$. Numerically $F_B\simeq0.19843$, consistent with that bound. The witness establishes strictness without needing the numerical value.

### 3. Check the order of the quantifiers

At $v=3/4$ the prescribed fixed qutrit inverter ties B at about $0.6584\%$ symmetric sign error. At $10\%$ error the optimized gain is still about $0.00072$ percentage points. Is there a contradiction?

**Solution.** The first number concerns one prescribed preparation and pair of decoders. The second allows the circuit to be optimized for this $(v,e)$. For any fixed $0<e<1/2$, **for each** interior $v$ there exists a winning circuit. There is no **one** circuit that wins at every interior $v$ for that detector.
