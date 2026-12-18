# Stop Shining Three Flashlights Down the Same Hallway: A Practical Guide to Orthogonality

*How a 90-degree angle fixes stubborn classifier blind spots, keeps working predictions intact, and saves your policy from asking the same question three times in a trench coat.*

---

## 1. What Is Orthogonality?

Two vectors are **orthogonal** when they meet at a 90-degree angle.
In plain math, their dot product equals zero:

$$
\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{n} u_i v_i = 0
$$

Think of a street map.
North-South and East-West are orthogonal.
Walking three blocks east does not change how far north you are.
That independence is the whole superpower of orthogonality.

Now think about a machine-learning policy that scores text using semantic questions.
Suppose your first question asks, *"Does this comment contain a swear word?"*
Then your optimizer gets excited and adds two more questions: *"Does this comment use vulgar language?"* and *"Does this comment include profanity?"*

You now pay three times the compute to shine three flashlights down the exact same hallway.
The hallway is now bright enough to perform surgery.
Meanwhile, every other room in the house stays pitch black.

![Collinear Questions vs Orthogonal Axes](assets/orth_fig1_searchlights.png)

Look at **Figure 1**.
In Panel A, all three beams point in nearly the same direction.
They flag *"You are fucking retarded"* as anger, which is right.
They also flag *"Hell yeah I got the 420 upvote"* and *"Fcking disgusting."* as anger, which is wrong.
And they completely miss *"Tell your husband. Its lies by omissions."* because it has zero swear words.

In Panel B, we rotate the second axis to 90 degrees: **Hostile Attack vs. Praise**.
Suddenly the map splits into four clean quadrants.
Profanity measures **intensity**.
The perpendicular axis measures **polarity and intent**.
Neither axis steps on the other's shoes.

---

## 2. How to Measure New Information: Subtract the Shadow

Real text questions are rarely born at a clean 90-degree angle.
A new candidate question almost always overlaps a little with the questions you already ask.

So how do we find out how much **genuinely new** information a candidate adds?
We use **Gram-Schmidt orthogonalization**.
The name sounds like a German law firm, but the recipe takes two lines of arithmetic:

1. **Cast a shadow.** Project the candidate vector $\mathbf{v}$ onto your existing unit axis $\mathbf{u}$:

$$
\operatorname{proj}_{\mathbf{u}}(\mathbf{v}) = (\mathbf{v} \cdot \mathbf{u})\,\mathbf{u}
$$

2. **Subtract the shadow.** Whatever survives stands strictly perpendicular to $\mathbf{u}$:

$$
\mathbf{v}_{\perp} = \mathbf{v} - \operatorname{proj}_{\mathbf{u}}(\mathbf{v})
$$

Now divide the surviving length by the original length to get the **orthogonality ratio**:

$$
\text{orth}(\mathbf{v}) = \frac{\|\mathbf{v}_{\perp}\|}{\|\mathbf{v}\|} \in [0, 1]
$$

![Gram-Schmidt Shadow Subtraction and Real GoEmotions Orthogonality Ratios](assets/orth_fig2_gram_schmidt.png)

Look at **Figure 2**.
If $\text{orth}(\mathbf{v}) \approx 0.03$, your candidate is a duplicate wearing a fake mustache.
Drop it.
If $\text{orth}(\mathbf{v}) \ge 0.80$, your candidate opens a genuinely new dimension.

In Panel B, you can see real orthogonality ratios measured on 43,410 GoEmotions training comments:
- A duplicate profanity prompt keeps just **0.033** (96.7% redundant).
- `q_swear_adj_positive_polarity` (*"Does the swear + adjective stay positive?"*) keeps **0.546**.
- `q_intent_societally_favored` (*"Does the comment condemn injustice or defend victims?"*) keeps **0.818**.
- A False-Negative cluster head (`ch_cl_i10_fn0_humor_meme`) keeps **0.900**.

---

## 3. A Complete Worked Example (Grab a Napkin)

Let us work through every number by hand on **four real comments** from our GoEmotions test split:

| ID | Real GoEmotions Comment | Gold Label ($y$) | Base $q_1$: Swears? ($\mathbf{f}_1$) | Base $P(\text{Anger})$ ($p_0$) | Residual $r = y - p_0$ | Base Outcome |
|---|---|---:|---:|---:|---:|---|
| **A** | `"You are fucking retarded"` | `1` (Anger) | `0.90` | `0.70` | `+0.30` | True Positive (Keep!) |
| **B** | `"Hell yeah I got the 420 upvote"` | `0` (Excitement) | `0.90` | `0.70` | `-0.70` | **False Positive** |
| **C** | `"Fcking disgusting."` | `0` (Disgust) | `0.90` | `0.70` | `-0.70` | **False Positive** |
| **D** | `"Tell your husband. Its lies by omissions."` | `1` (Anger) | `0.10` | `0.20` | `+0.80` | **False Negative** |

Notice the base policy's log-loss across these four comments:

$$
\mathcal{L}_0 = -\frac{1}{4}\bigl[\ln(0.70) + \ln(0.30) + \ln(0.30) + \ln(0.20)\bigr] = \mathbf{1.093}
$$

The model gets only 1 out of 4 right.
Worse, look at the residual vector $\mathbf{r} = [+0.30,\; -0.70,\; -0.70,\; +0.80]$.
Every negative entry screams *"you over-fired on non-angry profanity!"*
Every positive entry screams *"you missed quiet hostility!"*

### Step 1: Center the Existing Question $\mathbf{f}_1$

Subtract the mean (`0.70`) from $\mathbf{f}_1 = [0.90, 0.90, 0.90, 0.10]$:

$$
\tilde{\mathbf{f}}_1 = [+0.20,\; +0.20,\; +0.20,\; -0.60], \qquad \|\tilde{\mathbf{f}}_1\|^2 = 0.04 + 0.04 + 0.04 + 0.36 = \mathbf{0.48}
$$

### Step 2: Test a Redundant Candidate ($q_{\text{dup}}$: "Vulgar language?")

Suppose $q_{\text{dup}}$ scores `[0.88, 0.85, 0.86, 0.12]`.
After centering and subtracting its shadow on $\tilde{\mathbf{f}}_1$, almost nothing survives:

$$
\text{orth}(q_{\text{dup}}) = \mathbf{0.033}
$$

It cannot tell Comment A (*"fucking retarded"*) apart from Comment B (*"Hell yeah"*).
Our fourth flashlight down the same hallway fails before it even reaches the decision tree.

### Step 3: Test an Orthogonal Candidate ($q_2$: "Direct hostile attack vs. praise or revulsion")

Now score the same four comments on $q_2$:

$$
\mathbf{f}_2 = [0.90,\; 0.10,\; 0.20,\; 0.70]
$$

1. **Center $\mathbf{f}_2$** (mean is `0.475`):

$$
\tilde{\mathbf{f}}_2 = [+0.425,\; -0.375,\; -0.275,\; +0.225], \qquad \|\tilde{\mathbf{f}}_2\| = \mathbf{0.669}
$$

2. **Compute the shadow weight $\alpha$ on $\tilde{\mathbf{f}}_1$:**

$$
\tilde{\mathbf{f}}_2 \cdot \tilde{\mathbf{f}}_1 = (0.425)(0.20) + (-0.375)(0.20) + (-0.275)(0.20) + (0.225)(-0.60) = \mathbf{-0.180}
$$

$$
\alpha = \frac{\tilde{\mathbf{f}}_2 \cdot \tilde{\mathbf{f}}_1}{\|\tilde{\mathbf{f}}_1\|^2} = \frac{-0.180}{0.48} = \mathbf{-0.375}
$$

3. **Subtract the shadow:**

$$
\mathbf{f}_{2,\perp} = \tilde{\mathbf{f}}_2 - (-0.375)\,\tilde{\mathbf{f}}_1 = [\mathbf{+0.50},\; \mathbf{-0.30},\; \mathbf{-0.20},\; \mathbf{0.00}]
$$

4. **Check orthogonality by hand:**

$$
\mathbf{f}_{2,\perp} \cdot \tilde{\mathbf{f}}_1 = (+0.50)(0.20) + (-0.30)(0.20) + (-0.20)(0.20) + (0.00)(-0.60) = 0.10 - 0.06 - 0.04 + 0 = \mathbf{0.000}
$$

Exact zero. Not approximately zero. **Exact zero.**

5. **Check how much new signal survived:**

$$
\text{orth}(q_2) = \frac{\|\mathbf{f}_{2,\perp}\|}{\|\tilde{\mathbf{f}}_2\|} = \frac{\sqrt{0.50^2 + (-0.30)^2 + (-0.20)^2}}{0.669} = \frac{0.6164}{0.6690} = \mathbf{0.921}
$$

Over **92%** of $q_2$ is brand-new information.
Better still, check its dot product with the residual vector $\mathbf{r}$:

$$
\mathbf{f}_{2,\perp} \cdot \mathbf{r} = (+0.50)(+0.30) + (-0.30)(-0.70) + (-0.20)(-0.70) + (0)(+0.80) = \mathbf{+0.50}
$$

It pushes Comment A up, pulls False Positives B and C sharply down, and pairs with $q_2$'s direct signal to lift False Negative D.

![Step-by-Step 4-Comment Worked Example](assets/orth_fig3_worked_example.png)

### Step 4: Apply a Stability-Preserving Update

In **Figure 3**, we add $q_2$ through a damped log-odds update instead of ripping out the whole tree.
Look at what happens to the four probabilities:

- **A** (`"fucking retarded"`, $y=1$): `0.70 -> 0.91` (stays True Positive — **preserved!**)
- **B** (`"Hell yeah..."`, $y=0$): `0.70 -> 0.19` (**FP flipped to TN!**)
- **C** (`"Fcking disgusting."`, $y=0$): `0.70 -> 0.24` (**FP flipped to TN!**)
- **D** (`"Tell your husband..."`, $y=1$): `0.20 -> 0.72` (**FN flipped to TP!**)

Log-loss drops from **1.093 to 0.227** (a **79% reduction**), and we broke **zero** previously correct calls.

---

## 4. Why Orthogonality Alone Is Not Enough (And What Happens in Real Data)

Here is the honest caveat every engineer learns the hard way.
A vector can be **100% orthogonal** to your current policy and still be **100% useless**.

Ask an anger classifier, *"Does this Reddit comment mention a 1998 Honda Civic?"*
Its orthogonality ratio is roughly **0.99**.
Its correlation with anger residuals is **0.00**.
You just discovered a brand-new perpendicular room full of empty cardboard boxes.

That is why effective Orthogonal Residual Optimization pairs **three guards together**:

1. **Domain-scoped orthogonal direction:** Project the residual gradient $\mathbf{X}^\top (\mathbf{y} - \mathbf{p})$ perpendicular to the existing policy basis $\mathbf{B}$, then search only within GoEmotions-domain prompts and topic clusters.
2. **Residual alignment:** Rank candidates by $|\operatorname{corr}(\mathbf{f}_{\perp},\, \mathbf{r})|$ so every new axis explains actual mistakes, not random trivia.
3. **Newton-damped residual steps:** Update predictions in log-odds space using small, Hessian-regularized leaf steps ($\eta = 0.30,\; \lambda = 15.0$) instead of refitting a greedy tree from scratch.

We tested this exact recipe on **54,263 GoEmotions comments** (`43,410 train / 5,426 val / 5,427 locked test`) using 256-dimensional `EmbeddingGemma-2` vectors.

![Real GoEmotions 50-Iteration ROC-AUC and Stability Results](assets/orth_fig4_real_goemotions.png)

Look at **Figure 4**.
- **Panel A** tracks our 50-iteration Prosocial, Topic, Swear-Polarity, and 10-Iteration Cluster run starting from `policies/goemotions_anger_v50.json`.
  - Adding `q_swear_adj_positive_polarity` (`orth = 0.546`), `q_intent_societally_favored` (`orth = 0.818`), and cluster-guided orthogonal heads (`orth = 0.838–0.900`) lifts locked Test ROC-AUC from **0.90811 -> 0.91263** and cuts Test Log-Loss from **0.10410 -> 0.10310**.
  - Because each judgment is a pure Struct-of-Arrays (SoA) column, unchanged questions hit an in-memory cache **97.4%** of the time, cutting per-iteration scoring from **169.6 ms to 5.34 ms** (**118.7x median speedup**).
- **Panel B** shows why damping matters just as much as orthogonality.
  - When we retrained trees freely without Newton damping (`Train-Overfit Unconstrained`), the model caused **124 regressions** on previously correct test comments and *worsened* Test Log-Loss to **0.10728**.
  - With orthogonal residual axes plus Newton damping (`Val-Gated Orth + Newton` and `Train-Overfit Orth + Newton`), regressions dropped to **2–3 total** across 5,427 test documents — keeping **99.98%** of correct predictions intact.

---

## 5. Three Rules to Take Back to Your Own Models

1. **Measure the shadow before adding a feature.** Run Gram-Schmidt against your active feature columns. If `orth < 0.20`, you are paying for another flashlight in the same hallway.
2. **Pair orthogonality with residual alignment.** Require both high `orth` (new direction) and real correlation with $\mathbf{y} - \mathbf{p}$ (fixes actual errors).
3. **Update gently so yesterday's wins survive.** Use small Newton-damped log-odds steps (or stability gates) so adding a new semantic dimension does not knock over 124 things that already worked.

---

### Reproducibility Links

- Core Gram-Schmidt & Newton-damped residual helpers: [`scripts/_orth_residual_apo.py`](../scripts/_orth_residual_apo.py)
- 50-iteration Prosocial / Topic / Swear + 10-Iter FN/FP Cluster APO runner: [`scripts/apo_prosocial_topic_50iter.py`](../scripts/apo_prosocial_topic_50iter.py)
- Figure generator script: [`scripts/generate_orthogonality_blog_figures.py`](../scripts/generate_orthogonality_blog_figures.py)
