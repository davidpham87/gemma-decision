# Illustrative Domain-Agnostic Examples

Concrete, dataset-independent blueprints showing how to instantiate strictly affirmative positive-terms questionnaires, sibling vetoes, multimodal channels, and `ParameterizedCEL` rules for new domains. Every prompt below passes [`scripts/lint_positive_prompts.py`](../scripts/lint_positive_prompts.py) with **zero negation words**.

When a user asks for examples in their own domain, adapt these blueprints to their vocabulary and validate the resulting JSON bank with `lint_positive_prompts.py`.

---

## Example 1: Customer Support Escalation (Composite Target + Routine Veto)

**Problem**: Route incoming support messages to an urgent escalation queue (composite of *account compromise*, *payment outage*, or *legal threat*), while avoiding false escalations from routine FAQ questions or polite billing inquiries.

```json
[
  {"name": "esc_account_takeover", "group": "compromise",
   "prompt": "Urgent report of unauthorized login, stolen credentials, or suspicious account activity."},
  {"name": "esc_card_stolen", "group": "compromise",
   "prompt": "Customer reporting a lost or stolen payment card requesting an immediate freeze."},
  {"name": "esc_payment_outage", "group": "outage",
   "prompt": "Production checkout failure, repeated declined transactions, or blocked payroll transfer."},
  {"name": "esc_legal_regulator", "group": "legal",
   "prompt": "Formal warning citing legal counsel, regulatory complaint, chargeback, or compliance breach."},
  {"name": "sib_routine_faq", "group": "veto",
   "prompt": "Polite routine question asking about pricing tiers, supported currencies, or account settings."},
  {"name": "sib_feature_request", "group": "veto",
   "prompt": "Constructive customer feedback suggesting a product improvement or cosmetic UI change."},
  {"name": "axis_high_urgency", "group": "axis",
   "prompt": "Panicked time-sensitive plea emphasizing immediate financial impact or active downtime."},
  {"name": "axis_calm_inquiry", "group": "axis",
   "prompt": "Relaxed conversational inquiry checking general documentation or future plans."}
]
```

**Matching Low-DOF CEL Policy (`3` DOF):**
```text
(esc_account_takeover >= op.t_hi || esc_card_stolen >= op.t_hi || esc_legal_regulator >= op.t_hi) ? true :
((esc_payment_outage >= op.t_med && axis_high_urgency >= op.t_med) && sib_routine_faq < op.t_veto)
```

---

## Example 2: Rare Target with Overlapping Siblings (`<5%` Prevalence)

**Problem**: Detect *severe hostility* in informal community comments while separating frequent look-alikes (*mild annoyance*, *calm disagreement*, *playful banter*, *emphatic praise with slang*, *third-person story*).

```json
[
  {"name": "tgt_direct_insult", "group": "target",
   "prompt": "Direct personal attack calling another participant an idiot, fool, or telling them to leave."},
  {"name": "tgt_furious_outburst", "group": "target",
   "prompt": "Heated raging outburst packed with hostile demands, shouting, and aggressive blame."},
  {"name": "sib_mild_gripe", "group": "sibling",
   "prompt": "Everyday mild gripe complaining about a minor inconvenience, slow line, or small glitch."},
  {"name": "sib_calm_disagree", "group": "sibling",
   "prompt": "Measured disagreement challenging a claim with counterarguments and calm reasoning."},
  {"name": "sib_playful_banter", "group": "sibling",
   "prompt": "Lighthearted teasing roast or humorous banter laughing along with a shared joke."},
  {"name": "sib_hype_slang", "group": "sibling",
   "prompt": "Enthusiastic celebration using intense slang to praise an impressive win or achievement."},
  {"name": "sib_third_person_story", "group": "sibling",
   "prompt": "Third-person recount describing how someone else argued or lost their temper earlier."}
]
```

**Recommended Stack**:
- Zero labels: Use `Template D` (2-of-N corroboration + `< op.t_sib` vetoes).
- With `train` labels: Fit compact OOF `fit_sibling_contrast_heads` (`scripts/oof_stack_heads.py`) and gate via `Template E` or un-reweighted exact XGBoost -> C99 CEL.

---

## Example 3: Multimodal Visual + Text Incongruity (Decoupled Channels)

**Problem**: Flag posts where an upbeat caption contrasts with a grim, messy, or broken photo (or verify whether an inspection photo matches a normal-status ticket).

```python
from gemma_decision import CompiledSchema, ContrastQuestion, GemmaEmbedder, MultimodalInput

# Keep prompts strictly affirmative; evaluate text, image, and fused channels explicitly.
questions = {
    "txt_upbeat_praise": ContrastQuestion(
        positive="Enthusiastic praise calling a situation wonderful, flawless, or a huge triumph.",
        negative="Plain factual description reporting damage, failure, or an ordinary daily task.",
    ),
    "img_broken_mess": ContrastQuestion(
        positive="Photo showing visible damage, spilled mess, burnt food, traffic jam, or malfunction.",
        negative="Clean, tidy, scenic, or healthy everyday photograph in normal condition.",
    ),
    "img_clean_normal": ContrastQuestion(
        positive="Well-kept, orderly, cheerful scene matching a genuine celebration or clean product.",
        negative="Chaotic disaster, broken object, warning error screen, or unpleasant mishap.",
    ),
}

# Decoupled scoring: run text-only embeddings on txt_* and image-only embeddings on img_*,
# then combine in CEL:
#   "txt_upbeat_praise >= op.t_txt && img_broken_mess >= op.t_img && img_clean_normal < op.t_veto"
```

---

## Example 4: End-to-End CLI Workflow Using Skill Scripts

```bash
# 1. Audit positive-terms prompt bank (0 negations, 0 duplicates, full group coverage)
python3 skills/train-gemma-decision/scripts/lint_positive_prompts.py \
  artifacts/prompts.json --require-groups compromise outage legal veto

# 2. Generate leak-free 5-fold OOF fitted-head features from cached 256d int8 embeddings
python3 skills/train-gemma-decision/scripts/oof_stack_heads.py \
  --input-npz artifacts/cached_embeddings.npz \
  --embed-key txt --label-key labels --split-key splits \
  --out-npz artifacts/oof_heads.npz

# 3. Compile C99 CEL, tune operating points on val only, verify 0-diff parity on test
python3 skills/train-gemma-decision/scripts/bundle_and_verify_cel.py \
  --scores-npz artifacts/stage2_scores.npz \
  --cel-expr "(f_a >= op.t_main || f_b >= op.t_main) && veto < op.t_veto" \
  --out-json deploy/policy.json
```
