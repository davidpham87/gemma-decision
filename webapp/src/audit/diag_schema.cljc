(ns audit.diag-schema
  "Portable CLJ/Babashka + CLJS Malli schemas for APO Diagnostic & Policy
   audit bundles. All maps are open ({:closed false}) per Rich Hickey's
   Spec-ulation accretion discipline: unknown keys are preserved and
   optional fields remain nil-tolerant for legacy bundles."
  (:require [malli.core :as m]
            [malli.error :as me]))

(def schema-version "1.0")

(defn- finite-num?
  [x]
  (and (number? x)
       #?(:clj (Double/isFinite (double x))
          :cljs (js/isFinite x))))

(def FiniteNum
  [:and
   [:or :int [:double {:gen/infinite? false :gen/NaN? false}]]
   [:fn {:error/message "should be a finite number"} finite-num?]])

(def MapKey
  [:or :string :keyword])

(def OpenMap
  [:map {:closed false}])

(def RowProvenance
  [:map {:closed false}
   [:row_idx :int]
   [:native_id {:optional true} [:maybe :string]]
   [:source_key {:optional true} [:maybe :string]]
   [:content_hash {:optional true} [:maybe :string]]])

(def ChildAgg
  [:map {:closed false}
   [:op [:enum "mean" "max" "min" "logsumexp"
         "noisy_or" "top_k_mean" "linear"
         "rel_mean" "rel_noisy_or"]]
   [:params {:optional true} [:maybe OpenMap]]])

(def EvidentialTriplet
  [:map {:closed false}
   [:p {:optional true} [:maybe FiniteNum]]
   [:r {:optional true} [:maybe FiniteNum]]
   [:u {:optional true} [:maybe FiniteNum]]
   [:b {:optional true} [:maybe FiniteNum]]
   [:d {:optional true} [:maybe FiniteNum]]
   [:p_hat {:optional true} [:maybe FiniteNum]]])

(def JudgmentNode
  [:map {:closed false}
   [:kind [:enum "positive_description" "contrastive_head" "rubric"]]
   [:question {:optional true} [:maybe :string]]
   [:semantic_label {:optional true} [:maybe :string]]
   [:modality {:optional true} [:maybe :string]]
   [:formula {:optional true} [:maybe :string]]
   [:pos {:optional true} [:maybe [:vector :string]]]
   [:neg {:optional true} [:maybe [:vector :string]]]
   [:irrel {:optional true} [:maybe [:vector :string]]]
   [:relevance_node {:optional true} [:maybe :string]]
   [:pos_label {:optional true} [:maybe :string]]
   [:neg_label {:optional true} [:maybe :string]]
   [:temperature {:optional true} [:maybe FiniteNum]]
   [:children {:optional true} [:maybe [:vector :string]]]
   [:child_agg {:optional true} [:maybe ChildAgg]]
   [:chunk_agg {:optional true} [:maybe ChildAgg]]
   [:training_evidence {:optional true} [:maybe OpenMap]]])

(def Policy
  [:map {:closed false}
   [:policy_id :string]
   [:version {:optional true} [:maybe :int]]
   [:parent_version {:optional true} [:maybe :int]]
   [:description {:optional true} [:maybe :string]]
   [:judgments [:map-of MapKey JudgmentNode]]
   [:decisions {:optional true} [:maybe OpenMap]]])

(def DecisionTree
  [:map {:closed false}
   [:max_depth :int]
   [:min_leaf {:optional true} [:maybe :int]]
   [:eta FiniteNum]
   [:children_left [:vector :int]]
   [:children_right [:vector :int]]
   [:feature_names [:vector [:maybe :string]]]
   [:feature_idx {:optional true} [:maybe [:vector :int]]]
   [:threshold [:vector FiniteNum]]
   [:deltas [:vector FiniteNum]]
   [:n_samples_node [:vector :int]]])

(def QuadrantStats
  [:map {:closed false}
   [:count :int]
   [:share_pct {:optional true} [:maybe FiniteNum]]
   [:gold_pos_rate {:optional true} [:maybe FiniteNum]]
   [:fp {:optional true} [:maybe :int]]
   [:fn {:optional true} [:maybe :int]]])

(def Node2x2
  [:map {:closed false}
   [:node_id :string]
   [:train_mid {:optional true} [:maybe FiniteNum]]
   [:train_span95 {:optional true} [:maybe FiniteNum]]
   [:quadrants [:map-of MapKey QuadrantStats]]])

(def LooAuditRow
  [:map {:closed false}
   [:node_id :string]
   [:rank {:optional true} [:maybe :int]]
   [:kind {:optional true} [:maybe :string]]
   [:semantic_label {:optional true} [:maybe :string]]
   [:delta_test_roc_auc {:optional true} [:maybe FiniteNum]]
   [:delta_test_log_loss {:optional true} [:maybe FiniteNum]]
   [:delta_test_f1 {:optional true} [:maybe FiniteNum]]
   [:n_flips_test {:optional true} [:maybe :int]]
   [:rescued {:optional true} [:maybe :int]]
   [:hurt {:optional true} [:maybe :int]]
   [:net_impact {:optional true} [:maybe :int]]
   [:counterfactual_examples {:optional true} [:maybe [:vector OpenMap]]]])

(def ContributionRow
  [:map {:closed false}
   [:node_id :string]
   [:score FiniteNum]
   [:train_median {:optional true} [:maybe FiniteNum]]
   [:ablation_delta_logit {:optional true} [:maybe FiniteNum]]
   [:ablation_delta_prob {:optional true} [:maybe FiniteNum]]
   [:relevance {:optional true} [:maybe FiniteNum]]
   [:uncertainty {:optional true} [:maybe FiniteNum]]
   [:belief {:optional true} [:maybe FiniteNum]]
   [:disbelief {:optional true} [:maybe FiniteNum]]])

(def TreePathStep
  [:map {:closed false}
   [:node :int]
   [:feature :string]
   [:score FiniteNum]
   [:threshold FiniteNum]
   [:direction :string]])

(def TreeTrace
  [:map {:closed false}
   [:step {:optional true} [:maybe :int]]
   [:leaf_id :int]
   [:logit_delta FiniteNum]
   [:path [:vector TreePathStep]]])

(def CelClause
  [:map {:closed false}
   [:role :string]
   [:feature :string]
   [:score FiniteNum]
   [:threshold FiniteNum]
   [:fired :boolean]
   [:param {:optional true} [:maybe :string]]])

(def SampleExplanation
  [:map {:closed false}
   [:row_idx :int]
   [:native_id {:optional true} [:maybe :string]]
   [:source_key {:optional true} [:maybe :string]]
   [:content_hash {:optional true} [:maybe :string]]
   [:sample_text {:optional true} [:maybe :string]]
   [:sublabels {:optional true} [:maybe [:vector :string]]]
   [:status {:optional true} [:maybe [:enum "TP" "TN" "FP" "FN"]]]
   [:verdict {:optional true} [:maybe :string]]
   [:y_true {:optional true} [:maybe :int]]
   [:pred {:optional true} [:maybe :int]]
   [:prob {:optional true} [:maybe FiniteNum]]
   [:tau {:optional true} [:maybe FiniteNum]]
   [:logit {:optional true} [:maybe FiniteNum]]
   [:relevance {:optional true} [:maybe FiniteNum]]
   [:uncertainty {:optional true} [:maybe FiniteNum]]
   [:belief {:optional true} [:maybe FiniteNum]]
   [:disbelief {:optional true} [:maybe FiniteNum]]
   [:contributions {:optional true} [:maybe [:vector ContributionRow]]]
   [:tree_traces {:optional true} [:maybe [:vector TreeTrace]]]
   [:cel_trace {:optional true} [:maybe [:vector CelClause]]]])

(def FpFnSample
  [:map {:closed false}
   [:row_idx :int]
   [:native_id {:optional true} [:maybe :string]]
   [:content_hash {:optional true} [:maybe :string]]
   [:sample_text {:optional true} [:maybe :string]]
   [:sublabels {:optional true} [:maybe [:vector :string]]]
   [:prob {:optional true} [:maybe FiniteNum]]
   [:tau {:optional true} [:maybe FiniteNum]]])

(def VibeDiagnosis
  [:map {:closed false}
   [:fp_root_causes {:optional true} [:maybe [:vector :string]]]
   [:fn_root_causes {:optional true} [:maybe [:vector :string]]]
   [:refinement_rationale {:optional true} [:maybe :string]]
   [:proposed_refinement {:optional true} [:maybe [:or :string OpenMap]]]])

(def RoundReviewSlot
  [:map {:closed false}
   [:slot_idx :int]
   [:cache_key {:optional true} [:maybe :string]]
   [:cache_source {:optional true} [:maybe :string]]
   [:input_tokens {:optional true} [:maybe :int]]
   [:cached_input_tokens {:optional true} [:maybe :int]]
   [:cost_usd {:optional true} [:maybe FiniteNum]]
   [:action {:optional true} [:maybe :string]]
   [:target_node {:optional true} [:maybe :string]]
   [:target_rubric {:optional true} [:maybe :string]]
   [:prompt_pair_id {:optional true} [:maybe :string]]
   [:cited_native_ids {:optional true} [:maybe [:vector :string]]]
   [:rationale {:optional true} [:maybe :string]]])

(def RoundSummary
  [:map {:closed false}
   [:round_idx :int]
   [:n_reviews :int]
   [:n_live_or_cached {:optional true} [:maybe :int]]
   [:n_unique_proposals {:optional true} [:maybe :int]]
   [:winner_slot {:optional true} [:maybe :int]]
   [:kv_hit_pct {:optional true} [:maybe FiniteNum]]
   [:cost_usd {:optional true} [:maybe FiniteNum]]])

(def XgbStageBench
  [:map {:closed false}
   [:n_features {:optional true} [:maybe :int]]
   [:val {:optional true} [:maybe OpenMap]]
   [:test {:optional true} [:maybe OpenMap]]])

(def XgbBenchmarks
  [:map {:closed false}
   [:xgb_embeddings {:optional true} [:maybe XgbStageBench]]
   [:xgb_questions {:optional true} [:maybe XgbStageBench]]
   [:xgb_prompt_only {:optional true} [:maybe XgbStageBench]]])

(def FpFnAnalysis
  [:map {:closed false}
   [:judge_model {:optional true} [:maybe :string]]
   [:n_fp_train {:optional true} [:maybe :int]]
   [:n_fn_train {:optional true} [:maybe :int]]
   [:fp_samples {:optional true} [:maybe [:vector FpFnSample]]]
   [:fn_samples {:optional true} [:maybe [:vector FpFnSample]]]
   [:vibe_diagnosis {:optional true} [:maybe VibeDiagnosis]]
   [:round_reviews {:optional true} [:maybe [:vector RoundReviewSlot]]]
   [:round_summary {:optional true} [:maybe RoundSummary]]])

(def IterationRecord
  [:map {:closed false}
   [:iteration :int]
   [:version {:optional true} [:maybe :int]]
   [:op {:optional true} [:maybe :string]]
   [:target {:optional true} [:maybe :string]]
   [:accepted {:optional true} [:maybe :boolean]]
   [:metrics {:optional true} [:maybe OpenMap]]
   [:fp_fn_analysis {:optional true} [:maybe FpFnAnalysis]]])

(def BundleMeta
  [:map {:closed false}
   [:dataset_id :string]
   [:title {:optional true} [:maybe :string]]
   [:domain {:optional true} [:maybe :string]]
   [:n_iters {:optional true} [:maybe :int]]
   [:n_accepted_iters {:optional true} [:maybe :int]]
   [:vibe_reviews_completed {:optional true} [:maybe :int]]
   [:obs_verification {:optional true} [:maybe OpenMap]]
   [:vibe_cache_summary {:optional true} [:maybe OpenMap]]])

(def CelSpec
  [:map {:closed false}
   [:expression {:optional true} [:maybe :string]]
   [:verify_exact_diff {:optional true} [:maybe :int]]
   [:feature_names {:optional true} [:maybe [:vector :string]]]])

(def AuditBundle
  [:map {:closed false}
   [:meta BundleMeta]
   [:v0_policy Policy]
   [:final_policy Policy]
   [:residual_trees {:optional true} [:maybe [:vector DecisionTree]]]
   [:cel {:optional true} [:maybe CelSpec]]
   [:xgb_benchmarks {:optional true} [:maybe XgbBenchmarks]]
   [:node_2x2 {:optional true} [:maybe [:vector Node2x2]]]
   [:loo_audit {:optional true} [:maybe [:vector LooAuditRow]]]
   [:iterations {:optional true} [:maybe [:vector IterationRecord]]]
   [:sample_explanations {:optional true}
    [:maybe [:vector SampleExplanation]]]])

(def registry-map
  {:RowProvenance RowProvenance
   :ChildAgg ChildAgg
   :EvidentialTriplet EvidentialTriplet
   :JudgmentNode JudgmentNode
   :Policy Policy
   :DecisionTree DecisionTree
   :QuadrantStats QuadrantStats
   :Node2x2 Node2x2
   :LooAuditRow LooAuditRow
   :ContributionRow ContributionRow
   :TreePathStep TreePathStep
   :TreeTrace TreeTrace
   :CelClause CelClause
   :SampleExplanation SampleExplanation
   :FpFnSample FpFnSample
   :VibeDiagnosis VibeDiagnosis
   :RoundReviewSlot RoundReviewSlot
   :RoundSummary RoundSummary
   :XgbStageBench XgbStageBench
   :XgbBenchmarks XgbBenchmarks
   :FpFnAnalysis FpFnAnalysis
   :IterationRecord IterationRecord
   :BundleMeta BundleMeta
   :CelSpec CelSpec
   :AuditBundle AuditBundle})

(defn schema-registry
  "Returns map of named Malli schemas for CLI and UI introspection."
  []
  registry-map)

(defn- format-error
  [err]
  {:path (vec (:in err))
   :message (me/error-message err)
   :schema (m/type (:schema err))})

(defn- validate-with
  [schema value]
  (if-let [expl (m/explain schema value)]
    (let [errs (mapv format-error (:errors expl))]
      {:ok? false
       :error-count (count errs)
       :errors errs
       :schema-version schema-version})
    {:ok? true
     :error-count 0
     :errors []
     :schema-version schema-version}))

(defn explain-bundle
  "Returns humanized Malli explanation for an audit bundle, or nil if valid."
  [bundle]
  (some-> (m/explain AuditBundle bundle)
          me/humanize))

(defn validate-bundle
  "Validates an audit bundle against AuditBundle (open-map accretion-safe)."
  [bundle]
  (validate-with AuditBundle bundle))

(defn validate-policy
  "Validates a policy map against Policy."
  [policy]
  (validate-with Policy policy))

(defn validate-judgment-node
  "Validates a single judgment node against JudgmentNode."
  [node]
  (validate-with JudgmentNode node))
