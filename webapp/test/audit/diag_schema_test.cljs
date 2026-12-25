(ns audit.diag-schema-test
  "CLJS test suite verifying audit.diag-schema works identically in
   ClojureScript as in Babashka/Clojure."
  (:require [audit.diag-schema :as ds]
            [cljs.test :refer [deftest is testing]]))

(def valid-policy
  {:policy_id "demo_pol"
   :version 2
   :parent_version 1
   :description "Demo multimodal policy"
   :judgments
   {:pd_a {:kind "positive_description"
           :modality "img"
           :question "Does chart truncate y-axis?"
           :pos ["Truncated axis"]
           :neg ["Origin axis"]
           :temperature 0.05}
    :h_b {:kind "contrastive_head"
          :modality "txt"
          :question "Does caption exaggerate?"
          :pos_label "Exaggerated"
          :neg_label "Neutral"}
    :r_top {:kind "rubric"
            :question "Misleading chart?"
            :children ["pd_a" "h_b"]
            :child_agg {:op "top_k_mean" :params {:k 2}}}}
   :decisions {:modes {:balanced {:threshold 0.5}}}})

(def valid-bundle
  {:meta {:dataset_id "demo_ds" :title "Demo DS" :domain "Demo" :n_iters 2}
   :v0_policy (assoc valid-policy :version 0 :parent_version nil)
   :final_policy valid-policy
   :residual_trees [{:max_depth 1 :min_leaf 10 :eta 0.1
                     :children_left [1 -1 -1] :children_right [2 -1 -1]
                     :feature_names ["pd_a" nil nil]
                     :feature_idx [0 -1 -1]
                     :threshold [0.5 0.0 0.0]
                     :deltas [0.0 -0.4 0.6]
                     :n_samples_node [100 60 40]}]
   :cel {:expression "r_top >= 0.5" :verify_exact_diff 0}
   :node_2x2 [{:node_id "pd_a" :train_mid 0.5 :train_span95 0.3
               :quadrants {:pos_high_conf {:count 20 :share_pct 20.0}}}]
   :loo_audit [{:node_id "pd_a" :rank 1 :delta_test_roc_auc 0.02
                :delta_test_f1 0.05 :n_flips_test 4 :rescued 3 :hurt 1}]
   :iterations [{:iteration 0 :version 0 :op "init_v0" :accepted true
                 :metrics {:test {:roc_auc 0.75 :f1 0.70}}}
                {:iteration 1 :version 1 :op "vibe_refine" :target "h_b"
                 :accepted true
                 :fp_fn_analysis
                 {:judge_model "mistral-5-flash" :n_fp_train 3 :n_fn_train 2
                  :fp_samples [{:row_idx 10 :native_id "n10" :prob 0.81
                                :tau 0.5 :sample_text "benign chart"}]
                  :fn_samples []
                  :vibe_diagnosis {:fp_root_causes ["neutral caption"]
                                   :fn_root_causes ["subtle exaggeration"]
                                   :refinement_rationale "Add caption head"
                                   :proposed_refinement {:action "add"}}}}]
   :sample_explanations
   [{:row_idx 10 :native_id "n10" :content_hash "abc123"
     :sample_text "benign chart" :sublabels ["Truncated axis"]
     :status "FP" :verdict "ACCEPT_POS" :y_true 0 :pred 1
     :prob 0.81 :tau 0.5 :logit 1.45
     :contributions [{:node_id "pd_a" :score 0.8 :train_median 0.5}]
     :cel_trace [{:role "OR_top" :feature "r_top" :score 0.8
                  :threshold 0.5 :fired true}]
     :tree_traces [{:leaf_id 2 :logit_delta 0.06
                    :path [{:node 0 :feature "pd_a" :score 0.8
                            :threshold 0.5 :direction "RIGHT (>)"}]}]}]})

(deftest schema-registry-cljs-test
  (testing "schema-registry exposes all expected named schemas"
    (let [reg (ds/schema-registry)]
      (doseq [k [:RowProvenance :ChildAgg :JudgmentNode :Policy :DecisionTree
                 :Node2x2 :LooAuditRow :SampleExplanation :FpFnAnalysis
                 :IterationRecord :AuditBundle]]
        (is (contains? reg k))))))

(deftest validate-bundle-and-accretion-cljs-test
  (testing "Valid bundle, extra accretion keys, and legacy omissions pass"
    (let [res (ds/validate-bundle valid-bundle)
          ext (assoc valid-bundle :future_field {:v 99})
          leg (-> valid-bundle
                  (update :iterations
                          #(mapv (fn [it] (dissoc it :fp_fn_analysis)) %))
                  (update :sample_explanations
                          #(mapv (fn [s]
                                   (dissoc s :native_id :content_hash))
                                 %)))]
      (is (true? (:ok? res)))
      (is (zero? (:error-count res)))
      (is (= "1.0" (:schema-version res)))
      (is (nil? (ds/explain-bundle valid-bundle)))
      (is (true? (:ok? (ds/validate-bundle ext))))
      (is (true? (:ok? (ds/validate-bundle leg)))))))

(deftest reject-invalid-schemas-cljs-test
  (testing "Invalid node, policy, and bundle are rejected with error details"
    (let [bad-node {:kind "invalid_kind"}
          bad-agg {:kind "rubric" :child_agg {:op "k_of_n"}}
          bad-pol {:version 1 :judgments {}}
          bad-bun (assoc-in valid-bundle [:meta :dataset_id] 123)
          res (ds/validate-bundle bad-bun)]
      (is (false? (:ok? (ds/validate-judgment-node bad-node))))
      (is (false? (:ok? (ds/validate-judgment-node bad-agg))))
      (is (false? (:ok? (ds/validate-judgment-node
                         {:kind "positive_description"
                          :temperature js/NaN}))))
      (is (false? (:ok? (ds/validate-judgment-node
                         {:kind "positive_description"
                          :temperature js/Infinity}))))
      (is (false? (:ok? (ds/validate-policy bad-pol))))
      (is (false? (:ok? res)))
      (is (pos? (:error-count res)))
      (is (some? (ds/explain-bundle bad-bun))))))
