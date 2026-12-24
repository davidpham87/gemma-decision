#!/usr/bin/env bb
(ns test-policy-tree-report
  "Unit and property-based checks for audit.diag-core, diag_cli, and
   scripts/generate_policy_tree_report.clj."
  (:require [audit.diag-core :as dc]
            [clojure.string :as str]
            [clojure.test :refer [deftest is run-tests]]
            [generate-policy-tree-report :as rpt]))

(def sample-judgments
  {"pd_a" {:kind "positive_description" :modality "img"
           :question "Does the chart truncate the y-axis?"
           :pos ["Truncated vertical axis"] :neg ["Origin-anchored axis"]
           :formula "softmax([pos, neg]/0.05)[0]"}
   "h_b"  {:kind "contrastive_head" :modality "txt"
           :question "Does caption exaggerate the trend?"
           :pos_label "Exaggerated claim" :neg_label "Neutral summary"
           :formula "sigmoid(w·x + b)"}
   "r_sub" {:kind "rubric" :question "Do cues flag distortion?"
            :children ["pd_a" "h_b"] :child_agg {:op "max" :params {}}}
   "r_top" {:kind "rubric" :question "Meet misleading policy?"
            :children ["r_sub"] :child_agg {:op "mean" :params {}}}})

(def sample-bundle
  {:meta {:dataset_id "demo_ds" :title "Demo DS" :domain "Demo" :n_iters 2}
   :v0_policy {:policy_id "p" :version 0
               :judgments (select-keys sample-judgments ["pd_a" "r_top"])}
   :final_policy {:policy_id "p" :version 2 :judgments sample-judgments}
   :residual_trees [{:eta 0.1 :max_depth 1
                     :children_left [1 -1 -1] :children_right [2 -1 -1]
                     :feature_names ["pd_a" "" ""] :threshold [0.5 0.0 0.0]
                     :n_samples_node [100 60 40] :deltas [0.0 -0.4 0.6]}]
   :cel {:expression "r_top >= 0.5" :verify_exact_diff 0}
   :node_2x2 [{:node_id "pd_a"
               :quadrants {:pos_high_conf {:count 20 :share_pct 20.0}}}]
   :loo_audit [{:node_id "pd_a" :rank 1 :delta_test_roc_auc 0.02
                :delta_test_f1 0.05 :n_flips_test 4 :rescued 3 :hurt 1}]
   :iterations [{:iteration 0 :version 0 :op "init_v0" :accepted true
                 :metrics {:test {:roc_auc 0.75 :pr_auc 0.72 :f1 0.70}}}
                {:iteration 1 :version 1 :op "vibe_refine" :target "h_b"
                 :accepted true
                 :metrics {:test {:roc_auc 0.82 :pr_auc 0.80 :f1 0.78}}
                 :fp_fn_analysis
                 {:judge_model "mistral-5-flash" :n_fp_train 3 :n_fn_train 2
                  :fp_samples [{:row_idx 10 :native_id "n10" :prob 0.81
                                :tau 0.5 :sample_text "benign chart"}]
                  :fn_samples [{:row_idx 22 :native_id "n22" :prob 0.21
                                :tau 0.5 :sample_text "misleading caption"}]
                  :vibe_diagnosis {:fp_root_causes ["neutral caption"]
                                   :fn_root_causes ["subtle exaggeration"]
                                   :refinement_rationale "Add caption head"
                                   :proposed_refinement "add h_b"}}}]
   :sample_explanations
   [{:row_idx 10 :native_id "n10" :status "FP" :verdict "ACCEPT_POS"
     :y_true 0 :pred 1 :prob 0.81 :tau 0.5 :logit 1.45
     :contributions [{:node_id "pd_a" :score 0.8 :train_median 0.5}
                     {:node_id "h_b" :score 0.2 :train_median 0.5}
                     {:node_id "r_sub" :score 0.8 :train_median 0.5}
                     {:node_id "r_top" :score 0.8 :train_median 0.5}]
     :cel_trace [{:role "OR_top" :feature "r_top" :score 0.8
                  :threshold 0.5 :fired true}]
     :tree_traces [{:leaf_id 2 :logit_delta 0.06
                    :path [{:node 0 :feature "pd_a" :score 0.8
                            :threshold 0.5 :direction "RIGHT (>)"}]}]}]})

(deftest topo-rubrics-bottom-up-test
  (is (= ["r_sub" "r_top"] (rpt/topo-rubrics sample-judgments))))

(deftest enrich-rubric-child-includes-question-and-criteria-test
  (let [by-id {"pd_a" {:score 0.81 :train_median 0.50}
               "h_b"  {:score 0.22 :train_median 0.50}}
        c-pd (rpt/enrich-rubric-child "pd_a" sample-judgments by-id)
        c-hd (rpt/enrich-rubric-child "h_b" sample-judgments by-id)]
    (is (= "Does the chart truncate the y-axis?" (:question c-pd)))
    (is (= ["Truncated vertical axis"] (:pos c-pd)))
    (is (= ["Origin-anchored axis"] (:neg c-pd)))
    (is (= "pos" (:pole_side c-pd)))
    (is (= "Does caption exaggerate the trend?" (:question c-hd)))
    (is (= "Exaggerated claim" (:pos_label c-hd)))
    (is (= "Neutral summary" (:neg_label c-hd)))
    (is (= "neg" (:pole_side c-hd)))))

(deftest enrich-path-step-includes-question-and-criteria-test
  (let [by-id {"r_sub" {:score 0.77 :train_median 0.50}}
        step {:node 0 :feature "r_sub" :score 0.77 :threshold 0.55 :direction "RIGHT (>)"}
        out (rpt/enrich-path-step step sample-judgments by-id)]
    (is (= "Do cues flag distortion?" (:question out)))
    (is (= ["pd_a" "h_b"] (:children out)))
    (is (= "max" (get-in out [:child_agg :op])))))

(deftest plugged-formula-invariants-test
  (doseq [op ["max" "mean" "top_k_mean" "logsumexp" "noisy_or"]]
    (let [s (rpt/format-plugged-formula op {:k 2 :tau 0.25 :alpha 0.85} [0.2 0.8 0.5] 0.65)]
      (is (str/includes? s op))
      (is (str/includes? s "0.6500")))))

(deftest policy-diff-and-node-diagnostics-test
  (let [df (dc/policy-diff (:v0_policy sample-bundle) (:final_policy sample-bundle))
        nd (dc/node-diagnostics sample-bundle "pd_a")
        tr (dc/tree-summary sample-bundle 0)]
    (is (= ["h_b" "r_sub"] (mapv :node_id (:added df))))
    (is (empty? (:removed df)))
    (is (= [0] (:used_in_trees nd)))
    (is (= 1 (get-in nd [:loo_audit :rank])))
    (is (= "Does the chart truncate the y-axis?"
           (get-in tr [:nodes 0 :criteria :question])))))

(deftest fp-fn-analysis-accretion-and-html-test
  (let [with-vibe (dc/iteration-errors sample-bundle {:kind "all"})
        no-vibe-b (update sample-bundle :iterations
                          #(mapv (fn [it] (dissoc it :fp_fn_analysis)) %))
        no-vibe (dc/iteration-errors no-vibe-b {:kind "fp"})
        view (dc/build-dataset-view sample-bundle)
        html (rpt/wrap-html "{\"demo\":{}}")]
    (is (true? (:has_fp_fn_analysis? with-vibe)))
    (is (= 1 (count (:fp_fn_timeline view))))
    (is (false? (:has_fp_fn_analysis? no-vibe)))
    (is (= 1 (count (:locked_test_errors no-vibe))))
    (is (str/includes? html "renderNodeDrawer"))
    (is (str/includes? html "renderVibeTimeline"))
    (is (str/includes? html "renderPolicySection"))))

(let [{:keys [fail error]} (run-tests 'test-policy-tree-report)]
  (when (pos? (+ fail error))
    (System/exit 1)))
