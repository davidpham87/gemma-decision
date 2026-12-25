(ns audit.diag-core-test
  "CLJS unit and property-style tests verifying audit.diag-core and
   audit.diag-inputs work identically in ClojureScript as in Babashka/Clojure."
  (:require [audit.diag-core :as dc]
            [audit.diag-inputs :as di]
            [audit.router :as router]
            [cljs.test :refer [deftest is testing]]
            [clojure.string :as str]))

(def sample-v0
  {:policy_id "demo_pol" :version 0
   :judgments
   {:pd_a {:kind "positive_description" :modality "img"
           :question "Does chart truncate y-axis?"
           :pos ["Truncated axis"] :neg ["Origin axis"]
           :formula "softmax([pos,neg]/0.05)[0]"}
    :r_top {:kind "rubric" :question "Misleading chart?"
            :children ["pd_a"] :child_agg {:op "mean" :params {}}}}})

(def sample-final
  {:policy_id "demo_pol" :version 2
   :judgments
   {:pd_a {:kind "positive_description" :modality "img"
           :question "Does chart truncate y-axis?"
           :pos ["Truncated axis"] :neg ["Origin axis"]
           :formula "softmax([pos,neg]/0.05)[0]"}
    :h_b {:kind "contrastive_head" :modality "txt"
          :question "Does caption exaggerate?"
          :pos_label "Exaggerated" :neg_label "Neutral"
          :formula "sigmoid(w·x+b)"}
    :r_top {:kind "rubric" :question "Misleading chart?"
            :children ["pd_a" "h_b"] :child_agg {:op "max" :params {}}}}})

(def sample-tree
  {:eta 0.1 :max_depth 1
   :children_left [1 -1 -1] :children_right [2 -1 -1]
   :feature_names ["pd_a" "" ""] :threshold [0.5 0.0 0.0]
   :n_samples_node [100 60 40] :deltas [0.0 -0.4 0.6]})

(def sample-bundle
  {:meta {:dataset_id "demo_ds" :title "Demo DS" :domain "Demo" :n_iters 2}
   :v0_policy sample-v0
   :final_policy sample-final
   :residual_trees [sample-tree]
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
                     {:node_id "r_top" :score 0.8 :train_median 0.5}]
     :cel_trace [{:role "OR_top" :feature "r_top" :score 0.8
                  :threshold 0.5 :fired true}]
     :tree_traces [{:leaf_id 2 :logit_delta 0.06
                    :path [{:node 0 :feature "pd_a" :score 0.8
                            :threshold 0.5 :direction "RIGHT (>)"}]}]}]})

(deftest policy-diff-and-topo-test
  (testing "topo-rubrics and policy-diff detect added and modified nodes"
    (let [j (dc/normalize-judgments sample-final)
          df (dc/policy-diff sample-v0 sample-final)]
      (is (= ["r_top"] (dc/topo-rubrics j)))
      (is (= ["h_b"] (mapv :node_id (:added df))))
      (is (= ["r_top"] (mapv :node_id (:modified df))))
      (is (= 1 (:unchanged_count df))))))

(deftest tree-layout-and-node-diagnostics-test
  (testing "tree-layout and node-diagnostics join criteria, 2x2, LOO, trees"
    (let [lay (dc/tree-layout sample-tree)
          nd (dc/node-diagnostics sample-bundle "pd_a")]
      (is (= 3 (count (:nodes lay))))
      (is (false? (:leaf? (first (:nodes lay)))))
      (is (true? (:leaf? (second (:nodes lay)))))
      (is (true? (:in_v0? nd)))
      (is (= [0] (:used_in_trees nd)))
      (is (= 1 (get-in nd [:loo_audit :rank])))
      (is (= 20 (get-in nd [:node_2x2 :quadrants :pos_high_conf :count]))))))

(deftest fp-fn-accretion-test
  (testing "iteration-errors handles bundles with and without fp_fn_analysis"
    (let [with-vibe (dc/iteration-errors sample-bundle {:kind "all"})
          without-vibe (dc/iteration-errors
                        (update sample-bundle :iterations
                                #(mapv (fn [it] (dissoc it :fp_fn_analysis)) %))
                        {:kind "fp"})]
      (is (true? (:has_fp_fn_analysis? with-vibe)))
      (is (= 1 (:n_vibe_iters with-vibe)))
      (is (= "Add caption head"
             (get-in with-vibe [:iterations 0 :vibe_diagnosis :refinement_rationale])))
      (is (false? (:has_fp_fn_analysis? without-vibe)))
      (is (= 1 (count (:locked_test_errors without-vibe)))))))

(deftest build-dataset-view-and-md-test
  (testing "build-dataset-view and markdown formatters run cleanly in CLJS"
    (let [view (dc/build-dataset-view sample-bundle)
          md (dc/format-summary-md [(dc/bundle-summary sample-bundle)])]
      (is (= 1 (count (:fp_fn_timeline view))))
      (is (= 1 (count (:samples view))))
      (is (str/includes? md "demo_ds"))
      (is (str/includes? md "0.7500 -> 0.8200")))))

(deftest node-input-spec-rubric-and-tree-test
  (testing "node-input-spec resolves rubric children, split nodes, and leaf paths"
    (let [ex (first (:sample_explanations sample-bundle))
          r-spec (dc/node-input-spec sample-bundle "r_top" ex)
          split-spec (dc/node-input-spec sample-bundle
                                         {:tree_idx 0 :tree_node_id 0 :leaf? false
                                          :feature "pd_a" :threshold 0.5
                                          :n_samples 100 :delta 0.0} ex)
          leaf-spec (dc/node-input-spec sample-bundle
                                        {:tree_idx 0 :tree_node_id 2 :leaf? true
                                         :n_samples 40 :delta 0.06} ex)]
      (is (= :judgment (:target_type r-spec)))
      (is (= ["pd_a" "h_b"] (mapv :node_id (:upstream_children r-spec))))
      (is (= 0.8 (:score (first (:upstream_children r-spec)))))
      (is (= :tree_split (:target_type split-spec)))
      (is (= "img" (:modality split-spec)))
      (is (= :tree_leaf (:target_type leaf-spec)))
      (is (= "RIGHT (>)" (get-in leaf-spec [:branch_inputs 0 :direction]))))))

(deftest filter-samples-and-outline-test
  (testing "filter-samples, policy-outline, and ?panel=diag search routing"
    (let [samples (:sample_explanations sample-bundle)
          out (di/policy-outline sample-final)]
      (is (= 1 (count (di/filter-samples samples "FP" ""))))
      (is (= 0 (count (di/filter-samples samples "FN" ""))))
      (is (= 1 (count (di/filter-samples samples "ALL" "n10"))))
      (is (= 1 (count (:rubrics out))))
      (is (= 1 (count (:prompts out))))
      (is (= 1 (count (:heads out))))
      (is (= {:tab :diag :ds "crisismmd"}
             (router/parse-search-route "?panel=diag&ds=crisismmd")))
      (is (nil? (router/parse-search-route "?panel=unknown"))))))

