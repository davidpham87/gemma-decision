(ns audit.vibe-rounds-view-test
  "CLJS unit tests for 20x20 Malli schema extensions, diag-core passthrough,
   and audit.vibe-rounds-view pure helpers."
  (:require [audit.diag-core :as dc]
            [audit.diag-schema :as ds]
            [audit.vibe-rounds-view :as vr]
            [cljs.test :refer [deftest is testing]]))

(def sample-20x20-bundle
  {:meta {:dataset_id "shopify_product_catalogue"
          :title "Shopify (Evidential 20x20)"
          :n_iters 20 :n_accepted_iters 11 :vibe_reviews_completed 400
          :obs_verification {:reviewed_obs_total 800
                             :reviewed_obs_hash_verified 800}
          :vibe_cache_summary {:live_vibe_calls 400
                               :provider_cache_hit_pct 96.83
                               :total_cost_usd 0.7569}}
   :v0_policy {:policy_id "p0" :version 0
               :judgments {:pd_a {:kind "positive_description"
                                  :modality "mm" :question "Is vintage?"
                                  :pos ["yes"] :neg ["no"]}}}
   :final_policy {:policy_id "p0" :version 11
                  :judgments {:pd_a {:kind "positive_description"
                                     :modality "mm" :question "Is vintage?"
                                     :pos ["yes"] :neg ["no"]}}}
   :xgb_benchmarks {:xgb_embeddings {:n_features 768
                                     :test {:roc_auc 0.931 :f1 0.329}}
                    :xgb_questions {:n_features 20
                                    :test {:roc_auc 0.9605 :f1 0.5672}}
                    :xgb_prompt_only {:n_features 12
                                      :test {:roc_auc 0.9217 :f1 0.1897}}}
   :iterations [{:iteration 0 :metrics {:test {:roc_auc 0.94 :f1 0.45}}}
                {:iteration 1 :op "evid_add_prompt" :target "pd_a"
                 :accepted true :metrics {:test {:roc_auc 0.9426 :f1 0.5}}
                 :fp_fn_analysis
                 {:n_fp_train 20 :n_fn_train 20 :fp_samples [] :fn_samples []
                  :round_summary {:round_idx 1 :n_reviews 20
                                  :n_live_or_cached 20 :n_unique_proposals 18
                                  :winner_slot 5 :kv_hit_pct 97.6
                                  :cost_usd 0.038}
                  :round_reviews [{:slot_idx 5 :cache_key "k5"
                                   :cache_source "live_vibe"
                                   :input_tokens 10000
                                   :cached_input_tokens 9760
                                   :cost_usd 0.002 :action "add_prompt_question"
                                   :prompt_pair_id "pd_shp_vintage_patina"
                                   :cited_native_ids ["id_1"]
                                   :rationale "Add patina cue."}]}}]})

(deftest malli-validates-20x20-bundle-test
  (testing "20x20 bundle with round_reviews and xgb_benchmarks passes Malli"
    (let [res (ds/validate-bundle sample-20x20-bundle)]
      (is (:ok? res))
      (is (= 0 (:error-count res))))))

(deftest diag-core-preserves-20x20-fields-test
  (testing "build-dataset-view keeps xgb_benchmarks and round_reviews"
    (let [v (dc/build-dataset-view sample-20x20-bundle)
          it1 (first (:fp_fn_timeline v))]
      (is (= 0.5672 (get-in v [:xgb_benchmarks :xgb_questions :test :f1])))
      (is (= 5 (get-in it1 [:round_summary :winner_slot])))
      (is (= 1 (count (:round_reviews it1)))))))

(deftest vibe-rounds-helpers-test
  (testing "fmt-delta, slot-kv-pct, and slot-target-label"
    (is (= "+0.0226" (vr/fmt-delta 0.7766 0.7540 4)))
    (is (= "-0.0010" (vr/fmt-delta 0.9250 0.9260 4)))
    (is (= "—" (vr/fmt-delta nil 1.0 4)))
    (is (= 97.6 (vr/slot-kv-pct {:input_tokens 10000
                                 :cached_input_tokens 9760})))
    (is (= "pd_shp_vintage_patina"
           (vr/slot-target-label {:prompt_pair_id "pd_shp_vintage_patina"})))
    (is (= "pd_a@T=0.02"
           (vr/slot-target-label {:target_node "pd_a" :temperature 0.02})))
    (is (= "#123, #456 +1"
           (vr/compact-cited-ids
            ["default:train:123" "default:train:456" "default:train:789"])))
    (is (= "—" (vr/compact-cited-ids [])))))
