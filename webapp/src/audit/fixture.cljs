(ns audit.fixture
  "Clean embedded fallback fixture matching the shared goemotions_audit.json
   contract so the webapp runs cleanly before or without external JSON.")

(def fallback-data
  {:meta {:dataset "goemotions/anger"
          :model_id "google/embeddinggemma-2"
          :mrl_dim 256
          :n_train 43410 :n_val 5426 :n_test 5427
          :n_iterations 2 :n_audit_points 4 :split_audited "test"
          :label_names ["anger"]}
   :iterations
   [{:iteration 0 :label "R0" :added_feature "profanity_intensity"
     :metrics {:test {:roc_auc 0.841 :pr_auc 0.312 :f1 0.391
                      :precision 0.310 :recall 0.530 :tnr 0.941
                      :log_loss 0.214}}
     :threshold 0.45
     :flips_from_prev {:fp_to_tn 0 :fn_to_tp 0 :tp_to_fn 0 :tn_to_fp 0
                       :net_gain 0 :total_flips 0}
     :schema [{:name "profanity_intensity" :kind "positive_description"
               :dimension "profanity_intensity"
               :policy_question "Does the comment express intense profanity?"
               :linear_weight 1.42}
              {:name "ch_anger_vs_clean" :kind "contrastive_head"
               :dimension "anger_vs_clean"
               :policy_question "Linear contrastive direction: anger vs clean"
               :linear_weight 1.85}]
     :tree {:max_depth 2 :n_nodes 3 :tree_test_roc_auc 0.812
            :tree_test_log_loss 0.241 :tree_test_f1 0.370
            :nodes [{:id 0 :parent_id nil :depth 0 :is_leaf false
                     :feature "ch_anger_vs_clean" :dimension "anger_vs_clean"
                     :kind "contrastive_head" :threshold 0.15
                     :left_id 1 :right_id 2
                     :n_samples 43410 :n_pos 1567 :p_anger 0.036 :log_loss 0.18}
                    {:id 1 :parent_id 0 :depth 1 :is_leaf true
                     :feature nil :dimension nil :kind nil :threshold nil
                     :left_id nil :right_id nil
                     :n_samples 38000 :n_pos 300 :p_anger 0.008 :log_loss 0.05}
                    {:id 2 :parent_id 0 :depth 1 :is_leaf true
                     :feature nil :dimension nil :kind nil :threshold nil
                     :left_id nil :right_id nil
                     :n_samples 5410 :n_pos 1267 :p_anger 0.234 :log_loss 0.54}]}}
    {:iteration 1 :label "R1" :added_feature "hostile_personal_attack"
     :metrics {:test {:roc_auc 0.879 :pr_auc 0.388 :f1 0.452
                      :precision 0.385 :recall 0.548 :tnr 0.962
                      :log_loss 0.179}}
     :threshold 0.48
     :flips_from_prev {:fp_to_tn 18 :fn_to_tp 9 :tp_to_fn 2 :tn_to_fp 3
                       :net_gain 22 :total_flips 32}
     :schema [{:name "profanity_intensity" :kind "positive_description"
               :dimension "profanity_intensity"
               :policy_question "Does the comment express intense profanity?"
               :linear_weight 1.18}
              {:name "ch_anger_vs_clean" :kind "contrastive_head"
               :dimension "anger_vs_clean"
               :policy_question "Linear contrastive direction: anger vs clean"
               :linear_weight 1.72}
              {:name "hostile_personal_attack" :kind "positive_description"
               :dimension "hostile_personal_attack"
               :policy_question "Is there a hostile personal attack?"
               :linear_weight 1.54}]
     :tree {:max_depth 2 :n_nodes 5 :tree_test_roc_auc 0.848
            :tree_test_log_loss 0.205 :tree_test_f1 0.421
            :nodes [{:id 0 :parent_id nil :depth 0 :is_leaf false
                     :feature "ch_anger_vs_clean" :dimension "anger_vs_clean"
                     :kind "contrastive_head" :threshold 0.15
                     :left_id 1 :right_id 2
                     :n_samples 43410 :n_pos 1567 :p_anger 0.036 :log_loss 0.18}
                    {:id 1 :parent_id 0 :depth 1 :is_leaf true
                     :feature nil :dimension nil :kind nil :threshold nil
                     :left_id nil :right_id nil
                     :n_samples 38000 :n_pos 300 :p_anger 0.008 :log_loss 0.05}
                    {:id 2 :parent_id 0 :depth 1 :is_leaf false
                     :feature "hostile_personal_attack"
                     :dimension "hostile_personal_attack"
                     :kind "positive_description" :threshold 0.35
                     :left_id 3 :right_id 4
                     :n_samples 5410 :n_pos 1267 :p_anger 0.234 :log_loss 0.54}
                    {:id 3 :parent_id 2 :depth 2 :is_leaf true
                     :feature nil :dimension nil :kind nil :threshold nil
                     :left_id nil :right_id nil
                     :n_samples 3600 :n_pos 350 :p_anger 0.097 :log_loss 0.32}
                    {:id 4 :parent_id 2 :depth 2 :is_leaf true
                     :feature nil :dimension nil :kind nil :threshold nil
                     :left_id nil :right_id nil
                     :n_samples 1810 :n_pos 917 :p_anger 0.506 :log_loss 0.69}]}}]
   :continuous_loss_examples
   [{:idx 102 :kind "fp"
     :text "Wait what the hell, that actually worked on the first try!"
     :y_true 0 :emotions ["surprise" "joy"] :mean_log_loss 1.42
     :min_log_loss 1.28 :final_prob 0.74 :flip_count 0
     :prob_trajectory [0.78 0.74] :loss_trajectory [1.51 1.42]}
    {:idx 205 :kind "fn"
     :text "I am beyond done with your excuses right now."
     :y_true 1 :emotions ["anger"] :mean_log_loss 1.65
     :min_log_loss 1.50 :final_prob 0.19 :flip_count 0
     :prob_trajectory [0.16 0.19] :loss_trajectory [1.83 1.65]}]
   :audit_points
   [{:id 0 :test_idx 102
     :text "Wait what the hell, that actually worked on the first try!"
     :x 420.0 :y 310.0 :z -140.0 :y_true 0 :emotions ["surprise" "joy"]
     :status_final "fp" :ever_flipped false :flip_count 0
     :continuous_loss true :mean_log_loss 1.42
     :probs_by_iter [0.78 0.74] :preds_by_iter [1 1] :losses_by_iter [1.51 1.42]
     :tree_path_by_iter [[0 2] [0 2 4]]
     :feature_scores {:profanity_intensity 0.71 :ch_anger_vs_clean 0.34
                      :hostile_personal_attack 0.42}}
    {:id 1 :test_idx 205
     :text "I am beyond done with your excuses right now."
     :x -380.0 :y 220.0 :z 190.0 :y_true 1 :emotions ["anger"]
     :status_final "fn" :ever_flipped false :flip_count 0
     :continuous_loss true :mean_log_loss 1.65
     :probs_by_iter [0.16 0.19] :preds_by_iter [0 0] :losses_by_iter [1.83 1.65]
     :tree_path_by_iter [[0 1] [0 1]]
     :feature_scores {:profanity_intensity 0.08 :ch_anger_vs_clean -0.12
                      :hostile_personal_attack 0.19}}
    {:id 2 :test_idx 311
     :text "Stop lying to everyone, you know exactly what you did!"
     :x 510.0 :y -290.0 :z 310.0 :y_true 1 :emotions ["anger"]
     :status_final "tp" :ever_flipped true :flip_count 1
     :continuous_loss false :mean_log_loss 0.45
     :probs_by_iter [0.39 0.79] :preds_by_iter [0 1] :losses_by_iter [0.94 0.24]
     :tree_path_by_iter [[0 2] [0 2 4]]
     :feature_scores {:profanity_intensity 0.12 :ch_anger_vs_clean 0.58
                      :hostile_personal_attack 0.84}}
    {:id 3 :test_idx 408
     :text "Thanks for sharing the detailed benchmarks, very helpful."
     :x -610.0 :y -450.0 :z -220.0 :y_true 0 :emotions ["gratitude"]
     :status_final "tn" :ever_flipped false :flip_count 0
     :continuous_loss false :mean_log_loss 0.04
     :probs_by_iter [0.04 0.03] :preds_by_iter [0 0] :losses_by_iter [0.04 0.03]
     :tree_path_by_iter [[0 1] [0 1]]
     :feature_scores {:profanity_intensity 0.02 :ch_anger_vs_clean -0.65
                      :hostile_personal_attack 0.03}}]
   :graph_links [[0 2 0.74] [1 3 0.68] [0 1 0.61]]})
