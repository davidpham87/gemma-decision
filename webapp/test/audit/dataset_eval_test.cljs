(ns audit.dataset-eval-test
  "Unit and property-style tests for the 6-Dataset Best Model Evaluator
   pure CLJS state, threshold lookup, filtering, confusion matrix, and
   what-if judgment ablation recomputation."
  (:require [audit.dataset-eval-state :as st]
            [cljs.test :refer [deftest is testing]]))

(defn- approx=
  [a b tol]
  (<= (js/Math.abs (- (double a) (double b))) tol))

(def ^:private sample-explainer
  {:intercept -0.2
   :feature_ids ["j_pos" "j_neg" "j_zero_sd"]
   :weights [2.0 -1.5 3.0]
   :means [0.5 0.5 0.0]
   :stds [0.25 0.25 0.0]})

(def ^:private sample-rows
  [{:id 0 :test_idx 101 :y_true 1 :slice "tp" :label_info "Tech"
    :text "GPU cluster accelerates training" :x2d 1.0 :y2d 2.0
    :probs {:residual_apo_1k 0.90 :fitted_256d 0.85}
    :scores [0.9 0.2 1.0]}
   {:id 1 :test_idx 102 :y_true 0 :slice "hard_fp" :label_info "Sports"
    :text "Fast software update for stadium" :x2d -1.0 :y2d 0.5
    :probs {:residual_apo_1k 0.78 :fitted_256d 0.20}
    :scores [0.8 0.55 0.0]}
   {:id 2 :test_idx 103 :y_true 1 :slice "hard_fn" :label_info "Tech"
    :text "Quiet release of patch notes" :x2d 0.2 :y2d -1.5
    :probs {:residual_apo_1k 0.18 :fitted_256d 0.65}
    :scores [0.2 0.8 0.0]}
   {:id 3 :test_idx 104 :y_true 0 :slice "tn" :label_info "World"
    :text "Local festival opens downtown" :x2d -2.0 :y2d -2.0
    :probs {:residual_apo_1k 0.08 :fitted_256d 0.10}
    :scores [0.1 0.9 0.0]}])

(def ^:private sample-sweep
  [{:tau 0.20 :tp 90 :fp 40 :fn 10 :tn 60 :precision 0.692 :recall 0.90 :f1 0.783 :tnr 0.60 :accuracy 0.75}
   {:tau 0.50 :tp 80 :fp 12 :fn 20 :tn 88 :precision 0.870 :recall 0.80 :f1 0.833 :tnr 0.88 :accuracy 0.84}
   {:tau 0.80 :tp 55 :fp 3 :fn 45 :tn 97 :precision 0.948 :recall 0.55 :f1 0.696 :tnr 0.97 :accuracy 0.76}])

(def ^:private sample-dataset
  {:meta {:id "ag_news" :name "AG News" :target_name "Sci/Tech"
          :best_model_id "residual_apo_1k"
          :model_order ["residual_apo_1k" "fitted_256d"]}
   :models {:residual_apo_1k {:id "residual_apo_1k" :label "Residual APO 1k"
                              :metrics {:best_tau 0.50 :roc_auc 0.95}
                              :presets {:max_f1 0.50 :high_precision 0.80 :high_recall 0.20 :default 0.50}
                              :threshold_sweep sample-sweep}
            :fitted_256d {:id "fitted_256d" :label "Fitted Head 256d"
                          :metrics {:best_tau 0.45 :roc_auc 0.93}}}
   :judgments [{:id "j_pos" :kind "positive" :question "Mentions technology?"}
               {:id "j_neg" :kind "negative" :question "Mentions sports?"}]
   :linear_explainer sample-explainer
   :eval_samples sample-rows})

(deftest lookup-and-model-selection-test
  (testing "lookup-by-id supports string/keyword keys and model ordering"
    (is (= "Residual APO 1k" (:label (st/lookup-by-id (:models sample-dataset) "residual_apo_1k"))))
    (is (= "Fitted Head 256d" (:label (st/lookup-by-id (:models sample-dataset) :fitted_256d))))
    (is (= ["residual_apo_1k" "fitted_256d"] (st/ordered-model-ids sample-dataset)))
    (is (= "residual_apo_1k" (:id (st/active-model-entry sample-dataset "missing_id"))))))

(deftest threshold-lookup-and-presets-test
  (testing "clamp-tau, nearest threshold_sweep lookup, presets, and empty sweep"
    (is (approx= 0.02 (st/clamp-tau -1.0) 1e-9))
    (is (approx= 0.98 (st/clamp-tau 1.5) 1e-9))
    (is (approx= 0.50 (:tau (st/lookup-threshold-point sample-sweep 0.53)) 1e-9))
    (is (approx= 0.80 (:tau (st/lookup-threshold-point sample-sweep 0.72)) 1e-9))
    (is (= 0 (:tp (st/lookup-threshold-point [] 0.5))))
    (let [m (st/active-model-entry sample-dataset "residual_apo_1k")]
      (is (approx= 0.80 (st/preset-tau m :high_precision) 1e-9))
      (is (approx= 0.20 (st/preset-tau m :high_recall) 1e-9)))))

(deftest status-logloss-and-disagreement-test
  (testing "sample status, clipped log-loss, and APO vs Fitted disagreement"
    (is (= :tp (st/sample-status (nth sample-rows 0) "residual_apo_1k" 0.5)))
    (is (= :fp (st/sample-status (nth sample-rows 1) "residual_apo_1k" 0.5)))
    (is (= :fn (st/sample-status (nth sample-rows 2) "residual_apo_1k" 0.5)))
    (is (= :tn (st/sample-status (nth sample-rows 3) "residual_apo_1k" 0.5)))
    (is (approx= 0.58 (st/sample-disagreement (nth sample-rows 1) ["residual_apo_1k" "fitted_256d"]) 1e-6))
    (is (true? (st/models-disagree-verdict? (nth sample-rows 1) ["residual_apo_1k" "fitted_256d"] 0.5)))
    (is (false? (st/models-disagree-verdict? (nth sample-rows 0) ["residual_apo_1k" "fitted_256d"] 0.5)))
    (is (< (st/binary-log-loss 1 0.9) (st/binary-log-loss 1 0.1)))))

(deftest filter-eval-samples-test
  (testing "slice filtering, sorting, and case-insensitive search"
    (let [base {:model-id "residual_apo_1k" :model-order ["residual_apo_1k" "fitted_256d"] :tau 0.5}]
      (is (= 4 (count (st/filter-eval-samples sample-rows (assoc base :slice-key :all)))))
      (is (= [1 2] (mapv :id (st/filter-eval-samples sample-rows (assoc base :slice-key :disagreements)))))
      (is (= [1] (mapv :id (st/filter-eval-samples sample-rows (assoc base :slice-key :hard-fp)))))
      (is (= [2] (mapv :id (st/filter-eval-samples sample-rows (assoc base :slice-key :hard-fn)))))
      (is (= [0] (mapv :id (st/filter-eval-samples sample-rows (assoc base :slice-key :all :query "GPU"))))))))

(deftest what-if-prob-exact-formula-test
  (testing "eval-what-if-prob matches exact standardized sigmoid and handles muting + zero std"
    (let [s [0.9 0.2 1.0]
          z-full (+ -0.2 (* 2.0 (/ (- 0.9 0.5) 0.25)) (* -1.5 (/ (- 0.2 0.5) 0.25)))
          p-full (st/eval-what-if-prob sample-explainer s #{})
          p-mute-pos (st/eval-what-if-prob sample-explainer s #{"j_pos"})
          p-mute-all (st/eval-what-if-prob sample-explainer s #{"j_pos" "j_neg" "j_zero_sd"})]
      (is (approx= (st/sigmoid z-full) p-full 1e-9))
      (is (< p-mute-pos p-full))
      (is (approx= (st/sigmoid -0.2) p-mute-all 1e-9)))))

(deftest what-if-prob-bounds-property-test
  (testing "property: what-if probability stays strictly in (0,1) across score/mute combinations"
    (doseq [x [-5.0 -0.5 0.0 0.5 5.0]
            y [-5.0 0.0 0.5 5.0]
            muted [#{} #{"j_pos"} #{"j_neg"} #{"j_pos" "j_neg"}]]
      (let [p (st/eval-what-if-prob sample-explainer [x y 99.0] muted)]
        (is (and (> p 0.0) (< p 1.0)))
        (is (not (js/isNaN p)))))))

(deftest what-if-batch-and-confusion-invariants-test
  (testing "eval-what-if-batch tracks confusion sums, zero flips on empty mute, and rescues/hurts"
    (let [b0 (st/eval-what-if-batch sample-explainer sample-rows #{} 0.5)
          b1 (st/eval-what-if-batch sample-explainer sample-rows #{"j_pos"} 0.5)
          w (:whatif b1)]
      (is (= 0 (:n-flips b0)))
      (is (= 4 (+ (:tp w) (:fp w) (:fn w) (:tn w))))
      (is (= (:n-flips b1) (+ (:n-rescued b1) (:n-hurt b1))))
      (is (pos? (:n-flips b1))))))

(deftest confusion-operating-and-scatter-helpers-test
  (testing "confusion-metrics, operating-point-coords, judgment rows, and scatter bounds"
    (let [op (st/operating-point-coords (second sample-sweep))
          rows (st/judgment-rows-for-sample (:judgments sample-dataset)
                                            sample-explainer (first sample-rows) #{"j_neg"})
          b-same (st/scatter-bounds [{:x2d 1.0 :y2d 1.0} {:x2d 1.0 :y2d 1.0}])]
      (is (approx= (/ 12.0 100.0) (:fpr op) 1e-9))
      (is (approx= (/ 80.0 100.0) (:tpr op) 1e-9))
      (is (= [false true] (mapv :muted? rows)))
      (is (> (:x-max b-same) (:x-min b-same)))
      (is (> (:y-max b-same) (:y-min b-same))))))

(defn- read-json-if-exists
  [rel-path]
  (when (exists? js/require)
    (let [fs (js/require "fs")]
      (when (.existsSync fs rel-path)
        (js->clj (.parse js/JSON (.readFileSync fs rel-path "utf8"))
                 :keywordize-keys true)))))

(defn- verify-live-dataset!
  [ds]
  (let [ids (st/ordered-model-ids ds)
        bm (st/active-model-entry ds (get-in ds [:meta :best_model_id]))
        tau (get-in bm [:metrics :best_tau] 0.5)
        sw (st/lookup-threshold-point (:threshold_sweep bm) tau)
        samples (:eval_samples ds)
        exp (:linear_explainer ds)
        p0 (st/eval-what-if-prob exp (:scores (first samples)) #{})
        batch (st/eval-what-if-batch exp samples #{(first (:feature_ids exp))} tau)]
    (is (pos? (count ids)))
    (is (seq (:roc_curve bm)))
    (is (seq (:pr_curve bm)))
    (is (pos? (+ (:tp sw) (:fp sw) (:fn sw) (:tn sw))))
    (is (and (> p0 0.0) (< p0 1.0)))
    (is (= (count samples) (:n-samples batch)))))

(deftest live-exported-six-datasets-contract-test
  (when-let [manifest (read-json-if-exists "public/data/datasets/catalog.json")]
    (testing "all 6 live exported dataset JSONs match CLJS state contract"
      (is (= 6 (count (:datasets manifest))))
      (doseq [entry (:datasets manifest)
              :let [p (str "public/data/datasets/" (:id entry) ".json")
                    ds (read-json-if-exists p)]]
        (is (some? ds) (str "Missing " p))
        (when ds (verify-live-dataset! ds))))))
