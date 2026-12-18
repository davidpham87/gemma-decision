(ns audit.dataset-eval-state
  "Pure CLJS state, threshold sweep, filtering, confusion matrix, and
   what-if judgment ablation logic for the 6-Dataset Model Evaluator.
   Zero DOM, React, or I/O imports."
  (:require [clojure.string :as str]))

(defn lookup-by-id
  "Looks up id in map m supporting string and keyword keys."
  [m id]
  (when (and (map? m) (some? id))
    (let [v (get m id)]
      (if (some? v)
        v
        (cond
          (string? id) (get m (keyword id))
          (keyword? id) (get m (name id))
          :else nil)))))

(defn id-str
  "Normalizes a keyword or string identifier to a string."
  [x]
  (cond
    (string? x) x
    (keyword? x) (name x)
    (some? x) (str x)
    :else ""))

(defn ordered-model-ids
  "Returns ordered vector of model ID strings for a dataset bundle."
  [dataset]
  (let [explicit (get-in dataset [:meta :model_order])]
    (if (seq explicit)
      (mapv id-str explicit)
      (mapv id-str (keys (:models dataset))))))

(defn active-model-entry
  "Returns the active model map, falling back to best_model_id or first."
  [dataset model-id]
  (let [models (:models dataset)
        best-id (get-in dataset [:meta :best_model_id])
        fallback-id (first (ordered-model-ids dataset))]
    (or (lookup-by-id models model-id)
        (lookup-by-id models best-id)
        (lookup-by-id models fallback-id))))

(defn clamp-tau
  "Clamps operating threshold tau to [0.02, 0.98]."
  [tau]
  (if (and (number? tau) (not (js/isNaN tau)))
    (max 0.02 (min 0.98 (double tau)))
    0.5))

(defn empty-sweep-point
  "Returns a safe zeroed threshold sweep entry."
  [tau]
  {:tau (clamp-tau tau)
   :tp 0 :fp 0 :fn 0 :tn 0
   :precision 0.0 :recall 0.0 :f1 0.0 :tnr 0.0 :accuracy 0.0})

(defn lookup-threshold-point
  "Finds the threshold_sweep entry closest to tau."
  [sweep tau]
  (let [t (clamp-tau tau)]
    (if (seq sweep)
      (reduce (fn [best cand]
                (if (< (js/Math.abs (- (double (:tau cand 0.5)) t))
                       (js/Math.abs (- (double (:tau best 0.5)) t)))
                  cand
                  best))
              (first sweep)
              (rest sweep))
      (empty-sweep-point t))))

(defn preset-tau
  "Returns threshold for preset key (:max_f1, :high_precision, :high_recall, :default)."
  [model-entry preset-key]
  (let [p (lookup-by-id (:presets model-entry) preset-key)
        best (get-in model-entry [:metrics :best_tau] 0.5)]
    (clamp-tau (or p (if (= preset-key :max_f1) best 0.5)))))

(defn sample-prob
  "Extracts probability for model-id on an eval sample."
  [sample model-id]
  (double (or (lookup-by-id (:probs sample) model-id) 0.0)))

(defn sample-status
  "Computes :tp, :tn, :fp, or :fn for a sample at (model-id, tau)."
  [sample model-id tau]
  (let [y (int (or (:y_true sample) 0))
        pred (if (>= (sample-prob sample model-id) (double tau)) 1 0)]
    (case [y pred]
      [1 1] :tp
      [0 0] :tn
      [0 1] :fp
      [1 0] :fn
      :tn)))

(defn binary-log-loss
  "Computes clipped binary cross-entropy log-loss for a single sample."
  [y-true prob]
  (let [p (max 1e-7 (min (- 1.0 1e-7) (double (or prob 0.5))))
        y (int (or y-true 0))]
    (if (= y 1)
      (- (js/Math.log p))
      (- (js/Math.log (- 1.0 p))))))

(defn- pick-model-by-substr
  [ids preferred substr]
  (or (some #(when (= % preferred) %) ids)
      (some #(when (str/includes? (str/lower-case %) substr) %) ids)))

(defn sample-disagreement
  "Computes |p_apo - p_fit| when both exist, else max-min prob spread."
  [sample model-order]
  (let [ids (if (seq model-order)
              (mapv id-str model-order)
              (mapv id-str (keys (:probs sample))))
        apo-id (pick-model-by-substr ids "residual_apo_1k" "apo")
        fit-id (pick-model-by-substr ids "fitted_head_256d" "fitted")]
    (if (and apo-id fit-id
             (some? (lookup-by-id (:probs sample) apo-id))
             (some? (lookup-by-id (:probs sample) fit-id)))
      (js/Math.abs (- (sample-prob sample apo-id) (sample-prob sample fit-id)))
      (let [ps (keep #(lookup-by-id (:probs sample) %) ids)]
        (if (>= (count ps) 2)
          (- (apply max ps) (apply min ps))
          0.0)))))

(defn models-disagree-verdict?
  "True when at least two models assign opposite binary labels at tau."
  [sample model-order tau]
  (let [ids (if (seq model-order)
              (mapv id-str model-order)
              (mapv id-str (keys (:probs sample))))
        t (double tau)
        preds (set (map #(if (>= (sample-prob sample %) t) 1 0) ids))]
    (> (count preds) 1)))

(defn sample-matches-slice?
  "Checks whether a sample matches the active slice filter."
  [sample slice-key model-id model-order tau]
  (case slice-key
    :all true
    :disagreements (or (models-disagree-verdict? sample model-order tau)
                       (>= (sample-disagreement sample model-order) 0.25)
                       (str/includes? (str/lower-case (str (:slice sample)))
                                      "disagree"))
    :hard-fp (= :fp (sample-status sample model-id tau))
    :hard-fn (= :fn (sample-status sample model-id tau))
    :tp (= :tp (sample-status sample model-id tau))
    :tn (= :tn (sample-status sample model-id tau))
    true))

(defn- sample-matches-query?
  [sample q]
  (or (str/blank? q)
      (let [hay (str/lower-case
                 (str (:text sample) " " (:label_info sample)
                      " " (:slice sample) " " (:test_idx sample)))]
        (str/includes? hay q))))

(defn- sort-filtered-samples
  [rows slice-key model-id model-order]
  (case slice-key
    :hard-fp (vec (sort-by #(- (sample-prob % model-id)) rows))
    :hard-fn (vec (sort-by #(sample-prob % model-id) rows))
    :disagreements (vec (sort-by #(- (sample-disagreement % model-order)) rows))
    (vec rows)))

(defn filter-eval-samples
  "Filters and orders audited test samples by slice pill and search query."
  [samples {:keys [slice-key query model-id model-order tau]
            :or {slice-key :all query "" tau 0.5}}]
  (let [q (str/lower-case (str/trim (or query "")))
        kept (filter #(and (sample-matches-slice? % slice-key model-id model-order tau)
                           (sample-matches-query? % q))
                     samples)]
    (sort-filtered-samples kept slice-key model-id model-order)))

(defn select-sample-by-id
  "Finds a sample by :id, falling back to first sample."
  [samples sample-id]
  (or (first (filter #(= (:id %) sample-id) samples))
      (first samples)))

(defn sigmoid
  "Numerically stable logistic sigmoid strictly in (0, 1)."
  [z]
  (let [zc (max -35.0 (min 35.0 (double (or z 0.0))))]
    (/ 1.0 (+ 1.0 (js/Math.exp (- zc))))))

(defn- muted-member?
  [muted-ids fid]
  (let [s (id-str fid)]
    (boolean (or (contains? muted-ids fid)
                 (contains? muted-ids s)
                 (contains? muted-ids (keyword s))))))

(defn judgment-contribution
  "Computes w_j * (s_j - mean_j) / std_j for feature index idx."
  [explainer scores idx]
  (let [w (double (or (nth (:weights explainer) idx 0.0) 0.0))
        s (double (or (nth scores idx 0.0) 0.0))
        mu (double (or (nth (:means explainer) idx 0.0) 0.0))
        sd (double (or (nth (:stds explainer) idx 1.0) 1.0))]
    (if (<= (js/Math.abs sd) 1e-12)
      0.0
      (* w (/ (- s mu) sd)))))

(defn eval-what-if-prob
  "Computes sigmoid(intercept + sum_{j not muted} w_j*(s_j-mean_j)/std_j)."
  [explainer scores muted-ids]
  (let [fids (:feature_ids explainer)
        n (min (count fids) (count scores))]
    (if (or (nil? explainer) (zero? n))
      0.5
      (let [b (double (or (:intercept explainer) 0.0))
            muted (or muted-ids #{})
            z (reduce (fn [acc i]
                        (if (muted-member? muted (nth fids i))
                          acc
                          (+ acc (judgment-contribution explainer scores i))))
                      b
                      (range n))]
        (sigmoid z)))))

(defn- safe-div
  [num den]
  (if (pos? den) (/ (double num) (double den)) 0.0))

(defn confusion-metrics
  "Computes precision, recall, F1, TNR, accuracy, and FPR from counts."
  [{:keys [tp fp fn tn] :or {tp 0 fp 0 fn 0 tn 0}}]
  (let [prec (safe-div tp (+ tp fp))
        rec (safe-div tp (+ tp fn))
        f1 (safe-div (* 2.0 prec rec) (+ prec rec))
        tnr (safe-div tn (+ tn fp))
        acc (safe-div (+ tp tn) (+ tp fp fn tn))
        fpr (safe-div fp (+ fp tn))]
    {:tp tp :fp fp :fn fn :tn tn
     :precision prec :recall rec :f1 f1
     :tnr tnr :accuracy acc :fpr fpr}))

(defn- inc-confusion
  [counts y pred]
  (case [y pred]
    [1 1] (update counts :tp inc)
    [0 0] (update counts :tn inc)
    [0 1] (update counts :fp inc)
    [1 0] (update counts :fn inc)
    counts))

(defn- step-what-if-batch
  [explainer muted t acc s]
  (let [y (int (or (:y_true s) 0))
        pb (eval-what-if-prob explainer (:scores s) #{})
        pw (eval-what-if-prob explainer (:scores s) muted)
        yb (if (>= pb t) 1 0)
        yw (if (>= pw t) 1 0)
        flip? (not= yb yw)
        rescued? (and flip? (= yw y))
        hurt? (and flip? (not= yw y))]
    (-> acc
        (update :base inc-confusion y yb)
        (update :whatif inc-confusion y yw)
        (update :n-flips + (if flip? 1 0))
        (update :n-rescued + (if rescued? 1 0))
        (update :n-hurt + (if hurt? 1 0)))))

(defn eval-what-if-batch
  "Recomputes batch F1, Accuracy, and flip counts across all audited samples."
  [explainer samples muted-ids tau]
  (let [zero {:tp 0 :fp 0 :fn 0 :tn 0}
        init {:base zero :whatif zero :n-flips 0 :n-rescued 0 :n-hurt 0}
        t (clamp-tau tau)
        muted (or muted-ids #{})
        res (reduce #(step-what-if-batch explainer muted t %1 %2) init samples)]
    {:base (confusion-metrics (:base res))
     :whatif (confusion-metrics (:whatif res))
     :n-flips (:n-flips res)
     :n-rescued (:n-rescued res)
     :n-hurt (:n-hurt res)
     :n-samples (count samples)}))

(defn- feature-index-map
  [explainer]
  (into {}
        (map-indexed (fn [i fid] [(id-str fid) i]))
        (:feature_ids explainer)))

(defn judgment-rows-for-sample
  "Joins judgments with selected sample scores, contributions, and mute state."
  [judgments explainer sample muted-ids]
  (let [idx-by-id (feature-index-map explainer)
        scores (or (:scores sample) [])
        muted (or muted-ids #{})]
    (mapv (fn [j]
            (let [jid (id-str (:id j))
                  idx (get idx-by-id jid)
                  raw (when (some? idx) (nth scores idx nil))
                  contrib (when (some? idx)
                            (judgment-contribution explainer scores idx))]
              (assoc j
                     :id jid
                     :score raw
                     :contribution contrib
                     :muted? (muted-member? muted jid))))
          judgments)))

(defn scatter-bounds
  "Computes padded [x-min x-max y-min y-max] bounds for 2D scatter."
  [samples]
  (if (seq samples)
    (let [xs (map #(double (or (:x2d %) 0.0)) samples)
          ys (map #(double (or (:y2d %) 0.0)) samples)
          x0 (apply min xs) x1 (apply max xs)
          y0 (apply min ys) y1 (apply max ys)
          dx (max 1e-4 (- x1 x0)) dy (max 1e-4 (- y1 y0))]
      {:x-min (- x0 (* 0.08 dx)) :x-max (+ x1 (* 0.08 dx))
       :y-min (- y0 (* 0.08 dy)) :y-max (+ y1 (* 0.08 dy))})
    {:x-min -1.0 :x-max 1.0 :y-min -1.0 :y-max 1.0}))

(defn operating-point-coords
  "Computes ROC (fpr, tpr) and PR (recall, precision) coords from sweep point."
  [sweep-pt]
  (let [cm (confusion-metrics sweep-pt)]
    {:fpr (:fpr cm)
     :tpr (:recall cm)
     :recall (:recall cm)
     :precision (:precision cm)}))
